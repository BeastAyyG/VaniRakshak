"""Hash-keyed feature cache and deterministic paired extraction.

The cache stores one float16 tensor (12 hidden states, T frames, 768) per
(input digest, condition, frontend, layers, width, window spec, precision,
protocol version). Every field is stored next to the tensor and re-checked on
read, so a stale entry, a single-layer entry, a wrong-frontend entry or a
tensor whose bytes changed is rejected instead of reused.

The frontend itself is injected (``extractor``); this module never loads WavLM.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from .audio_guard import input_digest as _input_digest
from .protocol import Protocol, loads_strict


class CacheError(RuntimeError):
    """Cache entry is missing or invalid."""


class CacheMiss(CacheError):
    pass


class StaleCacheError(CacheError):
    """Entry exists but does not match the requested contract. Never reused."""


def feature_digest(tensor: np.ndarray) -> str:
    """SHA-256 of the little-endian float16 bytes of the tensor."""
    return hashlib.sha256(np.ascontiguousarray(tensor, dtype="<f2").tobytes()).hexdigest()


def contract(protocol: Protocol, condition: str, input_digest: str, require_pinned: bool = False) -> Dict[str, Any]:
    """Everything that determines the cached tensor."""
    fe = protocol.raw["frontend"]
    rev, wd = fe["revision"]["value"], fe["weights_digest_sha256"]["value"]
    if require_pinned and (rev is None or wd is None):
        raise CacheError("frontend revision and weights digest are not pinned in the protocol")
    return {
        "input_digest": input_digest,
        "condition": condition,
        "frontend_repo": fe["repo"],
        "frontend_revision": rev,
        "frontend_weights_digest": wd,
        "hidden_state_indices": list(protocol.hidden_indices),
        "hidden_width": protocol.hidden_width,
        "window_samples": protocol.window_samples,
        "frames_per_window": fe["frames_per_window"],
        "frontend_precision": protocol.raw["audio"]["frontend_precision"],
        "cache_dtype": protocol.raw["audio"]["cache_dtype"],
        "normalization": protocol.raw["audio"]["normalization"],
        "protocol_version": protocol.raw["protocol_version"],
    }


def cache_key(c: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class FeatureCache:
    """Directory cache with a hard entry bound and deterministic oldest-first eviction."""

    def __init__(self, root: Path, protocol: Protocol, max_entries: int = 1024, require_pinned: bool = False):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.root, self.protocol, self.max_entries = Path(root), protocol, max_entries
        self.require_pinned = require_pinned
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str):
        return self.root / f"{key}.npy", self.root / f"{key}.json"

    def _entries(self):
        out = []
        for meta in self.root.glob("*.json"):
            try:
                out.append((int(loads_strict(meta.read_text("utf-8")).get("seq", 0)), meta.stem))
            except (ValueError, OSError):
                out.append((0, meta.stem))
        return sorted(out)

    def _validate_tensor(self, t: np.ndarray) -> None:
        n = len(self.protocol.hidden_indices)
        fpw = self.protocol.raw["frontend"]["frames_per_window"]
        if t.dtype != np.float16:
            raise StaleCacheError(f"tensor dtype {t.dtype}, expected float16")
        if t.ndim != 3 or t.shape[0] != n or t.shape[2] != self.protocol.hidden_width or t.shape[1] != fpw:
            raise StaleCacheError(
                f"tensor shape {t.shape}, expected ({n}, {fpw}, {self.protocol.hidden_width}); "
                "single-layer or wrong-width caches are not accepted")
        if not np.all(np.isfinite(t)):
            raise StaleCacheError("tensor contains non-finite values")

    def put(self, c: Dict[str, Any], tensor: np.ndarray) -> str:
        tensor = np.asarray(tensor)
        if tensor.dtype != np.float16:
            if not np.all(np.isfinite(tensor)):
                raise CacheError("refusing to cache non-finite features")
            tensor = tensor.astype(np.float16)
        self._validate_tensor(tensor)
        key = cache_key(c)
        npy, meta = self._paths(key)
        seq = max([s for s, _ in self._entries()] + [0]) + 1
        np.save(npy, tensor, allow_pickle=False)
        meta.write_text(json.dumps({"key": key, "contract": c, "feature_digest": feature_digest(tensor),
                                    "shape": list(tensor.shape), "seq": seq}, sort_keys=True), "utf-8")
        for _, stem in self._entries()[:-self.max_entries]:
            for p in self._paths(stem):
                p.unlink(missing_ok=True)
        return key

    def get(self, c: Dict[str, Any]) -> np.ndarray:
        key = cache_key(c)
        npy, meta = self._paths(key)
        if not npy.is_file() or not meta.is_file():
            raise CacheMiss(key)
        try:
            m = loads_strict(meta.read_text("utf-8"))
        except ValueError as e:
            raise StaleCacheError(f"unreadable metadata: {e}") from None
        if m.get("key") != key:
            raise StaleCacheError("metadata key does not match file name")
        stored = m.get("contract")
        if stored != c:
            diff = sorted(k for k in set(c) | set(stored or {}) if (stored or {}).get(k) != c.get(k))
            raise StaleCacheError(f"entry contract differs in {diff}")
        t = np.load(npy, allow_pickle=False)
        self._validate_tensor(t)
        if feature_digest(t) != m.get("feature_digest"):
            raise StaleCacheError("tensor bytes do not match the recorded feature digest")
        return t


def _check_extracted(t: np.ndarray, protocol: Protocol) -> np.ndarray:
    t = np.asarray(t)
    fpw = protocol.raw["frontend"]["frames_per_window"]
    if t.shape != (len(protocol.hidden_indices), fpw, protocol.hidden_width):
        raise CacheError(f"extractor returned shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise CacheError("extractor returned non-finite features")
    return t


def extract_condition(window: np.ndarray, condition: str, protocol: Protocol,
                      extractor: Callable[[np.ndarray], np.ndarray],
                      codec_fn: Callable[[np.ndarray, str], np.ndarray],
                      cache: Optional[FeatureCache] = None, require_pinned: bool = False) -> np.ndarray:
    """Codec first, then frontend. Returns float16 features (12, T, 768).

    The input digest is taken on the window BEFORE the codec, so all five
    conditions of one trial share it. With a cache, a valid hit is returned;
    a stale entry raises rather than being silently regenerated.
    """
    c = contract(protocol, condition, _input_digest(window), require_pinned=require_pinned)
    if cache is not None:
        try:
            return cache.get(c)
        except CacheMiss:
            pass
    degraded = codec_fn(window, condition)
    feats = _check_extracted(extractor(np.asarray(degraded)), protocol).astype(np.float16)
    if cache is not None:
        cache.put(c, feats)
    return feats


def assert_cache_matches_fresh(cached: np.ndarray, fresh: np.ndarray, protocol: Protocol) -> float:
    """Compare a cached tensor with a freshly extracted one. Returns max abs error."""
    tol = protocol.raw["audio"]["cache_tolerance"]
    a, b = np.asarray(cached, dtype=np.float32), np.asarray(fresh, dtype=np.float32)
    if a.shape != b.shape:
        raise CacheError(f"shape mismatch {a.shape} vs {b.shape}")
    if not np.allclose(a, b, atol=tol["atol"], rtol=tol["rtol"]):
        raise CacheError(f"cached and fresh features differ by {float(np.max(np.abs(a - b))):.6g}")
    return float(np.max(np.abs(a - b)))


# --- legacy ml/extract_cm_features.py single-layer cache ------------------------------------

def legacy_cache_sidecar(npy_path: Path) -> Path:
    return Path(str(npy_path) + ".meta.json")


def legacy_cache_expected(model_id: str, layer_index: int, eval_mode: bool, source_path: str,
                          window_samples: int = 64000) -> Dict[str, Any]:
    """What the legacy extractor must record, keyed by the full source path (not just the stem)."""
    return {"model_id": model_id, "layer_index": int(layer_index), "eval_mode": bool(eval_mode),
            "window_samples": int(window_samples), "dtype": "float16",
            "source_sha256": hashlib.sha256(str(source_path).encode()).hexdigest()}


def legacy_cache_reusable(npy_path: Path, expected: Dict[str, Any]) -> bool:
    """True only when a non-empty tensor has a sidecar equal to ``expected``.

    The legacy extractor reused any non-empty file with a matching stem, which
    accepted stale layers, another model, or another source with the same name.
    """
    npy_path = Path(npy_path)
    side = legacy_cache_sidecar(npy_path)
    try:
        if not (npy_path.is_file() and npy_path.stat().st_size > 0 and side.is_file()):
            return False
        return loads_strict(side.read_text("utf-8")) == expected
    except (ValueError, OSError):
        return False


def legacy_cache_write_sidecar(npy_path: Path, expected: Dict[str, Any]) -> None:
    legacy_cache_sidecar(Path(npy_path)).write_text(json.dumps(expected, sort_keys=True), "utf-8")
