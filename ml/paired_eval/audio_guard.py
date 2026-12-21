"""Fail-closed audio loading and the pinned crop/pad/mask/normalisation rule.

A failed load is an error or an explicit, counted exclusion. It is never a
zero window that keeps its label, because that silently turns a missing file
into a confident "silence" example.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64000
FRAMES_PER_WINDOW = 199
MIN_FRAMES_FOR_HEAD = 4
MIN_VALID_SAMPLES_FOR_HEAD = (MIN_FRAMES_FOR_HEAD - 1) * 320 + 400  # 1,360


def head_eligible(valid_samples: int) -> bool:
    """True when the clip has enough valid audio for every head (>= 4 WavLM frames).

    ``frame_mask`` keeps one frame for very short clips only so it is never empty;
    it does not make such a clip scorable. The roster must exclude them (too_short_for_head).
    """
    return valid_samples >= MIN_VALID_SAMPLES_FOR_HEAD


class AudioLoadError(RuntimeError):
    """Audio could not be read or is unusable. Never converted to a zero window."""


@dataclass
class Window:
    samples: np.ndarray  # (64000,) float32, normalised over valid samples, zero padded
    start: int
    end: int
    valid_samples: int

    @property
    def frame_mask(self) -> np.ndarray:
        return frame_mask(self.valid_samples)


def frame_mask(valid_samples: int, window_samples: int = WINDOW_SAMPLES,
               n_frames: int = FRAMES_PER_WINDOW) -> np.ndarray:
    """Bool mask over WavLM frames; a frame is valid if its 400-sample receptive field lies inside the valid audio (at least one frame is kept)."""
    if not 0 < valid_samples <= window_samples:
        raise AudioLoadError(f"valid_samples {valid_samples} outside 1..{window_samples}")
    valid_frames = max(1, min(n_frames, (valid_samples - 400) // 320 + 1))
    m = np.zeros(n_frames, dtype=bool)
    m[:valid_frames] = True
    return m


def prepare_window(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, mode: str = "eval",
                   rng: Optional[np.random.Generator] = None,
                   window_samples: int = WINDOW_SAMPLES) -> Window:
    """Mono 16 kHz audio -> pinned 64,000-sample window.

    eval: centre crop. train: seeded random crop (rng required). Normalisation is
    per-window zero mean / unit variance over the valid samples, before padding.
    """
    if sample_rate != SAMPLE_RATE:
        raise AudioLoadError(f"expected {SAMPLE_RATE} Hz, got {sample_rate}; resample before the protocol")
    x = np.asarray(audio)
    if x.ndim != 1:
        raise AudioLoadError("audio must be mono (1-D)")
    if x.size == 0:
        raise AudioLoadError("empty audio")
    x = x.astype(np.float32, copy=False)
    if not np.all(np.isfinite(x)):
        raise AudioLoadError("audio contains non-finite samples")
    n = x.size
    if n > window_samples:
        if mode == "eval":
            start = (n - window_samples) // 2
        elif mode == "train":
            if rng is None:
                raise AudioLoadError("train mode needs a seeded rng")
            start = int(rng.integers(0, n - window_samples + 1))
        else:
            raise AudioLoadError(f"unknown mode {mode!r}")
        seg = x[start:start + window_samples]
    else:
        start, seg = 0, x
    valid = int(seg.size)
    std = float(np.std(seg))
    seg = (seg - np.mean(seg)) / std if std > 1e-6 else seg - np.mean(seg)
    out = np.zeros(window_samples, dtype=np.float32)
    out[:valid] = seg.astype(np.float32)
    return Window(out, start, start + valid, valid)


def input_digest(window: np.ndarray) -> str:
    """SHA-256 of the little-endian float32 window bytes (before any codec)."""
    return hashlib.sha256(np.ascontiguousarray(window, dtype="<f4").tobytes()).hexdigest()


@dataclass
class LoadFailureTracker:
    """Counts failed loads and aborts once the allowed budget is exceeded.

    ``max_failures=0`` (the evaluation setting) aborts on the first failure.
    """

    max_failures: int = 0
    max_fraction: float = 0.0
    total: int = 0
    failures: List[Tuple[str, str]] = field(default_factory=list)

    def ok(self) -> None:
        self.total += 1

    def failed(self, path: str, exc: BaseException) -> None:
        self.total += 1
        self.failures.append((str(path), f"{type(exc).__name__}: {exc}"))
        self.check()

    def check(self) -> None:
        n = len(self.failures)
        if n and (n > self.max_failures and (self.total == 0 or n / self.total > self.max_fraction)):
            raise AudioLoadError(
                f"{n} of {self.total} audio loads failed (allowed {self.max_failures} / "
                f"{self.max_fraction:.4%}); first: {self.failures[0]}")


def load_audio_strict(path: str, reader: Optional[Callable] = None) -> Tuple[np.ndarray, int]:
    """Read audio via soundfile (or an injected reader); wrap any failure in AudioLoadError."""
    try:
        if reader is None:
            import soundfile as sf

            reader = lambda p: sf.read(p, dtype="float32")  # noqa: E731
        data, sr = reader(path)
        data = np.asarray(data)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32, copy=False), int(sr)
    except AudioLoadError:
        raise
    except Exception as e:  # noqa: BLE001 - every reader failure must surface
        raise AudioLoadError(f"cannot load audio {path}: {type(e).__name__}: {e}") from e
