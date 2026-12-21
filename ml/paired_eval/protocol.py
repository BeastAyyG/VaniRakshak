"""Load and validate the versioned paired-evaluation protocol.

The canonical machine-readable protocol is docs/evaluation/paired-protocol-v1.json.
Fields that need an owner decision carry ``"status": "proposed"`` or
``"status": "pending"``. ``validate_protocol(require_locked=True)`` refuses a
protocol that still has any of them, so a locked evaluation cannot start on an
unapproved or unpinned protocol.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "docs" / "evaluation" / "paired-protocol-v1.json"

EXPECTED_CONDITIONS = ["clean", "g711u", "g711a", "amrnb_12k2", "amrwb_12k65"]
EXPECTED_NARROWBAND = ["g711u", "g711a", "amrnb_12k2"]
EXPECTED_SEEDS = [42, 43, 44]
EXPECTED_HEADS = ["aasist_l", "mamba2_bidir"]
SPLITS = ("train", "dev", "lock")


class ProtocolError(ValueError):
    """The protocol document is malformed, inconsistent or not locked."""


def _reject_constant(name: str):
    raise ProtocolError(f"non-finite JSON literal {name} is not allowed")


def loads_strict(text: str) -> Any:
    """json.loads that rejects NaN/Infinity and duplicate keys."""

    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ProtocolError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=pairs)


def load_protocol(path: Path = PROTOCOL_PATH) -> Dict[str, Any]:
    return loads_strict(Path(path).read_text(encoding="utf-8"))


def protocol_digest(protocol: Dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON form (sorted keys, no whitespace)."""
    canon = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _unsettled(node: Any, path: str = "") -> List[str]:
    """Paths of every sub-object whose status is 'proposed' or 'pending'."""
    found: List[str] = []
    if isinstance(node, dict):
        if node.get("status") in ("proposed", "pending", "draft_unlocked"):
            found.append(path or "<root>")
        for k, v in node.items():
            found.extend(_unsettled(v, f"{path}.{k}" if path else k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found.extend(_unsettled(v, f"{path}[{i}]"))
    return found


def unsettled_fields(protocol: Dict[str, Any]) -> List[str]:
    return sorted(set(_unsettled(protocol)))


def validate_protocol(protocol: Dict[str, Any], require_locked: bool = False) -> None:
    """Structural checks that every consumer relies on. Raises ProtocolError."""
    try:
        fe = protocol["frontend"]
        au = protocol["audio"]
        co = protocol["conditions"]
        he = protocol["heads"]
        ca = protocol["calibration"]
        un = protocol["uncertainty"]
        ro = protocol["roster"]
    except KeyError as e:
        raise ProtocolError(f"missing protocol section {e}") from None

    if fe["hidden_state_indices"] != list(range(12)):
        raise ProtocolError("hidden_state_indices must be exactly 0..11")
    if fe["hidden_width"] != 768:
        raise ProtocolError("hidden_width must be 768")
    if au["channels"] != 1 or au["sample_rate_hz"] != 16000 or au["window_samples"] != 64000:
        raise ProtocolError("audio must be mono 16 kHz with 64,000-sample windows")
    if co["all"] != EXPECTED_CONDITIONS:
        raise ProtocolError(f"conditions.all must be {EXPECTED_CONDITIONS}")
    if co["narrowband"] != EXPECTED_NARROWBAND:
        raise ProtocolError(f"conditions.narrowband must be {EXPECTED_NARROWBAND}")
    if co["dev_calibration"] != [c for c in EXPECTED_CONDITIONS if c != "clean"]:
        raise ProtocolError("dev_calibration must be the four non-clean conditions")
    fv = fe["revision"]["value"]
    dv = fe["weights_digest_sha256"]["value"]
    if fv is not None and not re.fullmatch(r"[0-9a-f]{40}", str(fv)):
        raise ProtocolError("frontend.revision.value must be a 40-hex commit SHA")
    if dv is not None and not re.fullmatch(r"[0-9a-f]{64}", str(dv)):
        raise ProtocolError("frontend.weights_digest_sha256.value must be a SHA-256 hex digest")
    if not fe.get("verification_before_use", {}).get("required"):
        raise ProtocolError("frontend.verification_before_use.required must be true")
    lm = fe.get("layer_merge", {})
    if (lm.get("kind") != "softmax_over_hidden_states" or lm.get("init") != "zeros"
            or lm.get("hidden_state_indices") != list(range(12))
            or lm.get("applies_to") != EXPECTED_HEADS):
        raise ProtocolError("layer_merge must be a zero-initialised softmax over hidden states 0..11 for both heads")
    mf, ms = au.get("min_frames_for_head"), au.get("min_valid_samples_for_head")
    if mf != 4 or ms != (mf - 1) * 320 + 400:
        raise ProtocolError("min_valid_samples_for_head must equal (min_frames_for_head - 1) * 320 + 400 with 4 frames")
    if "too_short_for_head" not in ro["exclusion_reasons"]:
        raise ProtocolError("roster.exclusion_reasons must include too_short_for_head")
    if not co.get("codec_before_extraction"):
        raise ProtocolError("codec must be applied before feature extraction")
    if he["seeds"] != EXPECTED_SEEDS:
        raise ProtocolError(f"seeds must be {EXPECTED_SEEDS}")
    if he["ids"] != EXPECTED_HEADS:
        raise ProtocolError(f"head ids must be {EXPECTED_HEADS}")
    if he["num_logits"] != 2 or he["logit_order"] != ["spoof", "genuine"]:
        raise ProtocolError("two logits ordered (spoof, genuine) are required")
    if ca["percentile"] != 5.0 or ca["interpolation"] != "linear":
        raise ProtocolError("calibration must be the 5th percentile with linear interpolation")
    if un["n_resamples"] < 10000:
        raise ProtocolError("bootstrap needs at least 10,000 resamples")
    if un["sparse_cell_policy"] not in un["sparse_cell_policy_options"]:
        raise ProtocolError("sparse_cell_policy is not one of its options")
    for key in ("attack_floor_min_spoof_n", "attack_floor_min_groups", "clean_bonafide_floor_min_n"):
        v = ro[key]["value"] if isinstance(ro[key], dict) else ro[key]
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ProtocolError(f"roster.{key} must be a positive integer")
    for k, v in protocol["budgets"].items():
        if isinstance(v, float) and not math.isfinite(v):
            raise ProtocolError(f"budgets.{k} must be finite")

    if require_locked:
        bad = unsettled_fields(protocol)
        if bad:
            raise ProtocolError("protocol is not locked; unsettled fields: " + ", ".join(bad))
        so = protocol["approval"].get("owner_signoff")
        if not isinstance(so, dict) or not so.get("by") or not so.get("date"):
            raise ProtocolError("owner_signoff is missing")
        if not (protocol.get("acoustic_calibration") or {}).get("rule"):
            raise ProtocolError("acoustic_calibration.rule is missing")


@dataclass(frozen=True)
class Protocol:
    """Typed view over the fields the harness uses."""

    raw: Dict[str, Any]
    digest: str
    conditions: tuple
    narrowband: tuple
    dev_calibration: tuple
    seeds: tuple
    head_ids: tuple
    min_spoof_n: int
    min_groups: int
    min_clean_bonafide_n: int
    window_samples: int
    hidden_indices: tuple
    hidden_width: int
    exclusion_reasons: tuple
    n_resamples: int
    bootstrap_seed: int
    sparse_policy: str
    min_valid_samples_for_head: int
    layer_merge: Dict[str, Any]

    @staticmethod
    def from_dict(raw: Dict[str, Any], require_locked: bool = False) -> "Protocol":
        validate_protocol(raw, require_locked=require_locked)
        ro = raw["roster"]
        return Protocol(
            raw=raw,
            digest=protocol_digest(raw),
            conditions=tuple(raw["conditions"]["all"]),
            narrowband=tuple(raw["conditions"]["narrowband"]),
            dev_calibration=tuple(raw["conditions"]["dev_calibration"]),
            seeds=tuple(raw["heads"]["seeds"]),
            head_ids=tuple(raw["heads"]["ids"]),
            min_spoof_n=int(ro["attack_floor_min_spoof_n"]["value"]),
            min_groups=int(ro["attack_floor_min_groups"]["value"]),
            min_clean_bonafide_n=int(ro["clean_bonafide_floor_min_n"]["value"]),
            window_samples=int(raw["audio"]["window_samples"]),
            hidden_indices=tuple(raw["frontend"]["hidden_state_indices"]),
            hidden_width=int(raw["frontend"]["hidden_width"]),
            exclusion_reasons=tuple(ro["exclusion_reasons"]),
            n_resamples=int(raw["uncertainty"]["n_resamples"]),
            bootstrap_seed=int(raw["uncertainty"]["seed"]),
            sparse_policy=str(raw["uncertainty"]["sparse_cell_policy"]),
            min_valid_samples_for_head=int(raw["audio"]["min_valid_samples_for_head"]),
            layer_merge=dict(raw["frontend"]["layer_merge"]),
        )

    @staticmethod
    def load(path: Path = PROTOCOL_PATH, require_locked: bool = False) -> "Protocol":
        return Protocol.from_dict(load_protocol(path), require_locked=require_locked)
