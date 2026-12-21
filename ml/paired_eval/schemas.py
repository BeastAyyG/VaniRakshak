"""Trial (roster) and prediction record schemas with strict validators.

Records are plain dicts (one JSON object per line). Validators reject missing
or unknown fields, wrong types, non-finite numbers, bad digests, mislabeled or
inconsistent trials, duplicates, split leakage and incomplete condition grids.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .protocol import SPLITS, Protocol, loads_strict

LABELS = ("bonafide", "spoof")
DECISIONS = ("genuine", "spoof")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

TRIAL_FIELDS: Dict[str, str] = {
    "trial_id": "str, stable and unique per source utterance",
    "group_id": "str, source family incl. every codec derivative; the independence unit",
    "speaker_group_id": "str",
    "target_group_id": "str|null, spoof target identity; null for bonafide",
    "label": "bonafide|spoof",
    "attack_id": "str for spoof, null for bonafide",
    "split": "train|dev|lock",
    "condition": "one of protocol conditions.all",
    "window_start": "int sample offset of the window in the 16 kHz mono source",
    "window_end": "int, exclusive",
    "valid_samples": "int, end - start, <= 64000; fewer means zero padded",
    "input_digest": "sha256 hex of the 16 kHz mono float32 window before codec",
    "feature_digest": "sha256 hex of the cached float16 feature tensor, or null before extraction",
    "eligible": "bool",
    "exclusion_reason": "str from protocol roster.exclusion_reasons when not eligible, else null",
}

PREDICTION_FIELDS: Dict[str, str] = {
    "trial_id": "str",
    "condition": "str",
    "split": "dev|lock",
    "head_id": "aasist_l|mamba2_bidir",
    "seed": "int in protocol seeds",
    "label": "bonafide|spoof, echo of the roster; audited against it",
    "attack_id": "str|null, echo of the roster",
    "group_id": "str, echo of the roster",
    "logit_spoof": "finite float, logit index 0",
    "logit_genuine": "finite float, logit index 1",
    "score": "finite float, must equal logit_genuine - logit_spoof",
    "threshold": "finite float, full precision",
    "calibration_id": "str, identifies the per-head per-seed calibration",
    "decision": "genuine|spoof, genuine iff score >= threshold",
    "feature_digest": "sha256 hex of the consumed feature tensor",
    "input_digest": "sha256 hex, echo of the roster",
    "model_digest": "sha256 hex of the exported head state",
    "latency_ms": "finite float >= 0",
    "peak_memory_mb": "finite float >= 0",
}


class SchemaError(ValueError):
    """A record or roster violates the schema."""


def read_jsonl(text: str) -> List[Dict[str, Any]]:
    """Parse JSON lines strictly (no NaN/Infinity, no duplicate keys, objects only)."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = loads_strict(line)
        except ValueError as e:
            raise SchemaError(f"line {n}: {e}") from None
        if not isinstance(rec, dict):
            raise SchemaError(f"line {n}: record is not an object")
        out.append(rec)
    return out


def dumps_jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)


def _keys(rec: Mapping[str, Any], fields: Mapping[str, str], what: str) -> None:
    missing = [k for k in fields if k not in rec]
    extra = [k for k in rec if k not in fields]
    if missing:
        raise SchemaError(f"{what}: missing fields {missing}")
    if extra:
        raise SchemaError(f"{what}: unknown fields {extra}")


def _str(rec, k, what, nullable=False):
    v = rec[k]
    if v is None and nullable:
        return None
    if not isinstance(v, str) or not v or v != v.strip():
        raise SchemaError(f"{what}: {k} must be a non-empty trimmed string, got {v!r}")
    return v


def _int(rec, k, what):
    v = rec[k]
    if isinstance(v, bool) or not isinstance(v, int):
        raise SchemaError(f"{what}: {k} must be an integer, got {v!r}")
    return v


def _float(rec, k, what, nonneg=False):
    v = rec[k]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SchemaError(f"{what}: {k} must be a finite number, got {v!r}")
    if nonneg and v < 0:
        raise SchemaError(f"{what}: {k} must be >= 0")
    return float(v)


def _digest(rec, k, what, nullable=False):
    v = rec[k]
    if v is None and nullable:
        return None
    if not isinstance(v, str) or not _HEX64.match(v):
        raise SchemaError(f"{what}: {k} must be a lowercase sha256 hex digest")
    return v


def validate_trial_record(rec: Mapping[str, Any], protocol: Protocol) -> None:
    what = f"trial {rec.get('trial_id')!r}/{rec.get('condition')!r}"
    _keys(rec, TRIAL_FIELDS, what)
    for k in ("trial_id", "group_id", "speaker_group_id"):
        _str(rec, k, what)
    label = rec["label"]
    if label not in LABELS:
        raise SchemaError(f"{what}: label must be one of {LABELS}")
    if label == "spoof":
        _str(rec, "attack_id", what)
        _str(rec, "target_group_id", what)
    else:
        if rec["attack_id"] is not None or rec["target_group_id"] is not None:
            raise SchemaError(f"{what}: bonafide trials must have null attack_id and target_group_id")
    if rec["split"] not in SPLITS:
        raise SchemaError(f"{what}: split must be one of {SPLITS}")
    if rec["condition"] not in protocol.conditions:
        raise SchemaError(f"{what}: unknown condition")
    s, e, v = (_int(rec, k, what) for k in ("window_start", "window_end", "valid_samples"))
    if s < 0 or e <= s or e - s != v or v > protocol.window_samples:
        raise SchemaError(f"{what}: invalid window bounds start={s} end={e} valid={v}")
    _digest(rec, "input_digest", what)
    _digest(rec, "feature_digest", what, nullable=True)
    if not isinstance(rec["eligible"], bool):
        raise SchemaError(f"{what}: eligible must be a bool")
    reason = rec["exclusion_reason"]
    if rec["eligible"]:
        if reason is not None:
            raise SchemaError(f"{what}: eligible trials must not carry an exclusion_reason")
    elif reason not in protocol.exclusion_reasons:
        raise SchemaError(f"{what}: exclusion_reason {reason!r} is not in the protocol list")
    short = v < protocol.min_valid_samples_for_head
    if rec["eligible"] and short:
        raise SchemaError(
            f"{what}: {v} valid samples is below the head minimum "
            f"{protocol.min_valid_samples_for_head}; declare exclusion_reason too_short_for_head")
    if reason == "too_short_for_head" and not short:
        raise SchemaError(f"{what}: too_short_for_head is not allowed with {v} valid samples")


class Roster:
    """Validated lock/dev roster, indexed by (trial_id, condition)."""

    def __init__(self, records: List[Dict[str, Any]], protocol: Protocol):
        self.protocol = protocol
        self.records = records
        self.by_key: Dict[Tuple[str, str], Dict[str, Any]] = {(r["trial_id"], r["condition"]): r for r in records}
        self.trials: Dict[str, Dict[str, Any]] = {}
        for r in records:
            self.trials.setdefault(r["trial_id"], r)

    def eligible_keys(self, split: Optional[str] = None) -> List[Tuple[str, str]]:
        return sorted(k for k, r in self.by_key.items() if r["eligible"] and (split is None or r["split"] == split))

    def trial_ids(self, split: Optional[str] = None, eligible_only: bool = True) -> List[str]:
        return sorted(t for t, r in self.trials.items()
                      if (split is None or r["split"] == split) and (r["eligible"] or not eligible_only))


_TRIAL_CONSTANT = ("group_id", "speaker_group_id", "target_group_id", "label", "attack_id", "split",
                   "window_start", "window_end", "valid_samples", "input_digest", "eligible", "exclusion_reason")


def validate_roster(records: List[Dict[str, Any]], protocol: Protocol) -> Roster:
    """Validate a whole roster: records, duplicates, grid, consistency, leakage."""
    if not records:
        raise SchemaError("empty roster")
    seen = set()
    for r in records:
        validate_trial_record(r, protocol)
        key = (r["trial_id"], r["condition"])
        if key in seen:
            raise SchemaError(f"duplicate roster row {key}")
        seen.add(key)

    by_trial: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_trial.setdefault(r["trial_id"], []).append(r)
    for tid, rows in by_trial.items():
        missing = [c for c in protocol.conditions if (tid, c) not in seen]
        if missing:
            raise SchemaError(f"incomplete condition grid for trial {tid!r}: missing {missing}")
        for k in _TRIAL_CONSTANT:
            if len({json.dumps(x[k]) for x in rows}) != 1:
                raise SchemaError(f"trial {tid!r}: {k} changes across conditions")

    # Group identifiers must not straddle splits (leakage), nor may trial ids.
    for key in ("group_id", "speaker_group_id", "target_group_id"):
        owner: Dict[str, str] = {}
        for tid, rows in by_trial.items():
            val = rows[0][key]
            if val is None:
                continue
            split = rows[0]["split"]
            if owner.setdefault(val, split) != split:
                raise SchemaError(f"leakage: {key} {val!r} appears in splits {owner[val]!r} and {split!r}")
    # One group_id must also not carry two different labels.
    labels: Dict[str, str] = {}
    for tid, rows in by_trial.items():
        g = rows[0]["group_id"]
        if labels.setdefault(g, rows[0]["label"]) != rows[0]["label"]:
            raise SchemaError(f"mislabeled: group {g!r} contains both labels")
    return Roster(records, protocol)


def validate_prediction_record(rec: Mapping[str, Any], protocol: Protocol) -> None:
    what = f"prediction {rec.get('head_id')!r}/{rec.get('seed')!r}/{rec.get('trial_id')!r}/{rec.get('condition')!r}"
    _keys(rec, PREDICTION_FIELDS, what)
    _str(rec, "trial_id", what)
    _str(rec, "group_id", what)
    _str(rec, "calibration_id", what)
    if rec["condition"] not in protocol.conditions:
        raise SchemaError(f"{what}: unknown condition")
    if rec["split"] not in ("dev", "lock"):
        raise SchemaError(f"{what}: split must be dev or lock")
    if rec["head_id"] not in protocol.head_ids:
        raise SchemaError(f"{what}: unknown head_id")
    if _int(rec, "seed", what) not in protocol.seeds:
        raise SchemaError(f"{what}: seed not in protocol seeds")
    if rec["label"] not in LABELS:
        raise SchemaError(f"{what}: bad label")
    if rec["label"] == "spoof":
        _str(rec, "attack_id", what)
    elif rec["attack_id"] is not None:
        raise SchemaError(f"{what}: bonafide must have null attack_id")
    for k in ("logit_spoof", "logit_genuine", "score", "threshold"):
        _float(rec, k, what)
    _float(rec, "latency_ms", what, nonneg=True)
    _float(rec, "peak_memory_mb", what, nonneg=True)
    if rec["decision"] not in DECISIONS:
        raise SchemaError(f"{what}: decision must be one of {DECISIONS}")
    for k in ("feature_digest", "input_digest", "model_digest"):
        _digest(rec, k, what)
