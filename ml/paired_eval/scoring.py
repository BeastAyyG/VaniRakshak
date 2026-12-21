"""Score, decision and threshold rules. One definition shared by exporter and auditor."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import numpy as np

GENUINE = "genuine"
SPOOF = "spoof"
LOGIT_ORDER = ("spoof", "genuine")  # index 0, index 1


def score_from_logits(logit_spoof: float, logit_genuine: float) -> float:
    """score = logit[1] - logit[0], computed in float64 from the exported logits."""
    if not (math.isfinite(logit_spoof) and math.isfinite(logit_genuine)):
        raise ValueError("non-finite logit")
    return float(np.float64(logit_genuine) - np.float64(logit_spoof))


def decide(score: float, threshold: float) -> str:
    """genuine iff score >= threshold at full float64 precision. Ties are genuine."""
    if not (math.isfinite(score) and math.isfinite(threshold)):
        raise ValueError("non-finite score or threshold")
    return GENUINE if np.float64(score) >= np.float64(threshold) else SPOOF


def calibrate_threshold(dev_genuine_scores: Sequence[float], percentile: float = 5.0) -> float:
    """5th percentile (linear interpolation) of pooled genuine dev scores."""
    a = np.asarray(list(dev_genuine_scores), dtype=np.float64)
    if a.size == 0:
        raise ValueError("no development scores to calibrate on")
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite development score")
    return float(np.percentile(a, percentile, method="linear"))


def calibration_id(head_id: str, seed: int, protocol_digest: str, dev_scores: Iterable[float]) -> str:
    """Stable id binding a threshold to head, seed, protocol and the exact dev scores."""
    h = hashlib.sha256()
    h.update(f"{head_id}|{seed}|{protocol_digest}|".encode())
    for s in dev_scores:
        h.update(repr(float(s)).encode() + b",")
    return f"{head_id}-s{seed}-{h.hexdigest()[:16]}"
