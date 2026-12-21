"""Stage-by-stage runtime parity comparison and the runtime-vs-protocol preprocessing difference.

A parity claim needs inputs, features, logits, thresholds, offsets and decisions compared
separately. ``compare_stages`` never short-circuits: every stage is reported, and ``first_divergence``
names the earliest stage that differs. Pure functions; no model or audio is loaded.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

STAGES = ("inputs", "features", "logits", "thresholds", "offsets", "decisions")


def runtime_llr(raw_score: float, operating_threshold: float, natural_offset: float = 0.0) -> float:
    """Deployed scorer arithmetic (vanirakshak/detectors/cm_aasist.py:273-275):
    ``llr = (logit_genuine - logit_spoof) - operating_threshold + natural_offset``."""
    return float(np.float64(raw_score) - np.float64(operating_threshold) + np.float64(natural_offset))


def runtime_style_window(audio: np.ndarray, window_samples: int = 64000) -> np.ndarray:
    """The deployed preprocessing (cm_aasist.py:236-247): zero-pad or centre-crop to 4 s, THEN
    normalise over the whole window including padding. Differs from the protocol for audio < 4 s."""
    x = np.asarray(audio, dtype=np.float32).ravel()
    if x.size < window_samples:
        p = np.zeros(window_samples, dtype=np.float32)
        p[: x.size] = x
        x = p
    elif x.size > window_samples:
        s = (x.size - window_samples) // 2
        x = x[s:s + window_samples]
    std = float(np.std(x))
    if std > 1e-6:
        x = (x - float(np.mean(x))) / std
    return x.astype(np.float32)


def _close(a, b, atol: float, rtol: float) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=atol, rtol=rtol))


def compare_stages(a: Mapping[str, Any], b: Mapping[str, Any], feature_atol: float = 1e-3,
                   feature_rtol: float = 1e-3, logit_atol: float = 1e-4) -> Dict[str, Any]:
    """Compare two records stage by stage. Keys per record: input_digest, features, logits (2,),
    threshold, offset, decision. A missing key in either record fails that stage (never assumed equal)."""
    def get(k):
        return a.get(k), b.get(k)

    res: Dict[str, Dict[str, Any]] = {}
    x, y = get("input_digest")
    res["inputs"] = {"ok": x is not None and x == y}
    x, y = get("features")
    res["features"] = {"ok": x is not None and y is not None and np.shape(x) == np.shape(y)
                       and _close(x, y, feature_atol, feature_rtol)}
    x, y = get("logits")
    res["logits"] = {"ok": x is not None and y is not None and np.shape(x) == np.shape(y)
                     and _close(x, y, logit_atol, 0.0)}
    x, y = get("threshold")
    res["thresholds"] = {"ok": x is not None and y is not None and float(x) == float(y)}
    x, y = get("offset")
    res["offsets"] = {"ok": x is not None and y is not None and float(x) == float(y)}
    x, y = get("decision")
    res["decisions"] = {"ok": x is not None and x == y}
    first: Optional[str] = next((s for s in STAGES if not res[s]["ok"]), None)
    return {"stages": res, "first_divergence": first, "parity": first is None}
