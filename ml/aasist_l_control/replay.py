"""Replay/control adapter: scores AASIST-L on E's roster and emits E's prediction rows.

Consumes E's interfaces only (``Protocol``, ``validate_roster``, prediction schema, scoring
rules, ``audit_run``). Calibrates per seed on development genuine rows of the four non-clean
conditions and never on lock rows. Feature extraction is injected (``provider``), so this module
never touches audio, WavLM or a real checkpoint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from . import adapter
from ._shared import ensure_paired_eval

ensure_paired_eval()

from ml.paired_eval import features as pe_features  # noqa: E402
from ml.paired_eval import scoring  # noqa: E402
from ml.paired_eval.audit import audit_run  # noqa: E402
from ml.paired_eval.protocol import Protocol  # noqa: E402
from ml.paired_eval.schemas import validate_prediction_record, validate_roster  # noqa: E402

#: provider(trial_row) -> float16 array (12, T, 768): hidden states 0..11 of the (codec-degraded) window.
FeatureProvider = Callable[[Mapping[str, Any]], np.ndarray]


class ReplayError(RuntimeError):
    """The replay cannot be run or a row violates the protocol. Never degraded to a partial result."""


@dataclass
class ControlRun:
    dev_predictions: List[Dict[str, Any]] = field(default_factory=list)
    lock_predictions: List[Dict[str, Any]] = field(default_factory=list)
    calibrations: Dict[int, Dict[str, Any]] = field(default_factory=dict)  # seed -> threshold, id, n_dev
    model_digests: Dict[int, str] = field(default_factory=dict)


def _features_for(row: Mapping[str, Any], provider: FeatureProvider, protocol: Protocol) -> np.ndarray:
    t = np.asarray(provider(row))
    fpw = protocol.raw["frontend"]["frames_per_window"]
    if t.dtype != np.float16 or t.shape != (len(protocol.hidden_indices), fpw, protocol.hidden_width):
        raise ReplayError(f"provider returned {t.dtype} {t.shape} for {row['trial_id']}/{row['condition']}; "
                          f"expected float16 ({len(protocol.hidden_indices)}, {fpw}, {protocol.hidden_width})")
    if not np.all(np.isfinite(t)):
        raise ReplayError(f"non-finite features for {row['trial_id']}/{row['condition']}")
    want = row["feature_digest"]
    if want is not None and pe_features.feature_digest(t) != want:
        raise ReplayError(f"feature digest mismatch for {row['trial_id']}/{row['condition']}: "
                          "the consumed tensor is not the one the roster recorded")
    return t


def _score_row(runner: adapter.AasistLRunner, row: Mapping[str, Any], provider: FeatureProvider,
               protocol: Protocol) -> Dict[str, Any]:
    t = _features_for(row, provider, protocol)
    feats = [torch.from_numpy(t[i].astype(np.float32))[None] for i in range(t.shape[0])]
    adapter.require_head_minimum(int(row["valid_samples"]))
    vf = adapter.valid_frames_from_samples(int(row["valid_samples"]))
    t0 = time.perf_counter()
    logits = runner.logits(feats, [vf])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    ls, lg = float(logits[0, 0]), float(logits[0, 1])
    return {"logit_spoof": ls, "logit_genuine": lg, "score": scoring.score_from_logits(ls, lg),
            "feature_digest": pe_features.feature_digest(t), "latency_ms": latency_ms}


def _prediction(row, seed, loaded, scored, threshold, cid, peak_memory_mb) -> Dict[str, Any]:
    rec = {
        "trial_id": row["trial_id"], "condition": row["condition"], "split": row["split"],
        "head_id": adapter.HEAD_ID, "seed": int(seed), "label": row["label"], "attack_id": row["attack_id"],
        "group_id": row["group_id"], "logit_spoof": scored["logit_spoof"], "logit_genuine": scored["logit_genuine"],
        "score": scored["score"], "threshold": float(threshold), "calibration_id": cid,
        "decision": scoring.decide(scored["score"], threshold), "feature_digest": scored["feature_digest"],
        "input_digest": row["input_digest"], "model_digest": loaded.model_digest,
        "latency_ms": scored["latency_ms"], "peak_memory_mb": float(peak_memory_mb)}
    return rec


def run_control(payloads: Mapping[int, Mapping[str, Any]], roster_rows: Sequence[Mapping[str, Any]],
                provider: FeatureProvider, protocol: Protocol, peak_memory_mb: float = 0.0) -> ControlRun:
    """Score every eligible roster cell for each seed.

    ``payloads`` maps seed -> strict AASIST-L payload (E's schema). A payload that already carries
    a calibration is accepted only if the development rows reproduce it bit for bit.
    ``peak_memory_mb`` is recorded as given (0.0 = not measured here).
    """
    roster = validate_roster([dict(r) for r in roster_rows], protocol)
    dev_cells = [roster.by_key[k] for k in roster.eligible_keys("dev")
                 if roster.by_key[k]["label"] == "bonafide" and k[1] in protocol.dev_calibration]
    lock_cells = [roster.by_key[k] for k in roster.eligible_keys("lock")]
    if not dev_cells:
        raise ReplayError("no eligible development genuine rows to calibrate on")
    if not lock_cells:
        raise ReplayError("no eligible lock rows")
    if set(payloads) != set(protocol.seeds):
        raise ReplayError(f"payload seeds {sorted(payloads)} != protocol seeds {list(protocol.seeds)}")

    run = ControlRun()
    for seed in sorted(payloads):
        loaded = adapter.load(payloads[seed], protocol, require_calibration=False)
        if loaded.seed != seed:
            raise ReplayError(f"payload for seed {seed} was exported for seed {loaded.seed}")
        runner = adapter.AasistLRunner(loaded)
        dev_scored = [(r, _score_row(runner, r, provider, protocol)) for r in dev_cells]
        dev_scores = [s["score"] for _, s in dev_scored]
        thr = scoring.calibrate_threshold(dev_scores)
        cid = scoring.calibration_id(adapter.HEAD_ID, seed, protocol.digest, dev_scores)
        if loaded.threshold is not None and (loaded.threshold != thr or loaded.calibration_id != cid):
            raise ReplayError(f"seed {seed}: payload calibration does not match development rows "
                              "(thresholds are not borrowed)")
        run.calibrations[seed] = {"threshold": thr, "calibration_id": cid, "n_dev": len(dev_scores)}
        run.model_digests[seed] = loaded.model_digest
        run.dev_predictions += [_prediction(r, seed, loaded, s, thr, cid, peak_memory_mb) for r, s in dev_scored]
        for r in lock_cells:
            run.lock_predictions.append(_prediction(r, seed, loaded, _score_row(runner, r, provider, protocol),
                                                    thr, cid, peak_memory_mb))
    for rec in run.dev_predictions + run.lock_predictions:
        validate_prediction_record(rec, protocol)
    return run


def recompute_decisions(predictions: Sequence[Mapping[str, Any]], threshold_decimals: Optional[int] = None
                        ) -> List[Dict[str, Any]]:
    """Recompute score and decision from logits at full float64 precision.

    Returns one dict per row whose stored score or decision differs. With ``threshold_decimals`` the
    threshold is first rounded, which shows how many decisions a rounded published threshold flips.
    """
    out = []
    for r in predictions:
        s = scoring.score_from_logits(r["logit_spoof"], r["logit_genuine"])
        thr = r["threshold"] if threshold_decimals is None else round(r["threshold"], threshold_decimals)
        d = scoring.decide(s, thr)
        if r["score"] != s or r["decision"] != d:
            out.append({"trial_id": r["trial_id"], "condition": r["condition"], "seed": r["seed"],
                        "stored_score": r["score"], "score": s, "stored_decision": r["decision"], "decision": d})
    return out


def audit_control(protocol: Protocol, roster_rows: Sequence[Mapping[str, Any]], run: ControlRun,
                  candidate_dev: Sequence[Mapping[str, Any]] = (),
                  candidate_lock: Sequence[Mapping[str, Any]] = (), run_bootstrap: bool = False):
    """E's independent audit over the control rows. ``audit_run`` expects both heads: without G's rows
    it reports ``missing_head`` for ``mamba2_bidir``, which is the correct answer for a control alone."""
    return audit_run(protocol, roster_rows, list(run.dev_predictions) + list(candidate_dev),
                     list(run.lock_predictions) + list(candidate_lock), run_bootstrap=run_bootstrap)
