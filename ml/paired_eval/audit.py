"""Independent auditor for paired evaluation exports.

It does not trust exported decisions or thresholds. From the frozen roster and
the protocol it rebuilds the expected (head, seed, trial, condition) grid,
recomputes every score from the logits, rebuilds each per-head/per-seed
threshold from the development predictions, recomputes every decision, and
only then derives metrics. Any failure makes ``ok`` false and withholds metrics.

    report = audit_run(protocol, roster_rows, dev_predictions, lock_predictions)
    report.ok, report.failures, report.metrics, report.bootstrap
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .bootstrap import BootstrapError, paired_group_bootstrap
from .metrics import compute_metrics, eligible_cells
from .protocol import Protocol
from .schemas import Roster, SchemaError, validate_prediction_record, validate_roster
from .scoring import GENUINE, calibrate_threshold, decide, score_from_logits

# Failure codes
ROSTER_INVALID = "roster_invalid"
SCHEMA = "schema_invalid"
DUPLICATE = "duplicate_prediction"
MISSING = "missing_prediction"
UNEXPECTED = "unexpected_prediction"
MISSING_HEAD = "missing_head"
MISSING_SEED = "missing_seed"
MISSING_CONDITION = "missing_condition"
MISSING_ATTACK = "missing_attack"
INCOMPLETE_CELL = "incomplete_cell"
LABEL_MISMATCH = "label_mismatch"
METADATA_MISMATCH = "metadata_mismatch"
SCORE_MISMATCH = "score_mismatch"
WRONG_POLARITY = "wrong_polarity"
THRESHOLD_MISMATCH = "threshold_mismatch"
THRESHOLD_UNVERIFIABLE = "threshold_unverifiable"
CALIBRATION_INCONSISTENT = "calibration_inconsistent"
DECISION_MISMATCH = "decision_mismatch"
BAD_TIE = "bad_tie"
FEATURE_MISMATCH = "feature_digest_mismatch"
MODEL_DIGEST = "model_digest_inconsistent"
NO_ELIGIBLE_CELL = "no_eligible_narrowband_cell"
CLEAN_FLOOR = "clean_floor_not_met"


@dataclass
class Failure:
    code: str
    detail: str
    count: int = 1


@dataclass
class AuditReport:
    ok: bool
    failures: List[Failure] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Optional[Dict[str, Any]] = None
    bootstrap: Optional[Dict[str, Any]] = None
    gate: Optional[Dict[str, Any]] = None
    thresholds: Dict[str, float] = field(default_factory=dict)

    def codes(self) -> List[str]:
        return sorted({f.code for f in self.failures})


class _Collector:
    def __init__(self) -> None:
        self.items: Dict[Tuple[str, str], Failure] = {}

    def add(self, code: str, detail: str) -> None:
        k = (code, detail)
        if k in self.items:
            self.items[k].count += 1
        else:
            self.items[k] = Failure(code, detail)

    def list(self) -> List[Failure]:
        return list(self.items.values())


def _key(r: Mapping[str, Any]) -> Tuple[str, int, str, str]:
    return (r["head_id"], int(r["seed"]), r["trial_id"], r["condition"])


def _expected_grids(roster: Roster, protocol: Protocol):
    lock, dev = set(), set()
    for tid in roster.trial_ids("lock"):
        for c in protocol.conditions:
            for h in protocol.head_ids:
                for s in protocol.seeds:
                    lock.add((h, s, tid, c))
    for tid in roster.trial_ids("dev"):
        if roster.trials[tid]["label"] != "bonafide":
            continue
        for c in protocol.dev_calibration:
            for h in protocol.head_ids:
                for s in protocol.seeds:
                    dev.add((h, s, tid, c))
    return lock, dev


def _ingest(preds: Sequence[Mapping[str, Any]], expected, split: str, roster: Roster,
            protocol: Protocol, bad: _Collector):
    """Schema-check, deduplicate and align one split's predictions with the roster."""
    seen: Dict[Tuple, Mapping[str, Any]] = {}
    for rec in preds:
        try:
            validate_prediction_record(rec, protocol)
        except SchemaError as e:
            bad.add(SCHEMA, str(e)[:160])
            continue
        if rec["split"] != split:
            bad.add(UNEXPECTED, f"{split} file contains a {rec['split']} record")
            continue
        k = _key(rec)
        if k in seen:
            bad.add(DUPLICATE, f"duplicate prediction for {k[0]}/{k[1]}")
            continue
        if k not in expected:
            bad.add(UNEXPECTED, f"{split} prediction outside the expected grid or for an excluded trial")
            continue
        ro = roster.by_key[(rec["trial_id"], rec["condition"])]
        if rec["label"] != ro["label"]:
            bad.add(LABEL_MISMATCH, f"{rec['head_id']}/{rec['seed']}: exported label disagrees with the roster")
            continue
        if (rec["attack_id"], rec["group_id"], rec["input_digest"]) != (ro["attack_id"], ro["group_id"], ro["input_digest"]):
            bad.add(METADATA_MISMATCH, "attack, group or input digest disagrees with the roster")
            continue
        if ro["feature_digest"] is not None and rec["feature_digest"] != ro["feature_digest"]:
            bad.add(FEATURE_MISMATCH, "feature digest differs from the roster digest")
            continue
        seen[k] = rec
    return seen


def _summarise_missing(expected, seen, protocol: Protocol, roster: Roster, bad: _Collector, split: str):
    missing = expected - set(seen)
    if not missing:
        return
    bad.add(MISSING, f"{split}: {len(missing)} expected predictions are absent")
    have_heads = {k[0] for k in seen}
    have_seeds = {(k[0], k[1]) for k in seen}
    have_cond = {(k[0], k[1], k[3]) for k in seen}
    for h in protocol.head_ids:
        if h not in have_heads:
            bad.add(MISSING_HEAD, f"{split}: no predictions for head {h}")
        for s in protocol.seeds:
            if h in have_heads and (h, s) not in have_seeds:
                bad.add(MISSING_SEED, f"{split}: head {h} has no predictions for seed {s}")
    conds = protocol.conditions if split == "lock" else protocol.dev_calibration
    for h in protocol.head_ids:
        for s in protocol.seeds:
            for c in conds:
                if (h, s) in have_seeds and (h, s, c) not in have_cond:
                    bad.add(MISSING_CONDITION, f"{split}: {h}/{s} has no predictions for condition {c}")
    if split == "lock":
        miss_attacks = {roster.by_key[(k[2], k[3])]["attack_id"] for k in missing
                        if roster.by_key[(k[2], k[3])]["label"] == "spoof"}
        have_attacks = {roster.by_key[(k[2], k[3])]["attack_id"] for k in seen
                        if roster.by_key[(k[2], k[3])]["label"] == "spoof"}
        for a in sorted(miss_attacks - have_attacks):
            bad.add(MISSING_ATTACK, f"attack {a} has no predictions at all")
        cells = {(k[0], k[1], k[3], roster.by_key[(k[2], k[3])]["attack_id"]) for k in missing
                 if roster.by_key[(k[2], k[3])]["label"] == "spoof"}
        for h, s, c, a in sorted(cells):
            bad.add(INCOMPLETE_CELL, f"cell {h}/{s}/{c}/{a} is incomplete")


def audit_run(protocol: Protocol, roster_rows: Sequence[Mapping[str, Any]],
              dev_predictions: Sequence[Mapping[str, Any]],
              lock_predictions: Sequence[Mapping[str, Any]],
              baseline: str = "aasist_l", candidate: str = "mamba2_bidir",
              run_bootstrap: bool = True) -> AuditReport:
    bad = _Collector()
    try:
        roster = validate_roster([dict(r) for r in roster_rows], protocol)
    except SchemaError as e:
        bad.add(ROSTER_INVALID, str(e))
        return AuditReport(False, bad.list())

    exp_lock, exp_dev = _expected_grids(roster, protocol)
    if not exp_lock:
        bad.add(ROSTER_INVALID, "roster has no eligible lock trials")
        return AuditReport(False, bad.list())
    lock = _ingest(lock_predictions, exp_lock, "lock", roster, protocol, bad)
    dev = _ingest(dev_predictions, exp_dev, "dev", roster, protocol, bad)
    _summarise_missing(exp_lock, lock, protocol, roster, bad, "lock")
    _summarise_missing(exp_dev, dev, protocol, roster, bad, "dev")

    # Scores recomputed from logits; polarity and score consistency.
    scores: Dict[Tuple, float] = {}
    for store in (lock, dev):
        for k, r in store.items():
            try:
                s = score_from_logits(r["logit_spoof"], r["logit_genuine"])
            except ValueError:
                bad.add(SCHEMA, "non-finite logit")
                continue
            if r["score"] != s:
                code = WRONG_POLARITY if (s != 0 and r["score"] == -s) else SCORE_MISMATCH
                bad.add(code, f"{r['head_id']}/{r['seed']}: exported score is not logit_genuine - logit_spoof")
            scores[(r["split"],) + k] = s

    # Per head/seed threshold rebuilt from dev genuine scores pooled over the four non-clean conditions.
    thresholds: Dict[Tuple[str, int], float] = {}
    for h in protocol.head_ids:
        for sd in protocol.seeds:
            vals = [scores[("dev",) + k] for k in sorted(dev) if k[0] == h and k[1] == sd and ("dev",) + k in scores]
            n_exp = sum(1 for k in exp_dev if k[0] == h and k[1] == sd)
            if not vals or len(vals) != n_exp:
                bad.add(THRESHOLD_UNVERIFIABLE, f"{h}/{sd}: development scores incomplete, threshold cannot be rebuilt")
                continue
            thresholds[(h, sd)] = calibrate_threshold(vals, protocol.raw["calibration"]["percentile"])
    # Every exported threshold and calibration id must agree with the rebuilt one.
    cal_ids: Dict[Tuple[str, int], set] = defaultdict(set)
    for store in (dev, lock):
        for k, r in store.items():
            hs = (r["head_id"], r["seed"])
            cal_ids[hs].add(r["calibration_id"])
            t = thresholds.get(hs)
            if t is not None and r["threshold"] != t:
                bad.add(THRESHOLD_MISMATCH, f"{hs[0]}/{hs[1]}: exported threshold differs from the rebuilt development threshold")
    for hs, ids in cal_ids.items():
        if len(ids) != 1:
            bad.add(CALIBRATION_INCONSISTENT, f"{hs[0]}/{hs[1]}: multiple calibration ids {sorted(ids)}")

    # Decisions recomputed against the rebuilt threshold.
    outcomes: List[Dict[str, Any]] = []
    for k, r in lock.items():
        t = thresholds.get((k[0], k[1]))
        s = scores.get(("lock",) + k)
        if t is None or s is None:
            continue
        want = decide(s, t)
        if r["decision"] != want:
            bad.add(BAD_TIE if s == t else DECISION_MISMATCH,
                    f"{k[0]}/{k[1]}: exported decision disagrees with score vs threshold")
        outcomes.append({"head_id": k[0], "seed": k[1], "trial_id": k[2], "condition": k[3],
                         "label": r["label"], "attack_id": r["attack_id"], "group_id": r["group_id"],
                         "decision": want})

    # Paired features and model identity.
    fd: Dict[Tuple[str, str], set] = defaultdict(set)
    md: Dict[Tuple[str, int], set] = defaultdict(set)
    for k, r in lock.items():
        fd[(k[2], k[3])].add(r["feature_digest"])
        md[(k[0], k[1])].add(r["model_digest"])
    for tc, digs in fd.items():
        if len(digs) != 1:
            bad.add(FEATURE_MISMATCH, "heads/seeds were scored on different features for the same trial and condition")
    for hs, digs in md.items():
        if len(digs) != 1:
            bad.add(MODEL_DIGEST, f"{hs[0]}/{hs[1]}: several model digests")
    single = {hs: next(iter(d)) for hs, d in md.items() if len(d) == 1}
    by_digest: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for hs, d in single.items():
        by_digest[d].append(hs)
    for d, hss in by_digest.items():
        if len({h for h, _ in hss}) > 1:
            bad.add(MODEL_DIGEST, "two different heads export the same model digest (mislabeled head)")

    # Cell floors from the roster.
    lock_rows = [r for r in roster.records if r["split"] == "lock"]
    cells = eligible_cells(lock_rows, protocol.narrowband, protocol.min_spoof_n, protocol.min_groups)
    for c in protocol.narrowband:
        if not any(v["eligible"] for (cc, _), v in cells.items() if cc == c):
            bad.add(NO_ELIGIBLE_CELL, f"no eligible attack cell for narrowband condition {c}")
    n_clean = sum(1 for r in lock_rows if r["label"] == "bonafide" and r["condition"] == "clean" and r["eligible"])
    if n_clean < protocol.min_clean_bonafide_n:
        bad.add(CLEAN_FLOOR, f"{n_clean} clean genuine trials, floor is {protocol.min_clean_bonafide_n}")

    warnings: List[str] = []
    budgets = protocol.raw["budgets"]
    for h in protocol.head_ids:
        lat = [r["latency_ms"] for r in lock.values() if r["head_id"] == h]
        mem = [r["peak_memory_mb"] for r in lock.values() if r["head_id"] == h]
        if lat and float(np.percentile(lat, 95)) > budgets["latency_ms_p95_per_window_head_only"]:
            warnings.append(f"{h}: p95 latency over the budget")
        if mem and max(mem) > budgets["peak_memory_mb_head_only"]:
            warnings.append(f"{h}: peak memory over the budget")
    if protocol.raw["metrics"]["decision_gate"].get("status") != "locked":
        warnings.append("protocol budgets, floors and decision gate are proposed and unapproved")

    failures = bad.list()
    if failures:
        return AuditReport(False, failures, warnings, thresholds={f"{h}/{s}": t for (h, s), t in thresholds.items()})

    raw_metrics = compute_metrics(outcomes, cells, protocol.narrowband)
    metrics = {f"{h}/{s}": m for (h, s), m in sorted(raw_metrics.items())}
    boot = None
    gate = None
    if baseline in protocol.head_ids and candidate in protocol.head_ids:
        base = [o for o in outcomes if o["head_id"] == baseline]
        cand = [o for o in outcomes if o["head_id"] == candidate]
        if run_bootstrap:
            try:
                boot = paired_group_bootstrap(base, cand, cells, protocol.seeds, protocol.n_resamples,
                                              protocol.bootstrap_seed, protocol.sparse_policy)
            except BootstrapError as e:
                bad.add(NO_ELIGIBLE_CELL, f"bootstrap failed: {e}")
                return AuditReport(False, bad.list(), warnings, thresholds={f"{h}/{s}": t for (h, s), t in thresholds.items()})
        g = protocol.raw["metrics"]["decision_gate"]
        imps, incs, cand_worst = [], [], []
        for s in protocol.seeds:
            mb, mc = raw_metrics[(baseline, s)], raw_metrics[(candidate, s)]
            imps.append(100 * (mb["worst_narrowband"]["rate"] - mc["worst_narrowband"]["rate"]))
            incs.append(100 * (mc["clean_frr"]["rate"] - mb["clean_frr"]["rate"]))
            cand_worst.append(100 * mc["worst_narrowband"]["rate"])
        lb_ok = boot is not None and boot["improvement_pp"]["ci"][0] > 0
        gate = {"status": "locked" if g.get("status") == "locked" else "proposed_unapproved",
                "bootstrap_lower_bound_positive": lb_ok,
                "mean_improvement_pp": float(np.mean(imps)),
                "mean_improvement_ok": float(np.mean(imps)) >= g["mean_paired_worst_narrowband_improvement_pp_min"],
                "clean_frr_increase_pp_per_seed": incs,
                "clean_frr_ok": all(i <= g["max_clean_frr_increase_pp_per_seed"] for i in incs),
                "candidate_worst_pct_per_seed": cand_worst,
                "candidate_worst_ok": all(w < g["max_candidate_worst_narrowband_pct"] for w in cand_worst)}
    return AuditReport(True, [], warnings, metrics, boot, gate,
                       {f"{h}/{s}": t for (h, s), t in thresholds.items()})
