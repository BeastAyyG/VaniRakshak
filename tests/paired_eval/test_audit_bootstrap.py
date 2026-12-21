import copy
import math

import numpy as np
import pytest

from ml.paired_eval import audit as AU
from ml.paired_eval.bootstrap import BootstrapError, paired_group_bootstrap
from ml.paired_eval.metrics import eligible_cells
from ml.paired_eval.scoring import decide
from tests.paired_eval.synth import HEX, build_roster, build_run, small_protocol

P = small_protocol()
ROSTER = build_roster(P)
DEV, LOCK = build_run(P, ROSTER, seed=7)


def run(roster=None, dev=None, lock=None, bootstrap=False):
    return AU.audit_run(P, copy.deepcopy(ROSTER if roster is None else roster),
                        copy.deepcopy(DEV if dev is None else dev),
                        copy.deepcopy(LOCK if lock is None else lock), run_bootstrap=bootstrap)


def mutated(lock, pred, edit):
    lock = copy.deepcopy(lock)
    for r in lock:
        if pred(r):
            edit(r)
            break
    return lock


def test_clean_run_passes_and_independently_matches_a_direct_count():
    rep = run()
    assert rep.ok, rep.failures
    assert set(rep.metrics) == {f"{h}/{s}" for h in P.head_ids for s in P.seeds}
    # hand count: aasist_l seed 42 clean FRR and worst narrowband miss
    thr = rep.thresholds["aasist_l/42"]
    clean = [r for r in LOCK if (r["head_id"], r["seed"], r["label"], r["condition"]) == ("aasist_l", 42, "bonafide", "clean")]
    frr = sum(decide(r["score"], thr) == "spoof" for r in clean) / len(clean)
    m = rep.metrics["aasist_l/42"]
    assert m["clean_frr"]["rate"] == frr and m["clean_frr"]["n"] == 8
    worst = 0.0
    for cond in P.narrowband:
        for atk in ("A01", "A02"):
            rows = [r for r in LOCK if (r["head_id"], r["seed"], r["condition"], r["attack_id"]) == ("aasist_l", 42, cond, atk)]
            worst = max(worst, sum(decide(r["score"], thr) == "genuine" for r in rows) / len(rows))
    assert m["worst_narrowband"]["rate"] == worst
    assert not any("unapproved" in w for w in rep.warnings)


def test_auditor_does_not_trust_exported_decisions():
    lock = copy.deepcopy(LOCK)
    for r in lock:
        r["decision"] = "genuine"  # an exporter that accepts everything
    rep = run(lock=lock)
    assert not rep.ok and AU.DECISION_MISMATCH in rep.codes() and rep.metrics is None


def test_clean_with_bootstrap_has_gate_and_interval():
    rep = run(bootstrap=True)
    assert rep.ok and rep.bootstrap["n_resamples"] == 10000
    assert rep.gate["status"] == "locked" and "bootstrap_lower_bound_positive" in rep.gate
    lo, hi = rep.bootstrap["improvement_pp"]["ci"]
    assert lo <= hi


def _expect(code, **kw):
    rep = run(**kw)
    assert not rep.ok and rep.metrics is None, "audit must fail closed"
    assert code in rep.codes(), (code, rep.codes())
    return rep


def test_omitted_trial_and_incomplete_cell():
    lock = [r for r in LOCK if not (r["trial_id"] == "ls-A01-0" and r["head_id"] == "mamba2_bidir"
                                    and r["seed"] == 43 and r["condition"] == "g711u")]
    rep = _expect(AU.MISSING, lock=lock)
    assert AU.INCOMPLETE_CELL in rep.codes()


def test_whole_head_seed_condition_attack_missing():
    _expect(AU.MISSING_HEAD, lock=[r for r in LOCK if r["head_id"] != "mamba2_bidir"])
    _expect(AU.MISSING_SEED, lock=[r for r in LOCK if not (r["head_id"] == "aasist_l" and r["seed"] == 44)])
    _expect(AU.MISSING_CONDITION, lock=[r for r in LOCK if r["condition"] != "amrwb_12k65"])
    _expect(AU.MISSING_ATTACK, lock=[r for r in LOCK if r["attack_id"] != "A02"])


def test_duplicates_and_unexpected_records():
    _expect(AU.DUPLICATE, lock=LOCK + [copy.deepcopy(LOCK[0])])
    extra = copy.deepcopy(LOCK[0])
    extra["trial_id"] = "ghost"
    _expect(AU.UNEXPECTED, lock=LOCK + [extra])
    # a prediction for an excluded trial is unexpected, not silently dropped
    ro = copy.deepcopy(ROSTER)
    for r in ro:
        if r["trial_id"] == "lb0":
            r.update(eligible=False, exclusion_reason="silent")
    _expect(AU.UNEXPECTED, roster=ro)


def test_nonfinite_values_rejected():
    for field in ("logit_spoof", "logit_genuine", "score", "threshold"):
        lock = mutated(LOCK, lambda r: True, lambda r, f=field: r.__setitem__(f, float("nan")))
        _expect(AU.SCHEMA, lock=lock)
        _expect(AU.SCHEMA, lock=mutated(LOCK, lambda r: True, lambda r, f=field: r.__setitem__(f, math.inf)))


def test_wrong_polarity_and_score_mismatch():
    lock = copy.deepcopy(LOCK)
    for r in lock:
        r["score"] = -r["score"]
    _expect(AU.WRONG_POLARITY, lock=lock)
    lock = mutated(LOCK, lambda r: True, lambda r: r.__setitem__("score", r["score"] + 1.0))
    _expect(AU.SCORE_MISMATCH, lock=lock)
    # swapped logit order: scores no longer equal genuine - spoof
    lock = copy.deepcopy(LOCK)
    for r in lock:
        r["logit_spoof"], r["logit_genuine"] = r["logit_genuine"], r["logit_spoof"]
    rep = run(lock=lock)
    assert not rep.ok and {AU.WRONG_POLARITY, AU.SCORE_MISMATCH} & set(rep.codes())


def test_threshold_mismatch_and_unverifiable():
    lock = copy.deepcopy(LOCK)
    for r in lock:
        if r["head_id"] == "aasist_l" and r["seed"] == 42:
            r["threshold"] += 1e-9  # not full precision
            r["decision"] = decide(r["score"], r["threshold"])
    _expect(AU.THRESHOLD_MISMATCH, lock=lock)
    _expect(AU.THRESHOLD_UNVERIFIABLE, dev=[r for r in DEV if not (r["head_id"] == "aasist_l" and r["seed"] == 42)])
    # a threshold borrowed from another head/seed
    lock = copy.deepcopy(LOCK)
    other = next(r["threshold"] for r in LOCK if r["head_id"] == "mamba2_bidir" and r["seed"] == 44)
    for r in lock:
        if r["head_id"] == "aasist_l":
            r["threshold"] = other
    _expect(AU.THRESHOLD_MISMATCH, lock=lock)
    # thresholds calibrated on lock data are caught because dev rebuild differs
    lock = copy.deepcopy(LOCK)
    ls = [r["score"] for r in LOCK if r["head_id"] == "aasist_l" and r["seed"] == 42 and r["label"] == "bonafide"]
    for r in lock:
        if r["head_id"] == "aasist_l" and r["seed"] == 42:
            r["threshold"] = float(np.percentile(ls, 5))
    _expect(AU.THRESHOLD_MISMATCH, lock=lock)


def test_bad_tie_is_detected():
    lock = copy.deepcopy(LOCK)
    dev = copy.deepcopy(DEV)
    # force a tie: set a lock genuine score exactly at the rebuilt threshold
    thr = next(r["threshold"] for r in LOCK if r["head_id"] == "aasist_l" and r["seed"] == 42)
    for r in lock:
        if r["head_id"] == "aasist_l" and r["seed"] == 42 and r["label"] == "bonafide" and r["condition"] == "clean":
            r["logit_spoof"] = 0.0
            r["logit_genuine"] = thr
            r["score"] = thr
            r["decision"] = "spoof"  # wrong: ties are genuine
            break
    rep = run(lock=lock, dev=dev)
    assert not rep.ok and AU.BAD_TIE in rep.codes()
    r["decision"] = "genuine"
    assert run(lock=lock, dev=dev).ok


def test_mislabeled_and_metadata_mismatch():
    lock = mutated(LOCK, lambda r: r["label"] == "spoof",
                   lambda r: r.update(label="bonafide", attack_id=None))
    _expect(AU.LABEL_MISMATCH, lock=lock)
    _expect(AU.METADATA_MISMATCH, lock=mutated(LOCK, lambda r: r["label"] == "spoof",
                                               lambda r: r.__setitem__("attack_id", "A99")))
    _expect(AU.METADATA_MISMATCH, lock=mutated(LOCK, lambda r: True, lambda r: r.__setitem__("group_id", "g-other")))


def test_unpaired_features_calibration_and_model_digest():
    _expect(AU.FEATURE_MISMATCH, lock=mutated(LOCK, lambda r: r["head_id"] == "mamba2_bidir",
                                              lambda r: r.__setitem__("feature_digest", HEX("other"))))
    _expect(AU.CALIBRATION_INCONSISTENT, lock=mutated(LOCK, lambda r: r["head_id"] == "aasist_l",
                                                      lambda r: r.__setitem__("calibration_id", "other")))
    _expect(AU.MODEL_DIGEST, lock=mutated(LOCK, lambda r: r["head_id"] == "aasist_l",
                                          lambda r: r.__setitem__("model_digest", HEX("zzz"))))
    lock = copy.deepcopy(LOCK)
    d = next(r["model_digest"] for r in LOCK if r["head_id"] == "aasist_l" and r["seed"] == 42)
    for r in lock:
        if r["head_id"] == "mamba2_bidir" and r["seed"] == 42:
            r["model_digest"] = d
    _expect(AU.MODEL_DIGEST, lock=lock)


def test_roster_problems_fail_closed():
    ro = copy.deepcopy(ROSTER)
    ro.pop(3)
    _expect(AU.ROSTER_INVALID, roster=ro)
    ro = copy.deepcopy(ROSTER)
    for r in ro:
        if r["trial_id"] == "db0":
            r["group_id"] = "g-lb0"
    _expect(AU.ROSTER_INVALID, roster=ro)
    rep = AU.audit_run(P, [], [], [])
    assert not rep.ok


def test_cell_floors_from_roster_not_predictions():
    ro = build_roster(P, n_lock_s=2)  # below floors of 4 spoof / 3 groups
    dev, lock = build_run(P, ro, seed=1)
    rep = AU.audit_run(P, ro, dev, lock, run_bootstrap=False)
    assert not rep.ok and AU.NO_ELIGIBLE_CELL in rep.codes()
    ro = build_roster(P, n_lock_b=3)
    dev, lock = build_run(P, ro, seed=1)
    rep = AU.audit_run(P, ro, dev, lock, run_bootstrap=False)
    assert not rep.ok and AU.CLEAN_FLOOR in rep.codes()


def test_excluded_trials_are_removed_from_the_grid_not_failures():
    ro = copy.deepcopy(ROSTER)
    for r in ro:
        if r["trial_id"] == "lb0":
            r.update(eligible=False, exclusion_reason="unreadable_audio")
    lock = [r for r in LOCK if r["trial_id"] != "lb0"]
    rep = AU.audit_run(P, ro, DEV, lock, run_bootstrap=False)
    assert rep.ok and rep.metrics["aasist_l/42"]["clean_frr"]["n"] == 7


def test_cell_table_reports_ineligible_cells():
    ro = build_roster(P, n_lock_s=6)
    cells = eligible_cells([r for r in ro if r["split"] == "lock"], P.narrowband, 7, 3)
    assert cells and not any(v["eligible"] for v in cells.values())  # 6 trials < floor 7
    cells = eligible_cells([r for r in ro if r["split"] == "lock"], P.narrowband, 6, 3)
    assert all(v["eligible"] for v in cells.values()) and set(c for c, _ in cells) == set(P.narrowband)


# ---- bootstrap ----------------------------------------------------------------

def _boot_inputs(n_groups=60, seed=0, base_miss=0.4, cand_miss=0.1, sparse=False):
    rng = np.random.default_rng(seed)
    base, cand = [], []
    cells = {}
    attacks = ["A01", "A02"]
    for c in P.narrowband:
        for a in attacks:
            cells[(c, a)] = {"n": n_groups, "groups": n_groups, "eligible": True}
    for g in range(n_groups):
        for cond in ["clean"] + list(P.narrowband):
            for s in P.seeds:
                for lab, atk in [("bonafide", None)] + [("spoof", a) for a in attacks]:
                    if lab == "bonafide" and cond != "clean":
                        continue
                    if lab == "spoof" and cond == "clean":
                        continue
                    tid = f"t{g}-{atk}"
                    if lab == "bonafide":
                        eb, ec = rng.random() < 0.05, rng.random() < 0.06
                        db, dc = ("spoof" if eb else "genuine"), ("spoof" if ec else "genuine")
                    else:
                        eb, ec = rng.random() < base_miss, rng.random() < cand_miss
                        db, dc = ("genuine" if eb else "spoof"), ("genuine" if ec else "spoof")
                    if sparse and g < 5 and lab == "spoof" and atk == "A02":
                        continue
                    for lst, d in ((base, db), (cand, dc)):
                        lst.append({"head_id": "x", "seed": s, "trial_id": tid, "condition": cond, "label": lab,
                                    "attack_id": atk, "group_id": f"grp{g}", "decision": d})
    return base, cand, cells


def test_bootstrap_10000_resamples_is_deterministic_and_sane():
    base, cand, cells = _boot_inputs()
    r1 = paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=10000, seed=1)
    r2 = paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=10000, seed=1)
    assert r1 == r2 and r1["n_resamples"] == 10000 and r1["n_valid_resamples"] == 10000
    pt = r1["improvement_pp"]["point"]
    lo, hi = r1["improvement_pp"]["ci"]
    assert lo <= pt <= hi and 15 < pt < 45  # candidate truly better by roughly 30 pp
    assert r1["improvement_pp"]["ci"] != paired_group_bootstrap(base, cand, cells, P.seeds, 2000, seed=2)["improvement_pp"]["ci"]
    assert r1["resampling_unit"] == "group_id" and r1["n_groups"] == 60


def test_bootstrap_null_effect_interval_contains_zero():
    base, cand, cells = _boot_inputs(base_miss=0.3, cand_miss=0.3, seed=5)
    r = paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=10000, seed=3)
    lo, hi = r["improvement_pp"]["ci"]
    assert lo < 0 < hi


def test_bootstrap_sparse_cell_policies():
    base, cand, cells = _boot_inputs(n_groups=8, seed=2, sparse=True)
    ex = paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=1000, seed=1, sparse_policy="exclude")
    sk = paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=1000, seed=1, sparse_policy="skip_resample")
    assert ex["n_valid_resamples"] == 1000
    assert sk["n_valid_resamples"] <= 1000 and ex["n_sparse_cell_draws"] > 0
    with pytest.raises(BootstrapError, match="sparse"):
        paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=1000, seed=1, sparse_policy="error")
    with pytest.raises(BootstrapError):
        paired_group_bootstrap(base, cand, cells, P.seeds, n_resamples=10, sparse_policy="drop")


def test_bootstrap_requires_a_paired_candidate():
    base, cand, cells = _boot_inputs(n_groups=5)
    with pytest.raises(BootstrapError, match="not paired"):
        paired_group_bootstrap(base, cand[:-10], cells, P.seeds, n_resamples=10)
    with pytest.raises(BootstrapError, match="no eligible"):
        paired_group_bootstrap(base, cand, {}, P.seeds, n_resamples=10)
