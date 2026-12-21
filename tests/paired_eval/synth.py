"""Small synthetic evaluation world. No audio, models or real data."""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, List

import numpy as np

from ml.paired_eval.protocol import Protocol, load_protocol
from ml.paired_eval.scoring import calibrate_threshold, calibration_id, decide, score_from_logits

HEX = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731


def small_protocol() -> Protocol:
    """The real protocol with tiny floors so a handful of synthetic trials is eligible."""
    raw = load_protocol()
    raw = copy.deepcopy(raw)
    raw["roster"]["attack_floor_min_spoof_n"]["value"] = 4
    raw["roster"]["attack_floor_min_groups"]["value"] = 3
    raw["roster"]["clean_bonafide_floor_min_n"]["value"] = 6
    raw["uncertainty"]["sparse_cell_policy"] = "exclude"  # tiny synthetic cells; v1 locks "error"
    return Protocol.from_dict(raw)


def build_roster(p: Protocol, n_lock_b=8, n_lock_s=6, n_dev_b=10, attacks=("A01", "A02")) -> List[Dict[str, Any]]:
    rows = []

    def add(tid, split, label, attack, grp, spk, tgt):
        for c in p.conditions:
            rows.append({
                "trial_id": tid, "group_id": grp, "speaker_group_id": spk, "target_group_id": tgt,
                "label": label, "attack_id": attack, "split": split, "condition": c,
                "window_start": 0, "window_end": 64000, "valid_samples": 64000,
                "input_digest": HEX("in|" + tid), "feature_digest": HEX(f"feat|{tid}|{c}"),
                "eligible": True, "exclusion_reason": None})

    for i in range(n_lock_b):
        add(f"lb{i}", "lock", "bonafide", None, f"g-lb{i}", f"spk-lb{i}", None)
    for a in attacks:
        for i in range(n_lock_s):
            add(f"ls-{a}-{i}", "lock", "spoof", a, f"g-ls-{a}-{i}", f"spk-ls-{a}-{i}", f"tgt-ls-{a}-{i}")
    for i in range(n_dev_b):
        add(f"db{i}", "dev", "bonafide", None, f"g-db{i}", f"spk-db{i}", None)
    return rows


def build_run(p: Protocol, roster: List[Dict[str, Any]], seed: int = 0, miss_prob: Dict[str, float] = None):
    """Correct dev and lock predictions for both heads and all seeds."""
    rng = np.random.default_rng(seed)
    miss_prob = miss_prob or {"aasist_l": 0.3, "mamba2_bidir": 0.1}
    dev, lock = [], []
    for h in p.head_ids:
        for s in p.seeds:
            model_digest = HEX(f"model|{h}|{s}")
            pending = []
            for r in roster:
                if r["split"] == "dev" and (r["label"] != "bonafide" or r["condition"] == "clean"):
                    continue
                if not r["eligible"]:
                    continue
                if r["label"] == "bonafide":
                    margin = rng.normal(3.0, 1.0)
                else:
                    margin = rng.normal(-3.0, 1.0)
                    if r["condition"] in p.narrowband and rng.random() < miss_prob[h]:
                        margin = abs(rng.normal(3.0, 1.0))
                ls = float(np.float32(rng.normal(0, 2)))
                lg = float(np.float32(ls + margin))
                pending.append((r, ls, lg))
            devscores = [score_from_logits(ls, lg) for r, ls, lg in pending if r["split"] == "dev"]
            thr = calibrate_threshold(devscores)
            cid = calibration_id(h, s, p.digest, devscores)
            for r, ls, lg in pending:
                sc = score_from_logits(ls, lg)
                rec = {
                    "trial_id": r["trial_id"], "condition": r["condition"], "split": r["split"],
                    "head_id": h, "seed": s, "label": r["label"], "attack_id": r["attack_id"],
                    "group_id": r["group_id"], "logit_spoof": ls, "logit_genuine": lg, "score": sc,
                    "threshold": thr, "calibration_id": cid, "decision": decide(sc, thr),
                    "feature_digest": r["feature_digest"], "input_digest": r["input_digest"],
                    "model_digest": model_digest, "latency_ms": 5.0, "peak_memory_mb": 100.0}
                (dev if r["split"] == "dev" else lock).append(rec)
    return dev, lock
