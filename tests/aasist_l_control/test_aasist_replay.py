"""Replay/control adapter on E's interfaces, plus preprocessing and parity semantics.
SYNTHETIC only: random features, tiny random heads, no checkpoint, audio or WavLM."""

import copy

import numpy as np
import pytest
import torch

from ml.aasist_l_control import adapter, parity, replay
from ml.paired_eval import audio_guard, scoring
from ml.paired_eval.schemas import SchemaError

from .synth import build_roster, provider, small_protocol, tiny_head

P = small_protocol()


@pytest.fixture(scope="module")
def world():
    adapter.register()
    roster = build_roster(P)
    payloads = {s: adapter.export(tiny_head(s), s, P) for s in P.seeds}
    run = replay.run_control(payloads, roster, provider, P)
    return roster, payloads, run


def test_grid_shapes_and_metadata(world):
    roster, _, run = world
    n_dev = 5 * len(P.dev_calibration)
    n_lock = (3 + 2 * 3) * len(P.conditions)
    assert len(run.dev_predictions) == n_dev * 3 and len(run.lock_predictions) == n_lock * 3
    assert {r["head_id"] for r in run.dev_predictions + run.lock_predictions} == {"aasist_l"}
    assert all(r["label"] == "bonafide" and r["condition"] != "clean" for r in run.dev_predictions)
    assert set(run.calibrations) == set(P.seeds)


def test_calibration_uses_only_dev_genuine_non_clean_rows(world):
    _, _, run = world
    for s in P.seeds:
        dev = [r["score"] for r in run.dev_predictions if r["seed"] == s]
        assert run.calibrations[s]["threshold"] == scoring.calibrate_threshold(dev)
        assert run.calibrations[s]["n_dev"] == len(dev)
        assert run.calibrations[s]["calibration_id"] == scoring.calibration_id("aasist_l", s, P.digest, dev)
    assert len({run.calibrations[s]["threshold"] for s in P.seeds}) == 3  # per seed, not shared


def test_lock_rows_cannot_change_the_threshold(world):
    roster, payloads, run = world
    flipped = {k: v for k, v in payloads.items()}

    def tampered(row):
        t = provider(row)
        return (t * np.float16(2)) if row["split"] == "lock" else t

    roster2 = copy.deepcopy(roster)
    from ml.paired_eval.features import feature_digest
    for r in roster2:
        if r["split"] == "lock":
            r["feature_digest"] = feature_digest(tampered(r))
    run2 = replay.run_control(flipped, roster2, tampered, P)
    for s in P.seeds:
        assert run2.calibrations[s] == run.calibrations[s]
    assert [r["logit_genuine"] for r in run2.lock_predictions] != [r["logit_genuine"] for r in run.lock_predictions]


def test_full_precision_threshold_and_decisions_recomputed(world):
    _, _, run = world
    rows = run.dev_predictions + run.lock_predictions
    assert replay.recompute_decisions(rows) == []
    for r in rows:
        assert r["score"] == scoring.score_from_logits(r["logit_spoof"], r["logit_genuine"])
        assert (r["decision"] == "genuine") == (np.float64(r["score"]) >= np.float64(r["threshold"]))
    # A stored decision that disagrees is found.
    bad = dict(rows[0], decision="spoof" if rows[0]["decision"] == "genuine" else "genuine")
    assert len(replay.recompute_decisions([bad])) == 1
    assert len(replay.recompute_decisions([dict(rows[0], score=rows[0]["score"] + 1e-9)])) == 1


def test_rounded_threshold_flips_decisions_but_full_precision_does_not(world):
    _, _, run = world
    rows = []
    for r in run.lock_predictions[:1]:
        thr = r["threshold"]
        # Place a score strictly between the full-precision threshold and its 2-decimal rounding.
        rounded = round(thr, 2)
        if rounded == thr:
            rounded = thr + 0.004
        mid = (thr + rounded) / 2.0
        row = dict(r, logit_spoof=0.0, logit_genuine=mid, score=mid,
                   decision=scoring.decide(mid, thr))
        rows.append(row)
    assert replay.recompute_decisions(rows) == []
    flips = replay.recompute_decisions(rows, threshold_decimals=2)
    assert len(flips) == 1  # a 2-decimal published threshold changes the decision


def test_ties_are_genuine():
    assert scoring.decide(1.5, 1.5) == "genuine"
    assert scoring.decide(np.nextafter(1.5, 0), 1.5) == "spoof"


def test_E_audit_accepts_control_rows_with_a_stand_in_candidate_and_flags_their_absence(world):
    roster, _, run = world
    alone = replay.audit_control(P, roster, run)
    assert not alone.ok and "missing_head" in alone.codes()
    assert all("mamba2_bidir" in f.detail or f.code in {"missing_head", "missing_prediction"}
               for f in alone.failures)
    # Stand-in candidate: same rows relabelled. Only proves the plumbing, never a head comparison.
    cd = [dict(r, head_id="mamba2_bidir", model_digest="a" * 64) for r in run.dev_predictions]
    cl = [dict(r, head_id="mamba2_bidir", model_digest="a" * 64) for r in run.lock_predictions]
    both = replay.audit_control(P, roster, run, cd, cl)
    assert both.ok, [(f.code, f.detail) for f in both.failures]


def test_E_audit_detects_tampering_of_control_rows(world):
    roster, _, run = world
    cd = [dict(r, head_id="mamba2_bidir", model_digest="a" * 64) for r in run.dev_predictions]
    cl = [dict(r, head_id="mamba2_bidir", model_digest="a" * 64) for r in run.lock_predictions]
    lock = copy.deepcopy(run.lock_predictions)
    lock[0]["decision"] = "spoof" if lock[0]["decision"] == "genuine" else "genuine"
    r = replay.audit_control(P, roster, replay.ControlRun(run.dev_predictions, lock, run.calibrations,
                                                         run.model_digests), cd, cl)
    assert not r.ok and "decision_mismatch" in r.codes()
    lock = copy.deepcopy(run.lock_predictions)
    lock[0]["threshold"] += 1e-6
    r = replay.audit_control(P, roster, replay.ControlRun(run.dev_predictions, lock, run.calibrations,
                                                         run.model_digests), cd, cl)
    assert not r.ok


def test_replay_is_deterministic(world):
    roster, payloads, run = world
    run2 = replay.run_control(payloads, roster, provider, P)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "latency_ms"} for r in rows]  # noqa: E731
    assert strip(run.lock_predictions) == strip(run2.lock_predictions)
    assert strip(run.dev_predictions) == strip(run2.dev_predictions)


def test_precalibrated_payload_must_match_dev_rows(world):
    roster, payloads, run = world
    c = run.calibrations[42]
    good = adapter.export(tiny_head(42), 42, P, {"threshold": c["threshold"], "calibration_id": c["calibration_id"]})
    replay.run_control({**payloads, 42: good}, roster, provider, P)
    borrowed = adapter.export(tiny_head(42), 42, P, {"threshold": 21.9308, "calibration_id": "docs17-T_mc3"})
    with pytest.raises(replay.ReplayError, match="not borrowed"):
        replay.run_control({**payloads, 42: borrowed}, roster, provider, P)


def test_replay_fails_closed(world):
    roster, payloads, _ = world
    with pytest.raises(replay.ReplayError, match="seeds"):
        replay.run_control({42: payloads[42]}, roster, provider, P)
    with pytest.raises(replay.ReplayError, match="exported for seed"):
        replay.run_control({42: payloads[43], 43: payloads[43], 44: payloads[44]}, roster, provider, P)
    with pytest.raises(replay.ReplayError, match="digest mismatch"):
        replay.run_control(payloads, roster, lambda r: provider(r) + np.float16(1), P)
    with pytest.raises(replay.ReplayError, match="expected float16"):
        replay.run_control(payloads, roster, lambda r: provider(r)[:, :100], P)
    with pytest.raises(replay.ReplayError, match="expected float16"):
        replay.run_control(payloads, roster, lambda r: provider(r).astype(np.float32), P)
    nan_roster = copy.deepcopy(roster)
    for r in nan_roster:
        r["feature_digest"] = None
    with pytest.raises(replay.ReplayError, match="non-finite"):
        replay.run_control(payloads, nan_roster, lambda r: np.full((12, 199, 768), np.nan, np.float16), P)
    with pytest.raises(SchemaError):
        replay.run_control(payloads, roster[:-1], provider, P)  # incomplete condition grid
    no_dev = [r for r in roster if r["split"] != "dev"]
    with pytest.raises(replay.ReplayError, match="development"):
        replay.run_control(payloads, no_dev, provider, P)


def test_ineligible_rows_are_not_scored():
    roster = build_roster(P)
    reason = P.exclusion_reasons[0]
    for r in roster:
        if r["trial_id"] == "lb0":
            r["eligible"], r["exclusion_reason"] = False, reason
    payloads = {s: adapter.export(tiny_head(s), s, P) for s in P.seeds}
    run = replay.run_control(payloads, roster, provider, P)
    assert not any(r["trial_id"] == "lb0" for r in run.lock_predictions)


def test_short_valid_length_rows_use_the_trimmed_frames_and_tiny_ones_fail_closed():
    roster = build_roster(P, valid_samples=32000)
    payloads = {s: adapter.export(tiny_head(s), s, P) for s in P.seeds}
    run = replay.run_control(payloads, roster, provider, P)
    assert len(run.lock_predictions) > 0
    # E (400ffb7) rejects an eligible 400-sample trial at the roster: it must be too_short_for_head.
    roster_tiny = build_roster(P, valid_samples=400)
    with pytest.raises(SchemaError, match="too_short_for_head"):
        replay.run_control(payloads, roster_tiny, provider, P)
    # Declared correctly, the rows are excluded and never scored (here that leaves nothing to calibrate on).
    for r in roster_tiny:
        r["eligible"], r["exclusion_reason"] = False, "too_short_for_head"
    with pytest.raises(replay.ReplayError, match="development"):
        replay.run_control(payloads, roster_tiny, provider, P)
    # Defence in depth: the scorer itself refuses a short row that bypassed the roster check.
    with pytest.raises(adapter.AasistLAdapterError, match="too_short_for_head"):
        adapter.require_head_minimum(400)
    adapter.require_head_minimum(1360)
    runner = adapter.AasistLRunner(adapter.load(payloads[42], P))
    with pytest.raises(adapter.AasistLAdapterError, match="valid frames"):  # runner keeps its own frame message
        runner.logits([torch.zeros(1, 30, 768) for _ in range(12)], [3])


# ---- normalisation / crop semantics per E's protocol; runtime difference documented ----------------

def test_protocol_normalises_before_padding_and_crops_centre():
    rng = np.random.default_rng(0)
    long = rng.normal(0.3, 2.0, 100000).astype(np.float32)
    w = audio_guard.prepare_window(long, mode="eval")
    assert w.start == (100000 - 64000) // 2 and w.valid_samples == 64000
    assert abs(float(w.samples.mean())) < 1e-4 and abs(float(w.samples.std()) - 1.0) < 1e-3
    short = rng.normal(0.3, 2.0, 24000).astype(np.float32)
    w = audio_guard.prepare_window(short)
    assert w.valid_samples == 24000 and not np.any(w.samples[24000:])
    assert abs(float(w.samples[:24000].mean())) < 1e-4 and abs(float(w.samples[:24000].std()) - 1.0) < 1e-3
    with pytest.raises(audio_guard.AudioLoadError):
        audio_guard.prepare_window(short, sample_rate=8000)


def test_runtime_preprocessing_matches_protocol_for_long_audio_but_not_short():
    rng = np.random.default_rng(1)
    long = rng.normal(0.3, 2.0, 90000).astype(np.float32)
    np.testing.assert_allclose(parity.runtime_style_window(long),
                               audio_guard.prepare_window(long).samples, atol=1e-5)
    short = rng.normal(0.3, 2.0, 24000).astype(np.float32)
    a, b = parity.runtime_style_window(short), audio_guard.prepare_window(short).samples
    assert not np.allclose(a, b, atol=1e-3)  # deployed scorer normalises over the padded window
    assert abs(float(a.std()) - 1.0) < 1e-3  # ... so the valid part is not unit variance
    assert abs(float(a[:24000].std()) - 1.0) > 0.1
    assert audio_guard.frame_mask(24000).sum() < 199  # protocol masks; deployed scorer scores all 199 frames


def test_stage_parity_reports_every_stage_and_first_divergence():
    base = {"input_digest": "a" * 64, "features": np.ones((2, 3)), "logits": np.array([0.1, 0.9]),
            "threshold": 21.9308, "offset": 0.0, "decision": "genuine"}
    ok = parity.compare_stages(base, copy.deepcopy(base))
    assert ok["parity"] and ok["first_divergence"] is None
    other = copy.deepcopy(base)
    other["logits"] = np.array([0.1, 0.9 + 1e-2])
    other["threshold"] = 21.93
    r = parity.compare_stages(base, other)
    assert not r["parity"] and r["first_divergence"] == "logits"
    assert [s for s, v in r["stages"].items() if not v["ok"]] == ["logits", "thresholds"]  # both reported
    other = copy.deepcopy(base)
    del other["offset"]
    assert parity.compare_stages(base, other)["stages"]["offsets"]["ok"] is False  # absent is never equal
    assert parity.compare_stages({}, {})["parity"] is False


def test_runtime_llr_formula():
    assert parity.runtime_llr(25.0, 21.9308, 0.5) == pytest.approx(3.5692)
    # Same decision rule only when natural_offset == 0 and the threshold is the full-precision one.
    assert (parity.runtime_llr(21.9308, 21.9308) >= 0) == (scoring.decide(21.9308, 21.9308) == "genuine")
