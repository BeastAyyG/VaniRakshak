import copy
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

from ml.paired_eval.protocol import (Protocol, ProtocolError, load_protocol, loads_strict, protocol_digest,
                                     unsettled_fields, validate_protocol)
from ml.paired_eval.schemas import (SchemaError, dumps_jsonl, read_jsonl, validate_prediction_record,
                                    validate_roster, validate_trial_record)
from tests.paired_eval.synth import build_roster, build_run, small_protocol


def test_protocol_loads_and_pins_required_fields():
    raw = load_protocol()
    p = Protocol.from_dict(raw)
    assert p.hidden_indices == tuple(range(12)) and p.hidden_width == 768
    assert p.window_samples == 64000 and raw["audio"]["sample_rate_hz"] == 16000
    assert p.seeds == (42, 43, 44) and p.head_ids == ("aasist_l", "mamba2_bidir")
    assert p.narrowband == ("g711u", "g711a", "amrnb_12k2")
    assert p.n_resamples == 10000
    assert raw["heads"]["logit_order"] == ["spoof", "genuine"]
    assert raw["conditions"]["codec_before_extraction"] is True
    assert raw["calibration"]["per"] == ["head", "seed"]
    assert len(p.digest) == 64 and p.digest == protocol_digest(load_protocol())


REV = "4c66d4806a428f2e922ccfa1a962776e232d487b"
DIG = "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"


def test_wavlm_pin_is_recorded_with_sources_and_verification_still_required():
    fe = load_protocol()["frontend"]
    assert fe["repo"] == "microsoft/wavlm-base-plus"
    assert fe["revision"]["value"] == REV and fe["revision"]["status"] == "pinned"
    assert fe["weights_digest_sha256"]["value"] == DIG and fe["weights_digest_sha256"]["file"] == "pytorch_model.bin"
    assert fe["revision"]["retrieved"] == "2026-12-21"
    assert "https://huggingface.co/api/models/microsoft/wavlm-base-plus" in fe["revision"]["source_urls"]
    assert any(u.endswith("/tree/main") for u in fe["weights_digest_sha256"]["source_urls"])
    assert fe["verification_before_use"]["required"] is True
    md = (REPO / "docs" / "evaluation" / "paired-protocol-v1.md").read_text(encoding="utf-8")
    assert REV in md and DIG in md and "/tree/main" in md


@pytest.mark.parametrize("path,value", [("revision", "main"), ("revision", REV[:-1]), ("revision", REV.upper()),
                                        ("weights_digest_sha256", "abc"), ("weights_digest_sha256", DIG + "0")])
def test_malformed_pin_rejected(path, value):
    raw = copy.deepcopy(load_protocol())
    raw["frontend"][path]["value"] = value
    with pytest.raises(ProtocolError):
        validate_protocol(raw)


def test_pin_verification_flag_cannot_be_dropped():
    raw = copy.deepcopy(load_protocol())
    raw["frontend"]["verification_before_use"]["required"] = False
    with pytest.raises(ProtocolError, match="verification_before_use"):
        validate_protocol(raw)


def test_layer_merge_decision_is_pinned_serialised_and_not_an_approval():
    raw = load_protocol()
    lm = raw["frontend"]["layer_merge"]
    assert lm["kind"] == "softmax_over_hidden_states" and lm["init"] == "zeros"
    assert lm["hidden_state_indices"] == list(range(12)) and lm["applies_to"] == ["aasist_l", "mamba2_bidir"]
    assert lm["status"] == "technical_choice" and "not owner approval" in lm["approval"]
    assert Protocol.from_dict(raw).layer_merge == lm
    # round trips through canonical JSON unchanged, and a change alters the protocol digest
    assert loads_strict(json.dumps(lm)) == lm
    other = copy.deepcopy(raw)
    other["frontend"]["layer_merge"]["note"] = "x"
    assert protocol_digest(other) != protocol_digest(raw)
    for edit in (lambda m: m.__setitem__("init", "random"), lambda m: m.__setitem__("kind", "mean"),
                 lambda m: m.__setitem__("hidden_state_indices", [5]),
                 lambda m: m.__setitem__("applies_to", ["aasist_l"])):
        bad = copy.deepcopy(raw)
        edit(bad["frontend"]["layer_merge"])
        with pytest.raises(ProtocolError, match="layer_merge"):
            validate_protocol(bad)


def test_v1_is_locked_and_loads_with_require_locked():
    raw = load_protocol()
    assert unsettled_fields(raw) == []
    assert raw["approval"]["owner_signoff"] == {"by": "coordinator under owner delegation",
                                                "date": "2026-12-21", "owner_review": "pending"}
    assert Protocol.load(require_locked=True).digest == protocol_digest(raw)
    g = raw["metrics"]["decision_gate"]
    assert (g["mean_paired_worst_narrowband_improvement_pp_min"], g["max_clean_frr_increase_pp_per_seed"],
            g["max_candidate_worst_narrowband_pct"], g["bootstrap_lower_bound_must_be_positive"]) == (5.0, 2.0, 50.0, True)
    r = raw["roster"]
    assert (r["attack_floor_min_spoof_n"]["value"], r["attack_floor_min_groups"]["value"],
            r["clean_bonafide_floor_min_n"]["value"]) == (50, 20, 500)
    assert raw["uncertainty"]["sparse_cell_policy"] == "error" and raw["uncertainty"]["n_resamples"] == 10000
    assert raw["acoustic_calibration"]["deployed_boundary"] is None


@pytest.mark.parametrize("path", [
    ("approval",), ("roster",), ("roster", "attack_floor_min_spoof_n"), ("roster", "attack_floor_min_groups"),
    ("roster", "clean_bonafide_floor_min_n"), ("metrics", "decision_gate"), ("uncertainty",), ("budgets",),
    ("acoustic_calibration",),
])
def test_any_field_reverted_to_proposed_is_refused(path):
    bad = copy.deepcopy(load_protocol())
    n = bad
    for k in path:
        n = n[k]
    n["status"] = "proposed"
    with pytest.raises(ProtocolError, match="not locked"):
        validate_protocol(bad, require_locked=True)


@pytest.mark.parametrize("signoff", [None, {}, {"by": "", "date": "2026-12-21"}, {"by": "x"}])
def test_missing_signoff_is_refused(signoff):
    bad = copy.deepcopy(load_protocol())
    bad["approval"]["owner_signoff"] = signoff
    with pytest.raises(ProtocolError, match="owner_signoff"):
        validate_protocol(bad, require_locked=True)


def test_acoustic_boundary_rule_is_required_for_lock():
    bad = copy.deepcopy(load_protocol())
    del bad["acoustic_calibration"]
    with pytest.raises(ProtocolError, match="acoustic_calibration"):
        validate_protocol(bad, require_locked=True)


@pytest.mark.parametrize("edit", [
    lambda r: r["heads"].__setitem__("seeds", [42, 43]),
    lambda r: r["frontend"].__setitem__("hidden_state_indices", [5]),
    lambda r: r["frontend"].__setitem__("hidden_width", 1024),
    lambda r: r["heads"].__setitem__("logit_order", ["genuine", "spoof"]),
    lambda r: r["conditions"].__setitem__("narrowband", ["g711u"]),
    lambda r: r["conditions"].__setitem__("codec_before_extraction", False),
    lambda r: r["uncertainty"].__setitem__("n_resamples", 100),
    lambda r: r["calibration"].__setitem__("percentile", 50.0),
    lambda r: r["audio"].__setitem__("window_samples", 32000),
])
def test_tampered_protocol_rejected(edit):
    raw = copy.deepcopy(load_protocol())
    edit(raw)
    with pytest.raises(ProtocolError):
        validate_protocol(raw)


def test_strict_json_rejects_nan_and_duplicate_keys():
    with pytest.raises(ProtocolError):
        loads_strict('{"a": NaN}')
    with pytest.raises(ProtocolError):
        loads_strict('{"a": 1, "a": 2}')


# ---- roster -----------------------------------------------------------------

P = small_protocol()


def roster():
    return build_roster(P)


def test_valid_roster_passes():
    r = validate_roster(roster(), P)
    assert len(r.trial_ids("lock")) == 8 + 12 and len(r.eligible_keys("lock")) == 20 * 5


@pytest.mark.parametrize("name,edit,msg", [
    ("duplicate", lambda rows: rows.append(dict(rows[0])), "duplicate roster row"),
    ("missing condition", lambda rows: rows.pop(1), "incomplete condition grid"),
    ("unknown field", lambda rows: rows[0].__setitem__("extra", 1), "unknown fields"),
    ("missing field", lambda rows: rows[0].pop("group_id"), "missing fields"),
    ("bonafide with attack", lambda rows: rows[0].__setitem__("attack_id", "A01"), "bonafide"),
    ("spoof without attack", lambda rows: [r.__setitem__("attack_id", None) for r in rows if r["trial_id"] == "ls-A01-0"], "attack_id"),
    ("bad window", lambda rows: rows[0].__setitem__("window_end", 70000), "window"),
    ("window arithmetic", lambda rows: rows[0].__setitem__("valid_samples", 100), "window"),
    ("bad digest", lambda rows: rows[0].__setitem__("input_digest", "xyz"), "digest"),
    ("bad split", lambda rows: rows[0].__setitem__("split", "test"), "split"),
    ("unknown condition", lambda rows: rows[0].__setitem__("condition", "opus"), "condition"),
    ("bad exclusion", lambda rows: [r.update(eligible=False, exclusion_reason="because") for r in rows if r["trial_id"] == "lb0"], "exclusion_reason"),
    ("reason when eligible", lambda rows: rows[0].__setitem__("exclusion_reason", "silent"), "must not carry"),
    ("label changes across conditions", lambda rows: rows[1].__setitem__("group_id", "other"), "changes across"),
])
def test_roster_rejections(name, edit, msg):
    rows = roster()
    edit(rows)
    with pytest.raises(SchemaError, match=msg):
        validate_roster(rows, P)


def test_split_leakage_rejected():
    rows = roster()
    for r in rows:
        if r["trial_id"] == "db0":
            r["group_id"] = "g-lb0"  # same group as a lock trial
    with pytest.raises(SchemaError, match="leakage"):
        validate_roster(rows, P)
    rows = roster()
    for r in rows:
        if r["trial_id"] == "db0":
            r["speaker_group_id"] = "spk-lb0"
    with pytest.raises(SchemaError, match="leakage"):
        validate_roster(rows, P)


def test_group_with_both_labels_rejected():
    rows = roster()
    for r in rows:
        if r["trial_id"] == "lb1":
            r["group_id"] = "g-lb0"
    # lb1 is bonafide too; flip label of lb0 and lb1 consistently except one
    for r in rows:
        if r["trial_id"] == "lb1":
            r.update(label="spoof", attack_id="A01", target_group_id="t")
    with pytest.raises(SchemaError, match="mislabeled"):
        validate_roster(rows, P)


def test_exclusions_are_declared_not_inferred():
    rows = roster()
    for r in rows:
        if r["trial_id"] == "lb0":
            r.update(eligible=False, exclusion_reason="silent")
    ro = validate_roster(rows, P)
    assert "lb0" not in ro.trial_ids("lock")


# ---- predictions -------------------------------------------------------------

def _pred():
    ro = roster()
    dev, lock = build_run(P, ro)
    return dict(lock[0])


def test_prediction_record_accepts_valid_and_rejects_bad():
    validate_prediction_record(_pred(), P)
    for field, value in [("logit_spoof", float("nan")), ("score", float("inf")), ("threshold", None),
                         ("decision", "maybe"), ("head_id", "gru"), ("seed", 7), ("seed", True),
                         ("latency_ms", -1.0), ("model_digest", "abc"), ("label", "fake"),
                         ("calibration_id", ""), ("condition", "opus"), ("split", "train")]:
        rec = _pred()
        rec[field] = value
        with pytest.raises(SchemaError):
            validate_prediction_record(rec, P)
    rec = _pred()
    rec.pop("threshold")
    with pytest.raises(SchemaError, match="missing"):
        validate_prediction_record(rec, P)
    rec = _pred()
    rec["extra"] = 1
    with pytest.raises(SchemaError, match="unknown"):
        validate_prediction_record(rec, P)


def test_jsonl_roundtrip_and_nonfinite_rejected():
    rec = _pred()
    assert read_jsonl(dumps_jsonl([rec]))[0] == rec
    with pytest.raises(SchemaError):
        read_jsonl('{"score": NaN}\n')
    with pytest.raises(SchemaError):
        read_jsonl("[1,2]\n")
    with pytest.raises(ValueError):
        dumps_jsonl([{"x": float("nan")}])


# ---- too_short_for_head (F: AASIST-L needs >= 4 frames = 1,360 samples) -------------------

def _set_valid(rows, tid, n, **kw):
    for r in rows:
        if r["trial_id"] == tid:
            r.update(window_end=n, valid_samples=n, **kw)


def test_short_clip_threshold_matches_the_frame_formula():
    from ml.paired_eval.audio_guard import MIN_FRAMES_FOR_HEAD, MIN_VALID_SAMPLES_FOR_HEAD, head_eligible
    assert MIN_FRAMES_FOR_HEAD == 4 and MIN_VALID_SAMPLES_FOR_HEAD == 1360 == P.min_valid_samples_for_head
    assert (1360 - 400) // 320 + 1 == 4 and (1359 - 400) // 320 + 1 == 3
    assert head_eligible(1360) and not head_eligible(1359)


def test_too_short_for_head_is_a_declared_exclusion():
    assert "too_short_for_head" in P.exclusion_reasons
    rows = roster()
    _set_valid(rows, "lb0", 1359, eligible=False, exclusion_reason="too_short_for_head")
    ro = validate_roster(rows, P)
    assert "lb0" not in ro.trial_ids("lock") and "lb0" in ro.trial_ids("lock", eligible_only=False)


def test_exactly_1360_samples_is_eligible():
    rows = roster()
    _set_valid(rows, "lb0", 1360)
    assert "lb0" in validate_roster(rows, P).trial_ids("lock")


def test_short_eligible_trial_rejected():
    rows = roster()
    _set_valid(rows, "lb0", 1359)
    with pytest.raises(SchemaError, match="too_short_for_head"):
        validate_roster(rows, P)


def test_too_short_reason_on_a_long_enough_trial_rejected():
    rows = roster()
    _set_valid(rows, "lb0", 1360, eligible=False, exclusion_reason="too_short_for_head")
    with pytest.raises(SchemaError, match="not allowed"):
        validate_roster(rows, P)
    rows = roster()
    for r in rows:
        if r["trial_id"] == "lb0":
            r.update(eligible=False, exclusion_reason="too_short_for_head")  # still 64,000 samples
    with pytest.raises(SchemaError, match="not allowed"):
        validate_roster(rows, P)


def test_protocol_without_the_reason_or_wrong_floor_is_invalid():
    raw = copy.deepcopy(load_protocol())
    raw["roster"]["exclusion_reasons"].remove("too_short_for_head")
    with pytest.raises(ProtocolError, match="too_short_for_head"):
        validate_protocol(raw)
    raw = copy.deepcopy(load_protocol())
    raw["audio"]["min_valid_samples_for_head"] = 400
    with pytest.raises(ProtocolError, match="1360|320"):
        validate_protocol(raw)


def test_frame_mask_stays_explicit_and_never_makes_a_short_clip_eligible():
    from ml.paired_eval.audio_guard import frame_mask, head_eligible
    m = frame_mask(500)
    assert m.sum() == 1 and not head_eligible(500)  # never empty, still not scorable
    assert frame_mask(1360).sum() == 4 and frame_mask(1359).sum() == 3
    assert load_protocol()["audio"]["mask_policy"].startswith("frame_mask() always keeps at least one frame")
