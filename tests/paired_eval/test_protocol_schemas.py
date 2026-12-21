import copy
import json

import pytest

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


def test_unpinned_values_are_not_invented_and_lock_is_refused():
    raw = load_protocol()
    assert raw["frontend"]["revision"]["value"] is None
    assert raw["frontend"]["weights_digest_sha256"]["value"] is None
    assert raw["approval"]["status"] == "proposed" and raw["approval"]["owner_signoff"] is None
    bad = unsettled_fields(raw)
    assert "frontend.revision" in bad and "approval" in bad and "uncertainty" in bad
    with pytest.raises(ProtocolError, match="not locked"):
        validate_protocol(raw, require_locked=True)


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
