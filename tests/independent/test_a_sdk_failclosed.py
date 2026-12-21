"""Independent fail-closed checks for the verdict-v2 SDK parser (agent H, issue #35).

Run against A's tree:  set PYTHONPATH=<tree>/vanirakshak-backend  then
  pytest tests/independent/test_a_sdk_failclosed.py -p no:cacheprovider
Pure in-process; no network, no models.
"""
import copy
import math
import time

import pytest

sdk = pytest.importorskip("vanirakshak.sdk.client")
v2 = pytest.importorskip("vanirakshak.verdict_v2")

NOW = int(time.time() * 1000)


def good():
    return {
        "type": "verdict", "schema_version": 2, "contract_revision": "verdict-v2.r1",
        "session_id": "s", "seq": 1, "epoch": 1,
        "freshness": {"mode": "live", "issued_at_ms": NOW, "expires_at_ms": NOW + 3000},
        "acoustic": {"status": "available", "score": 0.1, "calibrated": False, "label": None},
        "identity": {"status": "matched", "similarity": 0.9},
        "policy": {"action": "ALLOW", "authorizes": True, "interlock_active": False,
                   "latch": {"active": False}},
        "legacy": {"risk_score": 5.0, "p_spoof": 0.1, "tier": "ALLOW", "metrics": {}},
        "receipt_hash": "x",
    }


def auth(d, now=NOW + 1):
    v = sdk.parse_verdict(d)
    return v is not None and v.authorized(now)


def test_control_sanity_good_verdict_authorizes():
    assert auth(good())


def test_expired_does_not_authorize():
    assert not auth(good(), NOW + 3000)
    assert not auth(good(), NOW + 10**9)


@pytest.mark.parametrize("path,value", [
    (("policy", "action"), "UNASSESSED"), (("policy", "action"), "CHALLENGE"), (("policy", "action"), "BLOCK"),
    (("policy", "authorizes"), False), (("policy", "authorizes"), "true"), (("policy", "authorizes"), 1),
    (("policy", "interlock_active"), True), (("policy", "latch"), {"active": True}),
    (("acoustic", "status"), "simulated"), (("acoustic", "status"), "unavailable"),
    (("acoustic", "status"), "AVAILABLE"),
])
def test_single_field_downgrade_never_authorizes(path, value):
    d = good()
    d[path[0]][path[1]] = value
    assert not auth(d)


@pytest.mark.parametrize("drop", [("policy",), ("acoustic",), ("identity",), ("freshness",), ("legacy",),
                                  ("policy", "action"), ("policy", "authorizes"), ("acoustic", "status"),
                                  ("legacy", "tier"), ("legacy", "risk_score"), ("legacy", "p_spoof")])
def test_missing_evidence_never_authorizes(drop):
    d = good()
    tgt = d
    for k in drop[:-1]:
        tgt = tgt[k]
    del tgt[drop[-1]]
    assert not auth(d)


@pytest.mark.parametrize("bad", [None, "ALLOW", [], 7, True])
@pytest.mark.parametrize("sect", ["policy", "acoustic", "identity", "freshness", "legacy"])
def test_wrong_type_section_never_authorizes(sect, bad):
    d = good()
    d[sect] = bad
    assert not auth(d)


@pytest.mark.parametrize("exp", [None, "abc", "", float("nan"), float("inf"), -1, 0, True, [], {}])
def test_bad_expiry_never_authorizes_and_does_not_raise(exp):
    d = good()
    d["freshness"]["expires_at_ms"] = exp
    try:
        ok = auth(d)
    except Exception as e:  # noqa: BLE001 - report as a robustness finding
        pytest.fail("authorized() raised %r for expires_at_ms=%r (not authorizing, but unhandled)" % (e, exp))
    assert not ok


@pytest.mark.parametrize("latch", [None, "yes", 1, [], True])
def test_bad_latch_never_authorizes_and_does_not_raise(latch):
    d = good()
    d["policy"]["latch"] = latch
    try:
        ok = auth(d)
    except Exception as e:  # noqa: BLE001
        pytest.fail("authorized() raised %r for policy.latch=%r" % (e, latch))
    assert not ok


def test_missing_latch_key_does_not_authorize_silently():
    """A v2 ALLOW without any latch block: the contract requires 'no active latch'
    to be affirmatively known. Treating absence as inactive is a fail-open reading."""
    d = good()
    del d["policy"]["latch"]
    assert not auth(d), "ALLOW authorized with policy.latch absent"


def test_missing_interlock_flag_does_not_authorize_silently():
    d = good()
    del d["policy"]["interlock_active"]
    assert not auth(d), "ALLOW authorized with policy.interlock_active absent"


def test_missing_or_nonverdict_messages_are_not_verdicts():
    for m in (None, [], "x", 3, {}, {"type": "session_ack"}, {"type": "error"}, {"type": "verdict"},
              {"type": "verdict", "schema_version": 1}, {"tier": "ALLOW"}, {"risk_score": 1}):
        v = sdk.parse_verdict(m)
        assert v is None or not v.authorized(NOW + 1)


def test_legacy_flat_allow_is_never_authorized():
    v = sdk.parse_verdict({"tier": "ALLOW", "risk_score": 1.0})
    assert v is not None and not v.authorized()


def test_legacy_flat_allow_action_property_is_not_allow():
    """Consumers that read .action instead of authorized() must not see ALLOW for evidence-less legacy data."""
    v = sdk.parse_verdict({"tier": "ALLOW", "risk_score": 1.0})
    assert v.action != "ALLOW", "legacy flat verdict exposes action=ALLOW"


def test_malformed_v2_yields_unassessed_not_allow():
    d = good()
    d["policy"]["action"] = "MAYBE"
    v = sdk.parse_verdict(d)
    assert v is not None and v.action == "UNASSESSED" and not v.authorized(NOW + 1)


def test_interlock_overrides_allow_action():
    d = good()
    d["policy"]["interlock_active"] = True
    v = sdk.parse_verdict(d)
    assert v.action == "BLOCK"


def test_analyze_missing_v2_is_not_authorized():
    for body in ({}, {"tier": "ALLOW"}, {"verdict_v2": None}, {"verdict_v2": "ALLOW"}, {"verdict_v2": {}},
                 {"overall_risk_score": 0, "tier": "ALLOW"}):
        v = sdk.verdict_from_analyze(body)
        assert not v.authorized(), body


def test_batch_verdict_expiry_semantics():
    d = good()
    d["freshness"] = {"mode": "batch", "issued_at_ms": NOW, "expires_at_ms": None}
    v = sdk.parse_verdict(d)
    # batch verdicts never expire by design; they must still need available acoustic evidence
    d["acoustic"]["status"] = "unavailable"
    assert not sdk.parse_verdict(d).authorized()
    assert v is not None


def test_server_side_policy_never_allows_without_available_acoustic():
    for status in ("unavailable", "simulated"):
        pol = v2.build_policy(
            legacy_tier="ALLOW", risk_score=0.0, override=None, acoustic_status=status, latched=False,
            latch_reason=None, latch_since_seq=None, interlock_active=False, challenge_open=False,
            acoustic_score=None, acoustic_challenge_at=None)
        assert pol["action"] != "ALLOW" and not pol["authorizes"], status


def test_server_policy_latch_wins_over_allow():
    pol = v2.build_policy(
        legacy_tier="ALLOW", risk_score=0.0, override=None, acoustic_status="available", latched=True,
        latch_reason="x", latch_since_seq=1, interlock_active=True, challenge_open=False,
        acoustic_score=0.1, acoustic_challenge_at=None)
    assert pol["action"] == "BLOCK" and not pol["authorizes"]


def test_server_idle_policy_is_not_allow():
    pol = v2.idle_policy(latched=False, latch_reason=None, latch_since_seq=None)
    assert pol["action"] == "UNASSESSED" and not pol["authorizes"]
    pol = v2.idle_policy(latched=True, latch_reason="r", latch_since_seq=2)
    assert pol["action"] == "BLOCK"


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_nonfinite_detector_output_is_unavailable(score):
    q = v2.WindowQuality(4.04, -20.0, 1.0, 20.0)
    ac = v2.build_acoustic(score, q, "trained", "X")
    assert ac["status"] != "available" and ac["score"] is None


@pytest.mark.parametrize("quality", [v2.WindowQuality(0.0, None, 0.0, None), v2.WindowQuality(4.04, -120.0, 0.0, None),
                                     v2.WindowQuality(4.04, -20.0, 0.0, 20.0), None])
def test_trained_detector_with_bad_window_is_not_available(quality):
    ac = v2.build_acoustic(0.0, quality, "trained", "X")
    assert ac["status"] != "available", ac


def test_trained_detector_good_window_control_is_available():
    ac = v2.build_acoustic(0.0, v2.WindowQuality(4.04, -20.0, 1.0, 20.0), "trained", "X")
    assert ac["status"] == "available"


@pytest.mark.parametrize("tier", [None, "", "weird", "allow", 5])
def test_server_policy_unknown_legacy_tier_is_not_allow(tier):
    pol = v2.build_policy(
        legacy_tier=tier, risk_score=0.0, override=None, acoustic_status="available", latched=False,
        latch_reason=None, latch_since_seq=None, interlock_active=False, challenge_open=False,
        acoustic_score=0.1, acoustic_challenge_at=None)
    assert pol["action"] != "ALLOW" and not pol["authorizes"]
