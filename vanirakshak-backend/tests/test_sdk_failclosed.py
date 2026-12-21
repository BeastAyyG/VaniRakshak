"""SDK / policy fail-closed regressions (issue #28, independent-verification findings F2-F4)."""

from __future__ import annotations

import copy
import math

import pytest

from tests.test_verdict_v2_fixtures import load
from vanirakshak import verdict_v2 as v2
from vanirakshak.sdk.client import Verdict, parse_verdict

ENV = load("A10")["steps"][3]["message"]       # live ALLOW envelope, issued 1_000_000, expires 1_003_000
NOW = ENV["freshness"]["issued_at_ms"] + 10


def env(**edits) -> dict:
    e = copy.deepcopy(ENV)
    for path, val in edits.items():
        cur = e
        parts = path.split("__")
        for p in parts[:-1]:
            cur = cur[p]
        if val is _DROP:
            del cur[parts[-1]]
        else:
            cur[parts[-1]] = val
    return e


_DROP = object()


def test_control_valid_live_verdict_authorizes_and_exact_expiry_expires() -> None:
    v = parse_verdict(env())
    assert v.authorized(NOW) is True and v.action == "ALLOW"
    assert v.authorized(ENV["freshness"]["expires_at_ms"]) is False


# F2 -------------------------------------------------------------------------

@pytest.mark.parametrize("edits", [
    {"policy__interlock_active": _DROP}, {"policy__latch": _DROP}, {"policy__latch__active": _DROP},
    {"policy__interlock_active": None}, {"policy__interlock_active": 0}, {"policy__interlock_active": "false"},
    {"policy__latch": None}, {"policy__latch": []}, {"policy__latch": "no"}, {"policy__latch": {}},
    {"policy__latch__active": None}, {"policy__latch__active": 0}, {"policy__latch__active": "false"},
], ids=lambda e: ",".join(f"{k}={'DROP' if v is _DROP else v!r}" for k, v in e.items()))
def test_missing_or_wrong_type_latch_or_interlock_fails_closed(edits) -> None:
    v = parse_verdict(env(**edits))
    assert v is not None and v.parse_error
    assert v.action == "UNASSESSED" and v.authorized(NOW) is False


# F3 -------------------------------------------------------------------------

BAD_EXPIRY = [None, "abc", "", "3000", float("nan"), float("inf"), float("-inf"), True, False, [], {}, [1], {"a": 1},
              object()]


@pytest.mark.parametrize("exp", BAD_EXPIRY, ids=repr)
def test_malformed_expiry_is_expired_never_raises(exp) -> None:
    v = parse_verdict(env(freshness__expires_at_ms=exp))
    assert v.is_expired(NOW) is True
    assert v.authorized(NOW) is False


@pytest.mark.parametrize("now", ["x", float("nan"), float("inf"), True, [], {}, object()], ids=repr)
def test_malformed_now_is_expired_never_raises(now) -> None:
    v = parse_verdict(env())
    assert v.is_expired(now) is True and v.authorized(now) is False


def test_batch_null_expiry_semantics_preserved() -> None:
    batch = env(freshness__mode="batch", freshness__expires_at_ms=None)
    assert parse_verdict(batch).is_expired(NOW) is False
    assert parse_verdict(batch).authorized(NOW) is True
    live_null = env(freshness__expires_at_ms=None)       # null expiry is only valid for batch
    assert parse_verdict(live_null).is_expired(NOW) is True and parse_verdict(live_null).authorized(NOW) is False
    odd = env(freshness__mode="BATCH", freshness__expires_at_ms=None)
    assert parse_verdict(odd).is_expired(NOW) is True


# Defense in depth: authorized() re-checks types on a directly built Verdict ----

def _direct(envelope, **kw) -> Verdict:
    base = dict(risk=0.0, tier="ALLOW", p_spoof=0.0, receipt_hash="", trigger_challenge=False,
                interlock_active=False, metrics={}, schema_version=2, envelope=envelope)
    base.update(kw)
    return Verdict(**base)


@pytest.mark.parametrize("edits", [
    {"policy__latch": _DROP}, {"policy__latch": None}, {"policy__latch": "x"}, {"policy__latch__active": 0},
    {"policy__latch__active": None}, {"policy__latch__active": True},
    {"policy__interlock_active": _DROP}, {"policy__interlock_active": None}, {"policy__interlock_active": 0},
    {"policy__authorizes": 1}, {"policy__authorizes": "true"}, {"policy__action": "allow"},
    {"policy": None}, {"policy": []}, {"acoustic": None}, {"acoustic": []}, {"acoustic__status": "simulated"},
    {"freshness": None}, {"freshness": []}, {"freshness__expires_at_ms": "x"},
    {"freshness__expires_at_ms": float("nan")},
], ids=lambda e: ",".join(f"{k}={'DROP' if v is _DROP else v!r}" for k, v in e.items()))
def test_authorized_rechecks_without_parse_verdict(edits) -> None:
    v = _direct(env(**edits))
    assert v.authorized(NOW) is False       # and never raises


def test_authorized_direct_control_and_other_failures() -> None:
    assert _direct(env()).authorized(NOW) is True
    assert _direct(env(), interlock_active=True).authorized(NOW) is False
    assert _direct(env(), interlock_active=1).authorized(NOW) is False
    assert _direct(env(), schema_version=1).authorized(NOW) is False
    assert _direct(env(), parse_error="x").authorized(NOW) is False
    assert _direct(None).authorized(NOW) is False
    assert _direct("ALLOW").authorized(NOW) is False
    assert _direct(env()).authorized("bad") is False


def test_action_property_never_raises_on_bad_direct_envelope() -> None:
    for e in (None, {}, {"policy": None}, {"policy": []}, {"policy": {"action": ["x"]}},
              {"policy": {"action": "ALLOW", "latch": "x"}}):
        a = _direct(e).action
        assert a in v2.ACTIONS and a != "ALLOW"


# F4 -------------------------------------------------------------------------

def test_legacy_allow_is_not_exposed_as_allow() -> None:
    v = parse_verdict({"tier": "ALLOW", "risk_score": 1.0, "p_spoof": 0.2})
    assert v.action == "UNASSESSED" and v.policy["action"] == "UNASSESSED"
    assert v.tier == "ALLOW" and v.risk == 1.0 and v.p_spoof == 0.2    # legacy fields kept for diagnostics
    assert v.authorized() is False and v.is_blocked is False and v.is_suspicious is False


@pytest.mark.parametrize("tier,action", [("CHALLENGE", "CHALLENGE"), ("BLOCK", "BLOCK"), ("weird", "UNASSESSED"),
                                         ("allow", "UNASSESSED"), (None, "UNASSESSED"), (5, "UNASSESSED"),
                                         (["ALLOW"], "UNASSESSED")])
def test_legacy_non_allow_actions_stay_conservative(tier, action) -> None:
    v = parse_verdict({"tier": tier, "risk_score": 50.0})
    assert v.action == action and v.authorized() is False


def test_legacy_interlock_forces_block() -> None:
    v = parse_verdict({"tier": "ALLOW", "risk_score": 1.0, "interlock_active": True})
    assert v.action == "BLOCK" and v.is_blocked


# build_policy ---------------------------------------------------------------

def _pol(**kw) -> dict:
    base = dict(legacy_tier="ALLOW", risk_score=10.0, override=None, acoustic_status="available", latched=False,
                latch_reason=None, latch_since_seq=None, interlock_active=False, challenge_open=False,
                acoustic_score=0.1, acoustic_challenge_at=None)
    base.update(kw)
    return v2.build_policy(**base)


def test_build_policy_control_allows() -> None:
    p = _pol()
    assert p["action"] == "ALLOW" and p["authorizes"] is True and "invalid_policy_input" not in p["reasons"]


@pytest.mark.parametrize("risk", [math.nan, math.inf, -math.inf, None, "10", True, [], {}], ids=repr)
def test_build_policy_invalid_risk_never_allows(risk) -> None:
    p = _pol(risk_score=risk)
    assert p["action"] == "UNASSESSED" and p["authorizes"] is False and "invalid_policy_input" in p["reasons"]
    assert p["risk_score"] is None
    import json
    json.dumps(p, allow_nan=False)


@pytest.mark.parametrize("tier", [None, "", "allow", "weird", 5, True, ["ALLOW"], {"a": 1}], ids=repr)
def test_build_policy_invalid_tier_never_allows_and_never_raises(tier) -> None:
    p = _pol(legacy_tier=tier)
    assert p["action"] == "UNASSESSED" and p["authorizes"] is False and "invalid_policy_input" in p["reasons"]


def test_build_policy_invalid_numeric_input_keeps_escalations_and_latch() -> None:
    assert _pol(legacy_tier="BLOCK", risk_score=math.nan)["action"] == "BLOCK"
    assert _pol(legacy_tier="CHALLENGE", risk_score=math.inf)["action"] == "CHALLENGE"
    assert _pol(risk_score=math.nan, latched=True, latch_reason="x", latch_since_seq=1,
                interlock_active=True)["action"] == "BLOCK"


# H-F8: contract_revision ---------------------------------------------------

@pytest.mark.parametrize("rev", ["verdict-v9", "verdict-v2.r2", "verdict-v2", "VERDICT-V2.R1", "", " verdict-v2.r1",
                                 _DROP, None, 1, 2.0, True, ["verdict-v2.r1"], {"rev": "verdict-v2.r1"}],
                         ids=lambda r: "DROP" if r is _DROP else repr(r))
def test_wrong_missing_or_mistyped_revision_fails_closed(rev) -> None:
    e = env(contract_revision=rev)
    assert e["policy"]["action"] == "ALLOW" and e["policy"]["authorizes"] is True   # otherwise fully ALLOW-looking
    v = parse_verdict(e)
    assert v is not None and v.parse_error in ("malformed_v2_verdict:ValueError", "malformed_v2_verdict:KeyError")
    assert v.envelope is None and v.action == "UNASSESSED"
    assert v.authorized(NOW) is False and v.authorized() is False


def test_current_revision_control_still_authorizes() -> None:
    assert ENV["contract_revision"] == v2.CONTRACT_REVISION
    assert parse_verdict(env()).authorized(NOW) is True
