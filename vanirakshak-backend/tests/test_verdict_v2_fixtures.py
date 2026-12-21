"""Canonical A01-A10 verdict-v2 fixtures (docs/contracts/verdict-v2/fixtures).

The fixtures are an independent, hand-written statement of the contract. This
module is the reference runner: B, D and H should consume the same JSON files
from their own clients.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from vanirakshak import verdict_v2 as v2
from vanirakshak.config import RiskConfig
from vanirakshak.detectors.pipeline import WindowResult
from vanirakshak.risk.fusion import to_tier
from vanirakshak.sdk.client import parse_verdict
from vanirakshak.session import CallSession, SessionContext

CONTRACT_DIR = Path(__file__).resolve().parents[2] / "docs" / "contracts" / "verdict-v2"
FIXTURE_DIR = CONTRACT_DIR / "fixtures"
IDS = [f"A{i:02d}" for i in range(1, 11)]


def load(fid: str) -> dict:
    return json.loads((FIXTURE_DIR / f"{fid}.json").read_text(encoding="utf-8"))


def get_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        cur = cur[part]
    return cur


def subset(actual: Any, expected: Any, where: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected object, got {actual!r}"
        for k, v in expected.items():
            assert k in actual, f"{where}.{k} missing"
            subset(actual[k], v, f"{where}.{k}")
    else:
        assert actual == expected, f"{where}: expected {expected!r}, got {actual!r}"


def build_evidence(inp: dict) -> dict:
    q = inp["quality"]
    quality = v2.WindowQuality(**q) if q is not None else None
    cm_llr = float("nan") if inp["cm_llr"] is None else inp["cm_llr"]
    acoustic = v2.build_acoustic(cm_llr, quality, inp["detector_kind"], inp["detector_name"])
    identity = v2.build_identity(v2.TargetSelection(**inp["target"]), inp["similarity"], inp["enrolled"],
                                 inp["synthetic_backend"])
    policy = v2.build_policy(
        legacy_tier=inp["legacy_tier"], risk_score=inp["risk_score"], override=inp["override"],
        acoustic_status=acoustic["status"], latched=inp["latched"], latch_reason=inp["latch_reason"],
        latch_since_seq=inp["latch_since_seq"], interlock_active=inp["latched"], challenge_open=False,
        acoustic_score=acoustic["score"], acoustic_challenge_at=inp["acoustic_challenge_at"],
    )
    return {"acoustic": acoustic, "identity": identity, "policy": policy}


# --------------------------------------------------------------------------
# fake pipeline for session-level steps
# --------------------------------------------------------------------------

class _TrainedCM:  # name does not matter; not the stub CMModel
    pass


class _FakeASV:
    impostor_threshold = None


class FakePipeline:
    asv_is_synthetic = False

    def __init__(self) -> None:
        self.cm = _TrainedCM()
        self.asv = _FakeASV()
        self.cm_llr = 0.0
        self.asv_score = 0.5
        self.enrolled = False

    def analyse(self, x, sr, claimed_user=None) -> WindowResult:
        genuine = 1.0 / (1.0 + math.exp(-self.cm_llr))
        return WindowResult(
            cm_score=self.cm_llr, asv_score=self.asv_score, asv_enrolled=self.enrolled, channel_anomaly=0.1,
            prosody_unnatural=0.1, codec_guess="wideband", snr_db=20.0,
            features={"cm_genuine_prob": genuine, "asv_consistency": self.asv_score},
        )

    def enrol(self, *a, **k): return None
    def is_enrolled(self, u): return self.enrolled
    def unenroll(self, u): return True


def speech_pcm(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) * 3000).astype(np.int16)


def make_session(target=None, **ctx) -> tuple[CallSession, FakePipeline]:
    pipe = FakePipeline()
    sel = target or v2.TargetSelection("explicit", "target-a")
    sess = CallSession("fx-session", SessionContext(claimed_identity=sel.claimed_identity, target=sel,
                                                    schema_version=2, **ctx), pipeline=pipe)
    return sess, pipe


def window_samples(sess: CallSession) -> int:
    return sess.buffer.window_samples


# --------------------------------------------------------------------------
# step runners
# --------------------------------------------------------------------------

def run_step(step: dict, store: Dict[str, dict]) -> None:
    kind = step["kind"]
    if kind == "evidence":
        out = build_evidence(step["input"])
        store[step["name"]] = out
        subset(out, step["expect"], step["name"])
    elif kind == "gate":
        cfg = step["config"]
        gate = v2.EventGate(peer_id=cfg.get("peer_id"), epoch=cfg["epoch"])
        for item in step["events"]:
            ok, why = gate.admit(item["event"])
            got = "ok" if ok else why
            assert got == item["expect"], f"{item['event']!r}: expected {item['expect']}, got {got}"
    elif kind == "handshake":
        try:
            hs = v2.parse_handshake_v2(step["input"], anchor_user_id=step["anchor_user_id"],
                                       live_session_ids=step["live_session_ids"])
        except v2.HandshakeError as e:
            exp = step["expect"]
            assert exp.get("error") == e.code, f"{step['name']}: got {e.code}"
            assert exp.get("field") == e.field
            if "required_sample_rate" in exp:
                assert e.to_message()["required_sample_rate"] == exp["required_sample_rate"]
            msg = e.to_message()
            assert msg["type"] == "error" and msg["contract_revision"] == v2.CONTRACT_REVISION
            return
        exp = step["expect"]
        assert exp.get("ok") is True, f"{step['name']}: expected error {exp}, handshake accepted"
        for k, val in exp.items():
            if k == "ok":
                continue
            assert get_path({"target": hs.target.to_dict()}, k) == (val or None if val == "" else val)
    elif kind == "negotiate":
        exp = step["expect"]
        try:
            assert v2.negotiated_schema(step["input"]) == exp["schema"]
        except v2.HandshakeError as e:
            assert (e.code, e.field) == (exp["error"], exp["field"])
    elif kind == "legacy_tier":
        cfg = RiskConfig(**step["config"])
        for case in step["cases"]:
            assert to_tier(case["risk"], cfg) == case["tier"], case
    elif kind == "policy_sequence":
        latched, since = False, None
        for i, w in enumerate(step["windows"], 1):
            if w["legacy_tier"] == "BLOCK" and not latched:
                latched, since = True, i
            pol = v2.build_policy(legacy_tier=w["legacy_tier"], risk_score=0.0, override=None,
                                  acoustic_status="available", latched=latched, latch_reason="tier_block",
                                  latch_since_seq=since, interlock_active=latched, challenge_open=False)
            assert pol["action"] == w["expect_action"], f"window {i}"
    elif kind == "client_parse":
        msg = step["message"]
        v = parse_verdict(msg)
        exp = step["expect"]
        if exp.get("none"):
            assert v is None
            return
        assert v is not None
        view = {"schema_version": v.schema_version, "acoustic": v.acoustic, "identity": v.identity,
                "parse_error": v.parse_error, "action": v.action,
                "authorized": v.authorized(step.get("now_ms")),
                "expired": v.is_expired(step.get("now_ms"))}
        for k, val in exp.items():
            assert get_path(view, k) == val, f"{step['name']}: {k}"
    elif kind == "session":
        run_session(step)
    else:  # pragma: no cover
        raise AssertionError(f"unknown fixture step kind {kind}")


def run_session(step: dict) -> None:
    sess, pipe = make_session()
    last_env = None
    for op in step["ops"]:
        what = op["op"]
        if what == "push":
            pipe.cm_llr = op.get("cm_llr", 0.0)
            pipe.asv_score = op.get("asv", 0.5)
            pipe.enrolled = op.get("enrolled", False)
            n = op.get("samples", window_samples(sess))
            pcm = speech_pcm(n) if op["audio"] == "speech" else np.zeros(n, dtype=np.int16)
            res = sess.push_chunk(pcm)
            if op.get("expect_none"):
                assert res is None
                continue
            assert res is not None and res.verdict_v2 is not None
            last_env = res.verdict_v2
            for k, val in op["expect"].items():
                assert get_path(last_env, k) == val, f"{step['name']} push: {k}={get_path(last_env, k)!r}"
        elif what == "reset":
            ev = {"event_id": op["event_id"], "epoch": op["epoch"], "reason": op["reason"]}
            ok, why = sess.gate.admit(ev)
            assert ("ok" if ok else why) == op["expect_admit"]
            if ok:
                sess.invalidate_evidence(op["reason"])
                state = sess.policy_state()
                for k, val in op["expect"].items():
                    assert get_path(state, k) == val, f"{step['name']} reset: {k}"
        elif what == "resync":
            state = sess.policy_state()
            for k, val in op["expect"].items():
                assert get_path(state, k) == val, f"{step['name']} resync: {k}"


@pytest.mark.parametrize("fid", IDS)
def test_fixture(fid: str) -> None:
    doc = load(fid)
    assert doc["fixture_id"] == fid
    assert doc["contract_revision"] == v2.CONTRACT_REVISION
    store: Dict[str, dict] = {}
    for step in doc["steps"]:
        run_step(step, store)
    for inv in doc["invariants"]:
        t = inv["type"]
        if t == "equal_across":
            vals = [get_path(store[s], inv["path"]) for s in inv["steps"]]
            assert all(x == vals[0] for x in vals), vals
        elif t == "differs_across":
            vals = [get_path(store[s], inv["path"]) for s in inv["steps"]]
            assert len({json.dumps(x, sort_keys=True) for x in vals}) > 1, vals
        elif t == "all_distinct":
            vals = [get_path(store[s], inv["path"]) for s in inv["steps"]]
            assert len(set(vals)) == len(vals), vals
        elif t == "forbidden_keys":
            forbidden = set(inv["keys"])

            def walk(o: Any) -> None:
                if isinstance(o, dict):
                    assert not (forbidden & set(o)), f"forbidden key in {sorted(forbidden & set(o))}"
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)

            for s in store.values():
                walk(s)
        else:  # pragma: no cover
            raise AssertionError(t)


def test_all_ten_fixtures_present_and_only_those() -> None:
    assert sorted(p.stem for p in FIXTURE_DIR.glob("*.json")) == IDS


def test_schema_validates_session_envelopes_and_fixture_envelope() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONTRACT_DIR / "verdict.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(load("A10")["steps"][3]["message"])
    for cm_llr, audio in [(3.0, "speech"), (-8.0, "speech"), (1.0, "silence")]:
        sess, pipe = make_session()
        pipe.cm_llr, pipe.asv_score, pipe.enrolled = cm_llr, 0.9, True
        pcm = speech_pcm(window_samples(sess)) if audio == "speech" else np.zeros(window_samples(sess), np.int16)
        env = sess.push_chunk(pcm).verdict_v2
        json.dumps(env, allow_nan=False)  # strict JSON: no NaN/Infinity anywhere
        validator.validate(env)
