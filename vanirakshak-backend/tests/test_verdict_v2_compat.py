"""verdict-v2 end to end: WebSocket, REST, alerts, audit, SDK, and the
old/new client x server compatibility matrix (issue #28)."""

from __future__ import annotations

import io
import json
import socket
import sys
import struct
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vanirakshak import verdict_v2 as v2
from vanirakshak.alerts import build_alert_payload
from vanirakshak.privacy.audit import AuditLog
from vanirakshak.sdk.client import (HandshakeRejected, StreamClient, VaniRakshakClient, parse_verdict,
                                    verdict_from_analyze)
from vanirakshak.server.app import ANCHOR_STATE, SESSIONS, app

app_module = sys.modules["vanirakshak.server.app"]

SR = 16000
SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "docs" / "contracts" / "verdict-v2"
                     / "verdict.schema.json").read_text(encoding="utf-8"))

LEGACY_VERDICT_KEYS = {"timestamp_ms", "risk_score", "p_spoof", "tier", "metrics", "trigger_challenge",
                       "interlock_active", "receipt_hash", "challenge", "semantic"}


def pcm_bytes(seconds: float = 4.5, seed: int = 3) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = 6000 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + rng.normal(0, 200, t.size)
    return x.astype(np.int16).tobytes()


def wav_bytes(seconds: float = 5.0) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm_bytes(seconds))
    return bio.getvalue()


def v2_handshake(**over) -> dict:
    h = {"session_id": "t-v2", "sample_rate": SR, "protocol": {"verdict_schema": 2}, "target": {"mode": "none"}}
    h.update(over)
    return h


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def anchor(monkeypatch):
    monkeypatch.setitem(ANCHOR_STATE, "user_id", "anchor-x")
    return "anchor-x"


def validator():
    jsonschema = pytest.importorskip("jsonschema")
    return jsonschema.Draft202012Validator(SCHEMA)


def first_verdict(ws, chunks: int = 3):
    for _ in range(chunks):
        ws.send_bytes(pcm_bytes(1.5))
    return ws.receive_json()


# --------------------------------------------------------------------------
# old client x new server: legacy wire shape is untouched
# --------------------------------------------------------------------------

def test_old_client_new_server_legacy_shape_unchanged(client, anchor) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"session_id": "t-legacy", "sample_rate": SR, "claimed_identity": ""}))
        ack = ws.receive_json()
        assert ack == {"type": "session_ack", "session_id": "t-legacy", "sample_rate": SR}
        verdict = first_verdict(ws)
        assert set(verdict) == LEGACY_VERDICT_KEYS
        assert "schema_version" not in verdict and "acoustic" not in verdict
        # Legacy compatibility decision: a blank claim still resolves to the loaded anchor.
        assert verdict["metrics"]["asv_evaluated"] in (True, False)


@pytest.mark.parametrize("handshake", [
    [1, 2, 3], 5, "x", None, True, [],                       # JSON array / scalar / null
    {"sample_rate": "sixteen"}, {"sample_rate": 0}, {"sample_rate": -16000}, {"sample_rate": "0"},
    {"sample_rate": None}, {"sample_rate": True}, {"sample_rate": {}}, {"sample_rate": 10 ** 9},
    {"sample_rate": 1e400},                                   # json.dumps -> Infinity
    {"sample_rate": 16000, "prior_fraud_score": "high"},
], ids=lambda h: json.dumps(h)[:40])
def test_v1_malformed_handshake_closes_1007_without_traceback(client, capfd, handshake) -> None:
    before = set(SESSIONS)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(handshake))
        msg = ws.receive_json()
        assert msg["type"] == "error" and msg["code"] == "invalid_handshake"
        assert ws.receive()["code"] == 1007
    assert set(SESSIONS) == before          # no session was created
    out = capfd.readouterr()
    assert "Traceback" not in out.out + out.err


def test_v1_valid_handshake_still_accepted_after_validation(client) -> None:
    for sr in (SR, "16000", 8000):  # legacy leniency kept for real rates and numeric strings
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_text(json.dumps({"sample_rate": sr, "session_id": f"t-ok-{sr}"}))
            assert ws.receive_json()["type"] == "session_ack"


class _GatedSemantic:
    """Stand-in for SEMANTIC_SIGNAL whose ASR pass blocks until released."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze_window(self, pcm, sr):
        self.started.set()
        assert self.release.wait(10)
        return {"available": True, "transcript": "late", "semantic_risk": 0.9, "keyword_risk": 0.9,
                "claim_risk": 0.0, "reason": None}


def _wait_for(cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_asr_callback_completing_after_reset_is_discarded(client, monkeypatch) -> None:
    gate = _GatedSemantic()
    monkeypatch.setattr(app_module, "SEMANTIC_SIGNAL", gate)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(session_id="t-late-asr")))
        ws.receive_json()
        assert first_verdict(ws)["epoch"] == 1
        assert gate.started.wait(5), "ASR pass was never scheduled"
        sess = SESSIONS["t-late-asr"]

        ws.send_text(json.dumps({"type": "evidence_reset", "event_id": "late-1", "epoch": 1, "reason": "gap"}))
        assert ws.receive_json()["epoch"] == 2
        assert sess.epoch == 2 and sess._semantic_state["semantic_risk"] == 0.0

        gate.release.set()                       # the epoch-1 ASR pass now completes
        time.sleep(0.5)                          # give the loop ample time to apply it
        assert sess._semantic_state["semantic_risk"] == 0.0, "stale ASR result refreshed the new epoch"
        assert sess._semantic_state.get("transcript", "") == ""


def test_asr_callback_in_same_epoch_is_applied(client, monkeypatch) -> None:
    """Positive control: without a reset the same callback does update the session,
    so the discard test above is sensitive to the epoch guard."""
    gate = _GatedSemantic()
    monkeypatch.setattr(app_module, "SEMANTIC_SIGNAL", gate)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(session_id="t-same-asr")))
        ws.receive_json()
        first_verdict(ws)
        assert gate.started.wait(5)
        sess = SESSIONS["t-same-asr"]
        gate.release.set()
        assert _wait_for(lambda: sess._semantic_state.get("semantic_risk") == 0.9)


def test_non_json_first_frame_still_1003(client) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_bytes(pcm_bytes(0.1))
        assert ws.receive()["code"] == 1003


# --------------------------------------------------------------------------
# new client x new server
# --------------------------------------------------------------------------

def test_v2_stream_envelope_validates_and_separates_evidence(client, anchor) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(claimed_identity="")))
        ack = ws.receive_json()
        assert ack["type"] == "session_ack" and ack["verdict_schema"] == 2
        assert ack["required_sample_rate"] == 16000 and ack["epoch"] == 1
        assert ack["target"]["selection"] == "none"
        env = first_verdict(ws)
    validator().validate(env)
    json.dumps(env, allow_nan=False)
    assert env["type"] == "verdict" and env["schema_version"] == 2 and env["seq"] == 1
    # A blank/absent claim never becomes the loaded anchor.
    assert env["identity"]["status"] == "no_target"
    assert env["identity"]["target"]["selection"] == "none" and env["identity"]["target"]["user_id"] is None
    # Default stub detector is not evidence, and legacy p_spoof is not reused for it.
    assert env["acoustic"]["status"] == "simulated" and env["acoustic"]["score"] is None
    assert env["acoustic"]["calibrated"] is False and env["acoustic"]["label"] is None
    assert env["policy"]["action"] != "ALLOW" or env["policy"]["authorizes"] is False
    assert "p_spoof" in env["legacy"] and "p_spoof" not in env["acoustic"]
    assert env["freshness"]["expires_at_ms"] == env["freshness"]["issued_at_ms"] + 3000
    # v2 messages carry no top-level legacy keys a legacy parser could read as ALLOW.
    assert "tier" not in env and "risk_score" not in env


def test_v2_explicit_and_default_anchor_are_labelled(client, anchor) -> None:
    for target, selection, user in [({"mode": "explicit", "user_id": "bob"}, "explicit", "bob"),
                                    ({"mode": "server_default_anchor"}, "server_default_anchor", anchor)]:
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_text(json.dumps(v2_handshake(session_id=f"t-{selection}", target=target)))
            ack = ws.receive_json()
            assert ack["target"]["selection"] == selection and ack["target"]["user_id"] == user
            env = first_verdict(ws)
            assert env["identity"]["target"]["selection"] == selection
            assert env["identity"]["target"]["peer_verified"] is False


@pytest.mark.parametrize("handshake,code,field", [
    ({"sample_rate": 8000}, "sample_rate_unsupported", "sample_rate"),
    ({"sample_rate": None}, "invalid_handshake", "sample_rate"),
    ({"protocol": {"verdict_schema": 3}}, "unsupported_schema", "protocol.verdict_schema"),
    ({"claimed_identity": "alice", "target": None}, "invalid_handshake", "target"),
    ({"target": {"mode": "explicit", "user_id": ""}}, "invalid_handshake", "target.user_id"),
    ({"prior_fraud_score": float("nan")}, "invalid_handshake", "prior_fraud_score"),
])
def test_v2_invalid_handshake_rejected_with_1007(client, handshake, code, field) -> None:
    body = v2_handshake(**handshake)
    body = {k: v for k, v in body.items() if v is not None or k == "sample_rate"}
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(body))
        msg = ws.receive_json()
        assert (msg["type"], msg["code"], msg["field"]) == ("error", code, field)
        assert ws.receive()["code"] == 1007
    assert "t-v2" not in SESSIONS


def test_v2_duplicate_live_session_id_rejected(client) -> None:
    with client.websocket_connect("/ws/stream") as first:
        first.send_text(json.dumps(v2_handshake(session_id="dup-live")))
        assert first.receive_json()["type"] == "session_ack"
        with client.websocket_connect("/ws/stream") as second:
            second.send_text(json.dumps(v2_handshake(session_id="dup-live")))
            assert second.receive_json()["code"] == "session_id_in_use"
            assert second.receive()["code"] == 1007


def test_v2_odd_length_frame_is_rejected_without_verdict(client) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(session_id="t-odd")))
        ws.receive_json()
        ws.send_bytes(b"\x01\x02\x03")
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "malformed_frame"
        env = first_verdict(ws)  # the stream is still healthy and aligned
        assert env["type"] == "verdict" and env["seq"] == 1


def test_v2_reset_resync_late_duplicate_and_call_end(client) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(session_id="t-reset", target={"mode": "none", "peer_id": "peer-a"})))
        ws.receive_json()
        env = first_verdict(ws)
        assert env["epoch"] == 1

        ws.send_text(json.dumps({"type": "evidence_reset", "event_id": "r1", "epoch": 1, "reason": "mute",
                                 "peer_id": "peer-a"}))
        ack = ws.receive_json()
        assert ack["type"] == "evidence_reset_ack" and ack["epoch"] == 2 and ack["fresh_window_required"] is True
        assert ack["policy"]["action"] == "UNASSESSED" and ack["policy"]["authorizes"] is False

        for ev, why in [({"type": "evidence_reset", "event_id": "r1", "epoch": 2, "reason": "mute", "peer_id": "peer-a"},
                         "duplicate"),
                        ({"type": "evidence_reset", "event_id": "r2", "epoch": 1, "reason": "gap", "peer_id": "peer-a"},
                         "late"),
                        ({"type": "evidence_reset", "event_id": "r3", "epoch": 2, "reason": "gap", "peer_id": "peer-z"},
                         "wrong_peer"),
                        ({"type": "evidence_reset", "event_id": "r4", "epoch": 2, "reason": "bogus", "peer_id": "peer-a"},
                         "malformed"),
                        ({"type": "weird"}, "malformed")]:
            ws.send_text(json.dumps(ev))
            rej = ws.receive_json()
            assert rej["type"] == "event_rejected" and rej["reason"] == why and rej["epoch"] == 2
        ws.send_text("not json")
        assert ws.receive_json()["reason"] == "malformed"

        ws.send_text(json.dumps({"type": "resync"}))
        st = ws.receive_json()
        assert st["type"] == "policy_state" and st["epoch"] == 2 and st["last_seq"] == 1
        assert st["fresh_window_required"] is True and st["policy"]["action"] == "UNASSESSED"

        # Only a fresh full window in the new epoch produces the next verdict.
        ws.send_bytes(pcm_bytes(1.0))
        env2 = first_verdict(ws, chunks=3)
        assert env2["epoch"] == 2 and env2["seq"] == 2

        ws.send_text(json.dumps({"type": "evidence_reset", "event_id": "r9", "epoch": 2, "reason": "call_end",
                                 "peer_id": "peer-a"}))
        assert ws.receive_json()["type"] == "session_closed"
        assert ws.receive()["code"] == 1000


def test_legacy_session_ignores_control_text(client) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"sample_rate": SR, "session_id": "t-legacy-ctl"}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "resync"}))
        verdict = first_verdict(ws)
        assert set(verdict) == LEGACY_VERDICT_KEYS


# --------------------------------------------------------------------------
# REST
# --------------------------------------------------------------------------

def test_rest_analyze_legacy_unchanged_and_v2_opt_in(client, anchor) -> None:
    wav = wav_bytes()
    legacy = client.post("/v1/analyze", files={"audio": ("a.wav", wav, "audio/wav")})
    assert legacy.status_code == 200
    assert legacy.json()["verdict_v2"] is None and legacy.json()["verdict_v2_summary"] is None

    v = client.post("/v1/analyze", data={"verdict_schema": "2"}, files={"audio": ("a.wav", wav, "audio/wav")})
    assert v.status_code == 200, v.text
    body = v.json()
    env = body["verdict_v2"]
    validator().validate(env)
    assert env["freshness"]["mode"] == "batch" and env["freshness"]["expires_at_ms"] is None
    assert env["identity"]["status"] == "no_target"
    assert body["verdict_v2_summary"]["windows"] == len(body["windows"])
    # Legacy fields keep legacy meaning.
    assert body["p_spoof"] == env["legacy"]["p_spoof"]

    ex = client.post("/v1/analyze", data={"verdict_schema": "2", "target_mode": "explicit", "target_user_id": "bob"},
                     files={"audio": ("a.wav", wav, "audio/wav")})
    assert ex.json()["verdict_v2"]["identity"]["target"]["user_id"] == "bob"


@pytest.mark.parametrize("data", [
    {"verdict_schema": "3"},
    {"verdict_schema": "2", "claimed_identity": "alice"},
    {"verdict_schema": "2", "target_mode": "explicit"},
    {"verdict_schema": "2", "target_mode": "bogus"},
])
def test_rest_analyze_v2_rejects_bad_selection(client, data) -> None:
    r = client.post("/v1/analyze", data=data, files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 400


def test_rest_sessions_v2_and_legacy(client, anchor) -> None:
    legacy = client.post("/v1/sessions", json={})
    assert legacy.status_code == 200 and set(legacy.json()) == {"session_id"}
    assert SESSIONS[legacy.json()["session_id"]].context.claimed_identity == anchor  # legacy fallback kept
    r = client.post("/v1/sessions", json={"verdict_schema": 2})
    assert r.status_code == 200
    out = r.json()
    assert out["verdict_schema"] == 2 and out["target"]["selection"] == "none"
    assert SESSIONS[out["session_id"]].context.claimed_identity == ""  # never the anchor
    assert client.post("/v1/sessions", json={"verdict_schema": 2, "target": {"mode": "explicit"}}).status_code == 400
    assert client.post("/v1/sessions", json={"verdict_schema": 2, "prior_fraud_score": 5}).status_code == 400
    assert client.post("/v1/sessions", json={"verdict_schema": 9}).status_code == 400


# --------------------------------------------------------------------------
# alerts and audit
# --------------------------------------------------------------------------

def _env_for_alert() -> dict:
    from tests.test_verdict_v2_fixtures import load
    return load("A10")["steps"][3]["message"]


def test_alert_payload_legacy_keys_unchanged_and_evidence_additive() -> None:
    legacy = build_alert_payload("s", 71.0, "BLOCK", True, "h")
    assert "evidence" not in legacy
    assert set(legacy) == {"source", "session_id", "timestamp_ms", "risk", "tier", "interlock_active",
                           "receipt_hash", "challenge_phrase", "message"}
    withv = build_alert_payload("s", 71.0, "BLOCK", True, "h", verdict=_env_for_alert())
    assert {k: withv[k] for k in legacy if k != "timestamp_ms"} == {k: legacy[k] for k in legacy if k != "timestamp_ms"}
    ev = withv["evidence"]
    assert ev["acoustic"]["status"] == "available" and ev["identity"]["status"] == "matched"
    assert ev["policy"]["action"] == "ALLOW" and ev["contract_revision"] == v2.CONTRACT_REVISION
    assert not any(w in json.dumps(ev).lower() for w in ("clone", "splice", "vocoder"))


def test_audit_chain_with_and_without_verdict(tmp_path) -> None:
    log = AuditLog(path=tmp_path / "a.jsonl")
    log.append(session_id="s", caller_id="c", claimed_identity="u", risk_score=10, tier="ALLOW", features={"x": 1.0})
    summary = v2.audit_summary(_env_for_alert())
    log.append(session_id="s", caller_id="c", claimed_identity="u", risk_score=10, tier="ALLOW",
               features={"x": 1.0}, verdict=summary)
    assert log.verify_chain()
    assert log.tail(2)[0].to_public_dict()["verdict"] is None
    assert log.tail(2)[1].to_public_dict()["verdict"]["acoustic_status"] == "available"
    reloaded = AuditLog(path=tmp_path / "a.jsonl")
    assert reloaded.verify_chain() and len(reloaded.tail(10)) == 2
    reloaded._events[-1].verdict["policy_action"] = "BLOCK"  # tamper with the digest
    assert not reloaded.verify_chain()


def test_legacy_audit_hash_is_independent_of_new_field() -> None:
    a, b = AuditLog(), AuditLog()
    ea = a.append(session_id="s", caller_id="c", claimed_identity="u", risk_score=1, tier="ALLOW", features={})
    eb = b.append(session_id="s", caller_id="c", claimed_identity="u", risk_score=1, tier="ALLOW", features={})
    # Payload (apart from ts) has no verdict key, so pre-v2 chains keep verifying.
    assert ea.verdict is None and eb.verdict is None and a.verify_chain() and b.verify_chain()


def test_session_writes_verdict_digest_to_audit(client) -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(v2_handshake(session_id="t-audit")))
        ws.receive_json()
        env = first_verdict(ws)
    events = [e for e in app_module.AUDIT.tail(50) if e.session_id == "t-audit"]
    assert events and events[-1].verdict["seq"] == env["seq"]
    assert events[-1].receipt_hash == env["receipt_hash"]
    assert app_module.AUDIT.verify_chain()


# --------------------------------------------------------------------------
# SDK
# --------------------------------------------------------------------------

def test_sdk_legacy_message_shows_acoustic_unavailable_and_never_authorizes() -> None:
    v = parse_verdict({"risk_score": 5.0, "p_spoof": 0.05, "tier": "ALLOW", "metrics": {},
                       "trigger_challenge": False, "interlock_active": False, "receipt_hash": "h"})
    assert v.schema_version == 1
    assert v.acoustic["status"] == "unavailable" and v.acoustic["reason"] == "legacy_only_evidence"
    assert v.acoustic["score"] is None
    assert v.identity["status"] == "unavailable"
    assert v.authorized() is False and v.is_expired() is True


def test_sdk_skips_non_verdicts_and_never_defaults_tier_to_allow() -> None:
    assert parse_verdict({"type": "session_ack", "session_id": "x", "sample_rate": SR}) is None
    assert parse_verdict({"type": "session_closed", "reason": "r"}) is None
    assert parse_verdict({"risk_score": 1.0}) is None      # no tier -> not a verdict
    assert parse_verdict({"tier": "ALLOW"}) is None        # no risk_score -> not a verdict
    assert parse_verdict("garbage") is None


def test_sdk_v2_authorization_is_fail_closed() -> None:
    env = _env_for_alert()
    v = parse_verdict(env)
    assert v.authorized(now_ms=env["freshness"]["issued_at_ms"] + 10) is True
    assert v.authorized(now_ms=env["freshness"]["expires_at_ms"]) is False  # expired
    for mutate in [lambda e: e["acoustic"].update(status="unavailable", score=None, reason="silence"),
                   lambda e: e["policy"].update(authorizes=False),
                   lambda e: e["policy"]["latch"].update(active=True),
                   lambda e: e["policy"].update(interlock_active=True),
                   lambda e: e["policy"].update(action="UNASSESSED")]:
        e = json.loads(json.dumps(env))
        mutate(e)
        assert parse_verdict(e).authorized(now_ms=env["freshness"]["issued_at_ms"] + 10) is False
    bad = json.loads(json.dumps(env))
    del bad["policy"]
    pv = parse_verdict(bad)
    assert pv.parse_error and pv.action == "UNASSESSED" and pv.authorized() is False
    bad2 = json.loads(json.dumps(env))
    bad2["policy"]["action"] = "MAYBE"
    assert parse_verdict(bad2).parse_error


def test_sdk_analyze_verdict_legacy_server_body() -> None:
    v = verdict_from_analyze({"calibrated_risk": 12.0, "p_spoof": 0.1, "tier": "ALLOW", "receipt_hash": "r",
                              "breakdown": {}})
    assert v.acoustic["status"] == "unavailable" and v.authorized() is False


class _Live:
    """A real local uvicorn server for the SDK sockets (127.0.0.1 only)."""

    def __enter__(self):
        import uvicorn
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.1)
        assert self.server.started
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def test_new_sdk_new_server_v2_roundtrip() -> None:
    with _Live() as host:
        c = VaniRakshakClient(host=host)
        with c.stream() as s:
            assert s.negotiated_schema == 2 and s.session_id.startswith("sdk-")
            v = None
            for _ in range(3):
                v = s.send_chunk(pcm_bytes(1.5))
            assert v is not None and v.schema_version == 2
            assert v.acoustic["status"] == "simulated" and v.identity["status"] == "no_target"
            assert v.authorized() is False
            reply = s.reset_evidence("gap")
            assert reply["type"] == "evidence_reset_ack" and s.epoch == 2
            st = s.resync()
            assert st["policy"]["action"] == "UNASSESSED"
        with pytest.raises(HandshakeRejected) as ei:
            with c.stream(sample_rate=8000):
                pass
        assert ei.value.code == "sample_rate_unsupported"


def test_new_sdk_old_server_falls_back_and_shows_acoustic_unavailable() -> None:
    """Old server: legacy ack (no verdict_schema) and flat verdicts."""
    from websockets.sync.server import serve

    seen = {}

    def handler(conn):
        seen["handshake"] = json.loads(conn.recv())
        conn.send(json.dumps({"type": "session_ack", "session_id": "old", "sample_rate": SR}))
        conn.recv()
        conn.send(json.dumps({"timestamp_ms": 1, "risk_score": 5.0, "p_spoof": 0.05, "tier": "ALLOW", "metrics": {},
                              "trigger_challenge": False, "interlock_active": False, "receipt_hash": "h",
                              "challenge": None, "semantic": {}}))

    with serve(handler, "127.0.0.1", 0) as srv:
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        port = srv.socket.getsockname()[1]
        with VaniRakshakClient(host=f"http://127.0.0.1:{port}").stream() as s:
            assert s.negotiated_schema == 1
            v = s.send_chunk(b"\x00\x00" * 160)
            with pytest.raises(RuntimeError):
                s.resync()
        srv.shutdown()
    assert seen["handshake"]["protocol"] == {"verdict_schema": 2}  # old server just ignores it
    assert v.schema_version == 1 and v.tier == "ALLOW"
    assert v.acoustic["status"] == "unavailable" and v.acoustic["reason"] == "legacy_only_evidence"
    assert v.authorized() is False
    assert v.p_spoof == 0.05  # legacy meaning kept, never reused as acoustic score


def test_sdk_timeout_or_close_returns_none_not_allow() -> None:
    from websockets.sync.server import serve

    def handler(conn):
        conn.recv()
        conn.send(json.dumps({"type": "session_ack", "session_id": "q", "sample_rate": SR, "verdict_schema": 2,
                              "epoch": 1}))
        conn.recv()
        conn.send(json.dumps({"type": "session_closed", "session_id": "q", "reason": "biometric_erasure"}))

    with serve(handler, "127.0.0.1", 0) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.socket.getsockname()[1]
        with VaniRakshakClient(host=f"http://127.0.0.1:{port}").stream() as s:
            assert s.send_chunk(b"\x00\x00" * 160) is None
            assert s.closed_reason == "biometric_erasure"
        srv.shutdown()


def test_old_sdk_style_client_against_new_server_legacy_path() -> None:
    """Handshake exactly as the pre-v2 SDK sent it."""
    with _Live() as host:
        from websockets.sync.client import connect
        with connect(host.replace("http", "ws") + "/v1/stream") as ws:
            ws.send(json.dumps({"session_id": "sdk-stream", "caller_id": "c", "claimed_identity": "",
                                "sample_rate": 16000, "transaction_value_inr": 0.0}))
            ack = json.loads(ws.recv(timeout=5))
            assert ack == {"type": "session_ack", "session_id": "sdk-stream", "sample_rate": 16000}
            for _ in range(3):
                ws.send(pcm_bytes(1.5))
            d = json.loads(ws.recv(timeout=20))
            assert set(d) == LEGACY_VERDICT_KEYS


# --------------------------------------------------------------------------
# invariants that the contract promises
# --------------------------------------------------------------------------

def test_acoustic_block_ignores_identity_and_context_inputs() -> None:
    import inspect
    assert list(inspect.signature(v2.build_acoustic).parameters) == ["cm_llr", "quality", "kind", "detector_name"]
    q = v2.WindowQuality(4.04, -20.0, 0.9, 20.0)
    assert v2.build_acoustic(-1.5, q, "trained", "X") == v2.build_acoustic(-1.5, q, "trained", "X")


def test_acoustic_score_is_not_legacy_p_spoof() -> None:
    q = v2.WindowQuality(4.04, -20.0, 0.9, 20.0)
    a = v2.build_acoustic(0.0, q, "trained", "X")
    assert a["score"] == 0.5 and a["calibrated"] is False and a["score_kind"] == "cm_logistic_uncalibrated"
    hi = v2.build_acoustic(60.0, q, "trained", "X")["score"]
    lo = v2.build_acoustic(-60.0, q, "trained", "X")["score"]
    assert 0.0 <= hi < lo <= 1.0 and all(np.isfinite([hi, lo]))
    assert v2.build_acoustic(float("inf"), q, "trained", "X")["status"] == "unavailable"
    assert v2.build_acoustic(float("nan"), q, "trained", "X")["reason"] == "detector_nonfinite"
