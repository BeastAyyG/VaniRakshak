"""F5: an active BLOCK latch survives disconnect/reconnect of the same call
(session_id), is not cleared by evidence_reset, and is not inherited by a
different session_id (issue #28)."""

from __future__ import annotations

import json
import sys

import pytest
from fastapi.testclient import TestClient

from tests.test_verdict_v2_compat import _Live, first_verdict, pcm_bytes, v2_handshake, validator
from tests.test_verdict_v2_fixtures import FakePipeline
from vanirakshak import verdict_v2 as v2
from vanirakshak.sdk.client import VaniRakshakClient
from vanirakshak.server.app import app

app_module = sys.modules["vanirakshak.server.app"]


@pytest.fixture()
def fake(monkeypatch):
    pipe = FakePipeline()
    pipe.enrolled = True
    monkeypatch.setattr(app_module, "PIPELINE", pipe)
    return pipe


def attack(pipe) -> None:
    pipe.cm_llr, pipe.asv_score = -8.0, 0.02   # decisive impostor -> BLOCK


def clean(pipe) -> None:
    pipe.cm_llr, pipe.asv_score = 3.0, 0.9     # clean, matched -> would be ALLOW


def connect(client, sid: str, **over):
    return client.websocket_connect("/ws/stream"), v2_handshake(session_id=sid, target={"mode": "explicit",
                                                                                          "user_id": "target-a"},
                                                                **over)


def establish_block(client, pipe, sid: str) -> dict:
    attack(pipe)
    cm, hs = connect(client, sid)
    with cm as ws:
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        assert ack["latch"] == {"active": False, "restored": False, "reason": None, "since_seq": None}
        env = first_verdict(ws)
    assert env["policy"]["action"] == "BLOCK" and env["policy"]["latch"]["active"] is True
    assert env["policy"]["latch"]["reason"] == "impostor"
    return env


def test_block_survives_disconnect_and_reconnect_with_fresh_valid_audio(fake) -> None:
    client = TestClient(app)
    sid = "f5-same-call"
    first = establish_block(client, fake, sid)
    clean(fake)                                    # the new connection carries clean, valid audio
    cm, hs = connect(client, sid)
    with cm as ws:
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        # Before any fresh evidence: BLOCK (latched), never ALLOW or UNASSESSED.
        assert ack["epoch"] == 1 and ack["fresh_window_required"] is True
        assert ack["latch"]["active"] is True and ack["latch"]["restored"] is True
        assert ack["latch"]["reason"] == "impostor"
        assert ack["policy"]["action"] == "BLOCK" and ack["policy"]["authorizes"] is False
        assert "latch_restored" in ack["policy"]["reasons"]
        ws.send_text(json.dumps({"type": "resync"}))
        st = ws.receive_json()
        assert st["policy"]["action"] == "BLOCK" and st["latch_restored"] is True and st["last_seq"] == 0
        # Fresh valid evidence arrives; the interlock still holds.
        env = first_verdict(ws)
    validator().validate(env)                      # schema r1 unchanged
    assert env["acoustic"]["status"] == "available"
    assert env["legacy"]["tier"] == "ALLOW"        # the window alone would have been ALLOW
    assert env["policy"]["window_action"] == "ALLOW"
    assert env["policy"]["action"] == "BLOCK" and env["policy"]["authorizes"] is False
    assert env["policy"]["latch"]["active"] is True and env["policy"]["interlock_active"] is True
    assert env["policy"]["latch"]["reason"] == first["policy"]["latch"]["reason"]
    assert "latch_restored" in env["policy"]["reasons"]


def test_different_session_id_does_not_inherit_the_latch(fake) -> None:
    client = TestClient(app)
    establish_block(client, fake, "f5-victim-call")
    clean(fake)
    cm, hs = connect(client, "f5-other-call")
    with cm as ws:
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        assert ack["latch"]["active"] is False and ack["latch"]["restored"] is False
        assert ack["policy"]["action"] == "UNASSESSED"
        env = first_verdict(ws)
    assert env["policy"]["action"] == "ALLOW" and env["policy"]["latch"]["active"] is False
    # A server-generated id (no session_id in the handshake) is also isolated.
    cm2, hs2 = connect(client, "f5-x")
    hs2.pop("session_id")
    with cm2 as ws:
        ws.send_text(json.dumps(hs2))
        assert ws.receive_json()["latch"]["active"] is False


def test_evidence_reset_does_not_clear_a_restored_latch_and_it_persists_again(fake) -> None:
    client = TestClient(app)
    sid = "f5-reset-call"
    establish_block(client, fake, sid)
    clean(fake)
    cm, hs = connect(client, sid)
    with cm as ws:
        ws.send_text(json.dumps(hs))
        assert ws.receive_json()["latch"]["restored"] is True
        ws.send_text(json.dumps({"type": "evidence_reset", "event_id": "f5-r1", "epoch": 1, "reason": "replacement"}))
        ack = ws.receive_json()
        assert ack["type"] == "evidence_reset_ack" and ack["epoch"] == 2
        assert ack["policy"]["action"] == "BLOCK" and ack["policy"]["latch"]["active"] is True
        assert ack["latch_restored"] is True and ack["fresh_window_required"] is True
        env = first_verdict(ws)
        assert env["epoch"] == 2 and env["policy"]["action"] == "BLOCK"
        ws.send_text(json.dumps({"type": "evidence_reset", "event_id": "f5-r2", "epoch": 2, "reason": "call_end"}))
        assert ws.receive_json()["type"] == "session_closed"
    # Even after call_end and a second reconnect the same id is still latched.
    cm, hs = connect(client, sid)
    with cm as ws:
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        assert ack["latch"]["active"] is True and ack["policy"]["action"] == "BLOCK"


def test_reconnect_without_prior_block_is_not_latched(fake) -> None:
    client = TestClient(app)
    clean(fake)
    for _ in range(2):
        cm, hs = connect(client, "f5-clean-call")
        with cm as ws:
            ws.send_text(json.dumps(hs))
            assert ws.receive_json()["latch"]["active"] is False
            assert first_verdict(ws)["policy"]["action"] == "ALLOW"


def test_legacy_v1_sessions_do_not_use_the_registry(fake) -> None:
    """v1 clients share ids such as 'sdk-stream'; they must neither write nor read latches."""
    client = TestClient(app)
    attack(fake)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"session_id": "f5-legacy", "sample_rate": 16000, "claimed_identity": "target-a"}))
        ws.receive_json()
        assert first_verdict(ws)["tier"] == "BLOCK"
    assert app_module.LATCHES.get("f5-legacy") is None
    clean(fake)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"session_id": "f5-legacy", "sample_rate": 16000, "claimed_identity": "target-a"}))
        ws.receive_json()
        v = first_verdict(ws)
        assert v["tier"] == "ALLOW" and v["interlock_active"] is False


def test_v2_session_id_is_still_unique_among_live_sessions(fake) -> None:
    client = TestClient(app)
    establish_block(client, fake, "f5-live-dup")
    cm, hs = connect(client, "f5-live-dup")
    with cm as first:
        first.send_text(json.dumps(hs))
        first.receive_json()
        cm2, hs2 = connect(client, "f5-live-dup")
        with cm2 as second:
            second.send_text(json.dumps(hs2))
            assert second.receive_json()["code"] == "session_id_in_use"


def test_latch_registry_unit() -> None:
    reg = v2.LatchRegistry(max_entries=2)
    reg.set_if_absent("a", "impostor", 3)
    reg.set_if_absent("a", "other", 9)             # first write wins; nothing overwrites or clears
    assert reg.get("a") == {"reason": "impostor", "since_seq": 3}
    reg.set_if_absent("b", None, 1)
    reg.set_if_absent("c", None, 1)
    assert reg.get("a") is None and reg.get("b") is not None and len(reg) == 2   # bounded, oldest dropped
    assert reg.get("missing") is None
    got = reg.get("b")
    got["reason"] = "tampered"
    assert reg.get("b")["reason"] is None          # callers receive copies


def test_idle_policy_restored_latch_is_block_with_reason() -> None:
    p = v2.idle_policy(latched=True, latch_reason="impostor", latch_since_seq=3, latch_restored=True)
    assert p["action"] == "BLOCK" and p["authorizes"] is False
    assert p["reasons"] == ["no_current_evidence", "latched_block", "latch_restored"]
    q = v2.idle_policy(latched=False, latch_reason=None, latch_since_seq=None, latch_restored=True)
    assert q["action"] == "UNASSESSED" and "latch_restored" not in q["reasons"]


def test_sdk_reuses_session_id_and_sees_restored_latch(fake) -> None:
    with _Live() as host:
        c = VaniRakshakClient(host=host)
        attack(fake)
        with c.stream(session_id="f5-sdk-call", target={"mode": "explicit", "user_id": "target-a"}) as s:
            assert s.session_id == "f5-sdk-call" and s.latch["active"] is False
            v = None
            for _ in range(3):
                v = s.send_chunk(pcm_bytes(1.5))
            assert v.action == "BLOCK" and v.authorized() is False
        clean(fake)
        with c.stream(session_id="f5-sdk-call", target={"mode": "explicit", "user_id": "target-a"}) as s:
            assert s.latch["active"] is True and s.latch["restored"] is True
            assert s.ack["policy"]["action"] == "BLOCK"
            v = None
            for _ in range(3):
                v = s.send_chunk(pcm_bytes(1.5))
            assert v.action == "BLOCK" and v.authorized() is False
        with c.stream(target={"mode": "explicit", "user_id": "target-a"}) as s:   # new call, new id
            assert s.session_id != "f5-sdk-call" and s.latch["active"] is False
