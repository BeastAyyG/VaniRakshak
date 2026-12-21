"""Durable BLOCK latches and the authoritative release path (issue #28, PR #39).

* restart persistence across real processes, kill mid-write, concurrent writers
* corrupt / wrong-version store fails closed
* release: scope, reason, audit row, one id only, never from a client or a model

No credential is written to disk, logged or printed: test keys are random per run.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_verdict_v2_compat import first_verdict, v2_handshake
from tests.test_verdict_v2_fixtures import FakePipeline
from vanirakshak import verdict_v2 as v2
from vanirakshak.privacy.audit import AuditLog
from vanirakshak.latch_store import SCHEMA_VERSION, LatchStoreError, SqliteLatchStore
from vanirakshak.server.app import app
from vanirakshak.server.auth import Authenticator

app_module = sys.modules["vanirakshak.server.app"]
BACKEND = Path(__file__).resolve().parent.parent


def probe(store: str, mode: str, sid: str) -> dict:
    out = subprocess.run([sys.executable, "-m", "tests._latch_probe", store, mode, sid], cwd=BACKEND,
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------
# restart persistence
# --------------------------------------------------------------------------

def test_block_survives_server_restart_same_session_id(tmp_path) -> None:
    store = str(tmp_path / "latch.sqlite")
    first = probe(store, "establish", "dur-restart-call")        # process 1: BLOCK, then exits
    assert first["action"] == "BLOCK" and first["ack_latch"]["active"] is False
    second = probe(store, "reconnect", "dur-restart-call")       # process 2: new interpreter, same store
    assert second["ack_latch"]["active"] is True and second["ack_latch"]["restored"] is True
    assert second["ack_latch"]["reason"] == "impostor"
    assert second["ack_action"] == "BLOCK" and second["action"] == "BLOCK" and second["authorizes"] is False
    other = probe(store, "reconnect", "dur-restart-other")       # another id inherits nothing
    assert other["ack_latch"]["active"] is False and other["action"] == "ALLOW"


def test_without_a_store_a_restart_forgets_the_latch() -> None:
    """Control for the test above: this is exactly what the durable store prevents."""
    probe("-", "establish", "dur-nostore-call")
    again = probe("-", "reconnect", "dur-nostore-call")
    assert again["ack_latch"]["active"] is False and again["action"] == "ALLOW"


def test_registry_reload_keeps_latch_release_and_order(tmp_path) -> None:
    path = tmp_path / "l.sqlite"
    s = SqliteLatchStore(path)
    reg = v2.LatchRegistry(store=s)
    reg.set_if_absent("a", "impostor", 3)
    reg.set_if_absent("b", "tier_block", 5)
    reg.release("b", {"released_by": "k", "reason": "verified", "released_at_ms": 1, "session_id": "b"})
    s.close()
    reg2 = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert reg2.degraded is None
    assert reg2.get("a") == {"reason": "impostor", "since_seq": 3}
    assert reg2.get("b") is None and reg2.get_release("b")["reason"] == "verified"
    assert reg2.get("never-seen") is None


# --------------------------------------------------------------------------
# crash / kill mid-write, concurrent writers
# --------------------------------------------------------------------------

_WRITER = """
import sys
from vanirakshak import verdict_v2 as v2
from vanirakshak.privacy.audit import AuditLog
from vanirakshak.latch_store import SqliteLatchStore
reg = v2.LatchRegistry(store=SqliteLatchStore(sys.argv[1]))
i = 0
while True:
    reg.set_if_absent(f"kill-{i}", "impostor", i)
    print(i, flush=True)          # printed only after the commit returned
    i += 1
"""


def test_kill_mid_write_keeps_every_acknowledged_latch(tmp_path) -> None:
    path = tmp_path / "k.sqlite"
    p = subprocess.Popen([sys.executable, "-c", _WRITER, str(path)], cwd=BACKEND, stdout=subprocess.PIPE, text=True)
    acked = -1
    try:
        deadline = time.time() + 120
        while acked < 40 and time.time() < deadline:
            line = p.stdout.readline()
            if not line:
                break
            acked = int(line)
    finally:
        p.kill()                                             # hard kill, no cleanup
        p.wait(timeout=30)
    assert acked >= 40, "writer made no progress"
    reg = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert reg.degraded is None                              # a killed writer does not corrupt the store
    for i in range(acked + 1):
        assert reg.get(f"kill-{i}") == {"reason": "impostor", "since_seq": i}, i


def test_concurrent_writers_two_connections_wal(tmp_path) -> None:
    path = tmp_path / "c.sqlite"
    regs = [v2.LatchRegistry(store=SqliteLatchStore(path)) for _ in range(4)]
    errors = []

    def work(n: int) -> None:
        try:
            for i in range(60):
                regs[n].set_if_absent(f"w{n}-{i}", "impostor", i)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors and all(r.degraded is None for r in regs)
    fresh = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert len(fresh) == 240
    assert sqlite3.connect(str(path)).execute("PRAGMA journal_mode").fetchone()[0] == "wal"


# --------------------------------------------------------------------------
# fail closed
# --------------------------------------------------------------------------

def test_corrupt_store_fails_closed_and_stays_closed_after_restart(tmp_path, caplog) -> None:
    path = tmp_path / "bad.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 50)
    reg = v2.LatchRegistry(store=SqliteLatchStore(path))     # server still starts
    assert reg.degraded == "latch_store_unreadable"
    assert reg.get("any-session") == {"reason": "latch_store_unreadable", "since_seq": None}
    assert list(tmp_path.glob("bad.sqlite.corrupt-*")), "unreadable store must be kept for review"
    assert any("unreadable" in r.message for r in caplog.records)
    # a restart must not forget that the store was bad
    reg2 = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert reg2.degraded == "latch_store_unreadable"
    assert reg2.get("another") is not None
    # an authenticated release clears that one id only
    assert reg2.release("any-session", {"released_by": "k", "reason": "checked", "released_at_ms": 1,
                                        "session_id": "any-session"}) is not None
    assert reg2.get("any-session") is None and reg2.get("another") is not None


def test_future_schema_version_fails_closed(tmp_path) -> None:
    path = tmp_path / "v.sqlite"
    SqliteLatchStore(path).close()
    c = sqlite3.connect(str(path))
    c.execute("UPDATE meta SET v=? WHERE k='schema_version'", (str(SCHEMA_VERSION + 1),))
    c.commit()
    c.close()
    reg = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert reg.degraded == "latch_store_unreadable" and reg.get("x") is not None


def test_unusable_path_is_degraded_not_a_crash(tmp_path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    reg = v2.LatchRegistry(store=SqliteLatchStore(blocker / "sub" / "l.sqlite"))   # parent is a file
    assert reg.degraded == "latch_store_unreadable"
    reg.set_if_absent("m", "impostor", 1)                    # still latches, in memory
    assert reg.get("m")["reason"] == "impostor"
    with pytest.raises(LatchStoreError):                     # a release that cannot be stored is refused
        reg.release("m", {"released_by": "k", "reason": "r", "released_at_ms": 1, "session_id": "m"})
    assert reg.get("m") is not None


def test_failed_write_degrades_instead_of_forgetting(tmp_path) -> None:
    s = SqliteLatchStore(tmp_path / "w.sqlite")
    reg = v2.LatchRegistry(store=s)
    s.close()                                                # the disk "goes away"
    reg.set_if_absent("w1", "impostor", 1)
    assert reg.get("w1") is not None and reg.degraded == "latch_store_write_failed"
    assert reg.get("unseen") is not None                     # unknown is no longer assumed clean


def test_eviction_drops_released_records_before_active_latches() -> None:
    reg = v2.LatchRegistry(max_entries=2)
    reg.set_if_absent("a", "impostor", 1)
    reg.set_if_absent("b", "impostor", 1)
    reg.release("a", {"released_by": "k", "reason": "r", "released_at_ms": 1, "session_id": "a"})
    reg.set_if_absent("c", "impostor", 1)
    assert reg.get("b") is not None and reg.get("c") is not None and reg.get_release("a") is None


# --------------------------------------------------------------------------
# authoritative release
# --------------------------------------------------------------------------

@pytest.fixture()
def fake(monkeypatch):
    pipe = FakePipeline()
    pipe.enrolled = True
    monkeypatch.setattr(app_module, "PIPELINE", pipe)
    return pipe


class _Hdr(dict):
    """Header dict whose repr hides the credential, so a failing test cannot print it."""

    def __repr__(self) -> str:
        return "<headers hidden>"


@pytest.fixture()
def keys(monkeypatch):
    """Random per-run credentials injected through the same env var the server reads."""
    secrets_ = {n: secrets.token_hex(16) for n in ("rel", "ops", "wild")}
    monkeypatch.setenv("VR_API_KEYS", ",".join([
        f"rel:{secrets_['rel']}:stream|release",
        f"ops:{secrets_['ops']}:stream|analyze|audit",
        f"wild:{secrets_['wild']}:*",
    ]))
    monkeypatch.setattr(app_module, "AUTH", Authenticator())
    return {n: _Hdr({"Authorization": f"Bearer {s}"}) for n, s in secrets_.items()}


def latch_it(client, pipe, sid: str, headers=None) -> None:
    pipe.cm_llr, pipe.asv_score = -8.0, 0.02
    hs = v2_handshake(session_id=sid, target={"mode": "explicit", "user_id": "target-a"})
    with client.websocket_connect("/ws/stream", headers=dict(headers or {})) as ws:
        ws.send_text(json.dumps(hs))
        ws.receive_json()
        assert first_verdict(ws)["policy"]["action"] == "BLOCK"


def url(sid: str) -> str:
    return f"/v1/sessions/{sid}/latch/release"


def test_release_refused_when_auth_disabled_unless_dev_flag(fake, monkeypatch) -> None:
    client = TestClient(app)
    latch_it(client, fake, "rel-noauth")
    monkeypatch.setattr(app_module, "AUTH", Authenticator(raw_keys="", require_auth=False))
    monkeypatch.delenv("VR_ALLOW_UNAUTHENTICATED_RELEASE", raising=False)
    assert client.post(url("rel-noauth"), json={"reason": "operator check"}).status_code == 403
    assert app_module.LATCHES.get("rel-noauth") is not None
    monkeypatch.setenv("VR_ALLOW_UNAUTHENTICATED_RELEASE", "1")
    r = client.post(url("rel-noauth"), json={"reason": "operator check"})
    assert r.status_code == 200 and r.json()["released_by"] == "dev-unauthenticated"


def test_release_needs_the_release_scope_and_a_reason(fake, keys) -> None:
    client = TestClient(app)
    latch_it(client, fake, "rel-scope", keys['rel'])
    body = {"reason": "caller verified by phone"}
    assert client.post(url("rel-scope"), json=body).status_code == 401                          # no key
    assert client.post(url("rel-scope"), json=body, headers=keys["ops"]).status_code == 403     # no release scope
    assert client.post(url("rel-scope"), json=body, headers=keys["wild"]).status_code == 403    # '*' is not enough
    assert client.post(url("rel-scope"), json={}, headers=keys["rel"]).status_code == 422       # reason required
    assert client.post(url("rel-scope"), json={"reason": "  "}, headers=keys["rel"]).status_code == 422
    assert client.post(url("rel-scope"), json={"reason": "x" * 501}, headers=keys["rel"]).status_code == 422
    assert app_module.LATCHES.get("rel-scope") is not None                                       # still latched
    assert client.post(url("rel-nothing-here"), json=body, headers=keys["rel"]).status_code == 404
    r = client.post(url("rel-scope"), json=body, headers=keys["rel"])
    assert r.status_code == 200 and r.json()["released_by"] == "rel"
    assert app_module.LATCHES.get("rel-scope") is None
    assert client.post(url("rel-scope"), json=body, headers=keys["rel"]).status_code == 404     # already clear


def test_release_is_audited_with_who_when_why_and_clears_only_that_id(fake, keys, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "AUDIT", AuditLog())          # fresh chain: the dev data/ chain is not ours
    client = TestClient(app)
    latch_it(client, fake, "rel-audit-a", keys['rel'])
    latch_it(client, fake, "rel-audit-b", keys['rel'])
    t0 = int(time.time() * 1000)
    r = client.post(url("rel-audit-a"), json={"reason": "customer re-verified in branch"}, headers=keys["rel"])
    assert r.status_code == 200
    ev = [e for e in app_module.AUDIT.tail(20) if e.tier == "LATCH_RELEASE"][-1]
    assert ev.session_id == "rel-audit-a" and ev.caller_id == "rel"
    assert ev.verdict["event"] == "latch_release" and ev.verdict["reason"] == "customer re-verified in branch"
    assert t0 - 1000 <= ev.verdict["released_at_ms"] <= int(time.time() * 1000) + 1000
    assert set(ev.verdict) == {"event", "released_by", "reason", "released_at_ms", "session_id"}   # no audio, no PII
    assert ev.receipt_hash == r.json()["audit_receipt"] and app_module.AUDIT.verify_chain()
    assert app_module.LATCHES.get("rel-audit-a") is None and app_module.LATCHES.get("rel-audit-b") is not None
    fake.cm_llr, fake.asv_score = 3.0, 0.9
    hs = v2_handshake(session_id="rel-audit-b", target={"mode": "explicit", "user_id": "target-a"})
    with client.websocket_connect("/ws/stream", headers=keys["rel"]) as ws:   # b is still BLOCK
        ws.send_text(json.dumps(hs))
        assert ws.receive_json()["policy"]["action"] == "BLOCK"
    secret_values = [h["Authorization"].split()[1] for h in keys.values()]
    assert not any(s in json.dumps(ev.to_public_dict()) for s in secret_values)    # credential never audited


def test_after_release_policy_state_and_verdict_say_latch_released(fake, keys) -> None:
    client = TestClient(app)
    latch_it(client, fake, "rel-visible", keys['rel'])
    fake.cm_llr, fake.asv_score = 3.0, 0.9
    hs = v2_handshake(session_id="rel-visible", target={"mode": "explicit", "user_id": "target-a"})
    with client.websocket_connect("/ws/stream", headers=keys["rel"]) as ws:
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        assert ack["latch"]["active"] is True
        # release while the call is live: same socket sees it on the next resync / verdict
        assert client.post(url("rel-visible"), json={"reason": "verified"}, headers=keys["rel"]).status_code == 200
        ws.send_text(json.dumps({"type": "resync"}))
        st = ws.receive_json()
        assert st["policy"]["latch"]["active"] is False and st["policy"]["action"] == "UNASSESSED"
        assert "latch_released" in st["policy"]["reasons"] and st["latch_restored"] is False
        assert st["policy"]["latch"]["resolution"] is None                  # schema r1 unchanged
        env = first_verdict(ws)
        assert env["policy"]["action"] == "ALLOW" and "latch_released" in env["policy"]["reasons"]
    with client.websocket_connect("/ws/stream", headers=keys["rel"]) as ws:   # a later reconnect also shows it
        ws.send_text(json.dumps(hs))
        ack = ws.receive_json()
        assert ack["latch"]["active"] is False and "latch_released" in ack["policy"]["reasons"]
        assert set(ack["latch"]) == {"active", "restored", "reason", "since_seq"}   # no new wire field


def test_released_call_can_latch_again(fake, keys) -> None:
    client = TestClient(app)
    latch_it(client, fake, "rel-again", keys['rel'])
    assert client.post(url("rel-again"), json={"reason": "verified"}, headers=keys["rel"]).status_code == 200
    latch_it(client, fake, "rel-again", keys['rel'])                                     # attacker returns
    assert app_module.LATCHES.get("rel-again") is not None


def test_release_survives_restart_in_the_store(tmp_path) -> None:
    path = tmp_path / "r.sqlite"
    reg = v2.LatchRegistry(store=SqliteLatchStore(path))
    reg.set_if_absent("x", "impostor", 2)
    reg.release("x", {"released_by": "rel", "reason": "ok", "released_at_ms": 5, "session_id": "x"})
    reg.set_if_absent("y", "impostor", 2)
    reg2 = v2.LatchRegistry(store=SqliteLatchStore(path))
    assert reg2.get("x") is None and reg2.get("y") is not None


def test_client_control_events_cannot_release(fake) -> None:
    client = TestClient(app)
    latch_it(client, fake, "rel-client")
    fake.cm_llr, fake.asv_score = 3.0, 0.9
    hs = v2_handshake(session_id="rel-client", target={"mode": "explicit", "user_id": "target-a"})
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(hs))
        ws.receive_json()
        for ev in ({"type": "latch_release", "session_id": "rel-client", "reason": "me"},
                   {"type": "release", "event_id": "c1", "epoch": 1, "reason": "operator"},
                   {"type": "evidence_reset", "event_id": "c2", "epoch": 1, "reason": "release"},
                   {"type": "resync", "release": True, "latch": {"active": False}}):
            ws.send_text(json.dumps(ev))
            try:
                ws.receive_json()
            except Exception:
                pass
        ws.send_text(json.dumps({"type": "resync"}))
        while True:
            m = ws.receive_json()
            if m.get("type") == "policy_state":
                break
        assert m["policy"]["action"] == "BLOCK" and m["policy"]["latch"]["active"] is True
        assert first_verdict(ws)["policy"]["action"] == "BLOCK"
    assert app_module.LATCHES.get("rel-client") is not None


def test_model_output_never_releases(fake) -> None:
    """Many clean ALLOW windows in a row do not clear a latch (only the release call does)."""
    client = TestClient(app)
    latch_it(client, fake, "rel-model")
    fake.cm_llr, fake.asv_score = 3.0, 0.99
    hs = v2_handshake(session_id="rel-model", target={"mode": "explicit", "user_id": "target-a"})
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(hs))
        ws.receive_json()
        for _ in range(3):
            env = first_verdict(ws)
            assert env["legacy"]["tier"] == "ALLOW" and env["policy"]["action"] == "BLOCK"
    assert app_module.LATCHES.get("rel-model") is not None
