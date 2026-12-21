"""H-F6 regression: repeated BLOCK/latched sessions, abrupt (RST) disconnects
and stalled peers against ONE real server process. The process must stay
alive, keep accepting, and release stalled sessions (issue #28 / #35).

Every network operation has a hard timeout so a regression fails fast
instead of hanging the suite."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")

BACKEND = Path(__file__).resolve().parents[1]
DEMO = BACKEND.parent / "data" / "demo" / "demo_04_impostor.wav"
OP_TIMEOUT = 10.0


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tmp = tmp_path_factory.mktemp("liveness")
    env = dict(os.environ, VR_CM_BACKEND="stub", VR_ASV_BACKEND="stub", VR_ALERT_WEBHOOK_URL="", GROQ_API_KEY="",
               CUDA_VISIBLE_DEVICES="", VR_AUDIT_PATH=str(tmp / "audit.jsonl"), VR_WS_SEND_TIMEOUT_S="2",
               VR_WS_HANDSHAKE_TIMEOUT_S="2", PYTHONFAULTHANDLER="1")
    log = open(tmp / "server.log", "wb")
    proc = subprocess.Popen([sys.executable, "-X", "faulthandler", "run.py", "serve", "--host", "127.0.0.1",
                             "--port", str(port)], cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(base + "/v1/health", timeout=2)
            break
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(0.5)
    else:  # pragma: no cover
        proc.kill()
        pytest.fail("server did not start")
    if proc.poll() is not None:  # pragma: no cover
        pytest.fail(f"server exited at startup rc={proc.returncode}: {(tmp / 'server.log').read_text()[-2000:]}")
    yield {"proc": proc, "port": port, "base": base, "log": tmp / "server.log"}
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:  # pragma: no cover
        proc.kill()
    log.close()


def alive(server) -> None:
    assert server["proc"].poll() is None, (
        f"server exited rc={server['proc'].returncode}\n{server['log'].read_text(errors='replace')[-3000:]}")
    with urllib.request.urlopen(server["base"] + "/v1/health", timeout=5) as r:
        assert r.status == 200


def impostor_pcm() -> bytes:
    with wave.open(str(DEMO), "rb") as w:
        return w.readframes(w.getnframes())


def run(coro, total: float = 60.0):
    return asyncio.run(asyncio.wait_for(coro, total))


async def _block_then_abort(url: str, sid: str, pcm: bytes) -> str:
    ws = await asyncio.wait_for(websockets.connect(url, open_timeout=OP_TIMEOUT, close_timeout=2), OP_TIMEOUT)
    try:
        await asyncio.wait_for(ws.send(json.dumps({"session_id": sid, "sample_rate": 16000,
                                                   "protocol": {"verdict_schema": 2},
                                                   "target": {"mode": "server_default_anchor"},
                                                   "prior_fraud_score": 1.0,
                                                   "transaction_value_inr": 5000000})), OP_TIMEOUT)
        ack = json.loads(await asyncio.wait_for(ws.recv(), OP_TIMEOUT))
        assert ack["type"] == "session_ack", ack
        action = None
        for k in range(0, min(len(pcm), 32000 * 8), 32000):
            await asyncio.wait_for(ws.send(pcm[k:k + 32000]), OP_TIMEOUT)
        try:
            while action != "BLOCK":
                m = json.loads(await asyncio.wait_for(ws.recv(), 3))
                if m.get("type") == "verdict":
                    action = m["policy"]["action"]
        except asyncio.TimeoutError:
            pass
        for _ in range(3):  # keep the server busy writing, then reset the TCP connection
            await asyncio.wait_for(ws.send(pcm[:32000]), OP_TIMEOUT)
        return action or "none"
    finally:
        ws.transport.abort()


def test_repeated_latched_sessions_with_abrupt_disconnects_keep_server_alive(server) -> None:
    url = f"ws://127.0.0.1:{server['port']}/ws/stream"
    pcm = impostor_pcm()

    async def go():
        actions = []
        for i in range(40):
            actions.append(await _block_then_abort(url, f"live-{i % 5}", pcm))
            await asyncio.sleep(0.02)
        return actions

    actions = run(go(), total=240)
    assert actions.count("BLOCK") >= 35, actions          # the latched path was really exercised
    alive(server)
    # Same-id reconnect after an abrupt loss is accepted and still latched.
    async def reconnect():
        async with websockets.connect(url, open_timeout=OP_TIMEOUT, close_timeout=2) as ws:
            await asyncio.wait_for(ws.send(json.dumps({"session_id": "live-0", "sample_rate": 16000,
                                                       "protocol": {"verdict_schema": 2},
                                                       "target": {"mode": "none"}})), OP_TIMEOUT)
            for _ in range(20):
                ack = json.loads(await asyncio.wait_for(ws.recv(), OP_TIMEOUT))
                return ack
    ack = None
    for _ in range(10):
        ack = run(reconnect(), total=30)
        if ack.get("type") == "session_ack":
            break
        time.sleep(0.5)
    assert ack["type"] == "session_ack" and ack["latch"]["active"] is True and ack["policy"]["action"] == "BLOCK"
    alive(server)


def test_peer_that_never_sends_handshake_is_closed(server) -> None:
    url = f"ws://127.0.0.1:{server['port']}/ws/stream"

    async def go():
        async with websockets.connect(url, open_timeout=OP_TIMEOUT, close_timeout=2) as ws:
            try:
                await asyncio.wait_for(ws.recv(), 8)
            except websockets.ConnectionClosed as e:
                return e.rcvd.code if e.rcvd else None
        return "open"

    assert run(go(), total=20) == 1008
    alive(server)


def test_stalled_reader_is_released_and_session_id_reusable(server) -> None:
    """A client that keeps sending audio but never reads: server sends must time
    out, close the socket and free the session_id instead of pinning it."""
    port = server["port"]
    pcm = impostor_pcm()

    def raw_ws_client():
        import base64
        s = socket.create_connection(("127.0.0.1", port), timeout=OP_TIMEOUT)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall((f"GET /ws/stream HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                   f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += s.recv(1024)
        assert b" 101 " in buf.split(b"\r\n")[0]
        return s

    def frame(opcode: int, payload: bytes) -> bytes:
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + n.to_bytes(2, "big")
        else:
            head += bytes([0x80 | 127]) + n.to_bytes(8, "big")
        return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

    s = raw_ws_client()
    s.sendall(frame(1, json.dumps({"session_id": "stall-1", "sample_rate": 16000, "protocol": {"verdict_schema": 2},
                                   "target": {"mode": "none"}}).encode()))
    chunk = frame(2, pcm[:32000])
    closed = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        try:
            s.settimeout(2)
            s.sendall(chunk)
        except (ConnectionError, OSError, socket.timeout):
            closed = True
            break
    # Keep the stalled socket OPEN while reusing the id: only a server-side send
    # timeout can release the session now (closing would let the OS reset it).
    async def reuse():
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/stream", open_timeout=OP_TIMEOUT,
                                      close_timeout=2) as ws:
            await asyncio.wait_for(ws.send(json.dumps({"session_id": "stall-1", "sample_rate": 16000,
                                                       "protocol": {"verdict_schema": 2},
                                                       "target": {"mode": "none"}})), OP_TIMEOUT)
            return json.loads(await asyncio.wait_for(ws.recv(), OP_TIMEOUT))
    ack = None
    for _ in range(8):
        ack = run(reuse(), total=20)
        if ack.get("type") == "session_ack":
            break
        time.sleep(1)
    s.close()
    assert closed, "client never observed backpressure or close"
    assert ack and ack.get("type") == "session_ack", (closed, ack)
    alive(server)
