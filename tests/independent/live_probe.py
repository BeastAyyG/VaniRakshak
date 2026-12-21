"""Independent black-box probe of a LOCAL VaniRakshak backend (agent H, issue #35).

Usage: python tests/independent/live_probe.py [host:port]   (default 127.0.0.1:8000)
Refuses non-loopback hosts. Prints one PASS/FAIL line per check, exits 1 on any FAIL.
Checks real HTTP health and WebSocket behaviour: JSON-first stream, binary-first
close 1003, non-object / bad-rate handshakes, and a healthy session afterwards.
"""
import asyncio
import os
import json
import struct
import sys
import urllib.request

import websockets

HP = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8000"
if HP.split(":")[0] not in ("127.0.0.1", "localhost"):
    sys.exit("refusing non-loopback target")
fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), "-", name, "|", detail, flush=True)
    if not ok:
        fails.append(name)


def pcm(n=16000):
    return struct.pack("<%dh" % n, *[((i * 37) % 2000) - 1000 for i in range(n)])


async def close_code(first, label):
    try:
        async with websockets.connect("ws://%s/ws/stream" % HP) as ws:
            await ws.send(first)
            try:
                await asyncio.wait_for(ws.recv(), 3)
            except websockets.ConnectionClosed:
                pass
            await asyncio.wait_for(ws.wait_closed(), 3)
            return ws.close_code
    except Exception as e:  # noqa: BLE001
        return "EXC:%r" % e


async def healthy_session():
    async with websockets.connect("ws://%s/ws/stream" % HP) as ws:
        await ws.send(json.dumps({"sample_rate": 16000, "session_id": "h-probe"}))
        ack = json.loads(await asyncio.wait_for(ws.recv(), 5))
        got = []
        for _ in range(6):
            await ws.send(pcm())
        for _ in range(3):
            try:
                got.append(json.loads(await asyncio.wait_for(ws.recv(), 5)))
            except asyncio.TimeoutError:
                break
        return ack, got


async def main():
    with urllib.request.urlopen("http://%s/v1/health" % HP, timeout=5) as r:
        body = json.loads(r.read())
        check("health 200", r.status == 200, json.dumps(body)[:200])
    ack, got = await healthy_session()
    check("JSON-first: session_ack", ack.get("type") == "session_ack" and ack.get("session_id") == "h-probe", str(ack))
    check("JSON-first: verdicts follow", any("tier" in g for g in got), "verdicts=%d" % len(got))
    c = await close_code(pcm(3200), "binary-first")
    check("binary-first closes 1003", c == 1003, "close_code=%s" % c)
    ack, got = await healthy_session()
    check("healthy session after binary-first", ack.get("type") == "session_ack" and any("tier" in g for g in got), "verdicts=%d" % len(got))
    c = await close_code("not json", "text-nonjson")
    check("non-JSON text first closes 1003", c == 1003, "close_code=%s" % c)
    for label, frame in (("JSON array handshake", "[]"), ("JSON scalar handshake", "123"),
                         ("sample_rate string", json.dumps({"sample_rate": "abc"})),
                         ("sample_rate 0", json.dumps({"sample_rate": 0}))):
        c = await close_code(frame, label)
        check("%s closed cleanly (1003/1007/1008, not 1011/abnormal)" % label, c in (1003, 1007, 1008), "close_code=%s" % c)
        ack, got = await healthy_session()
        check("healthy session after %s" % label, ack.get("type") == "session_ack", str(ack)[:80])


PROBE_TIMEOUT_S = float(os.environ.get("H_PROBE_TIMEOUT_S", "110"))
try:
    asyncio.run(asyncio.wait_for(main(), PROBE_TIMEOUT_S))
except asyncio.TimeoutError:
    print("FAIL - CLIENT TIMEOUT after %.0fs (client-side; check server liveness separately)" % PROBE_TIMEOUT_S, flush=True)
    sys.exit(2)
except (OSError, websockets.WebSocketException) as e:
    print("FAIL - CLIENT/CONNECTION ERROR %r" % (e,), flush=True)
    sys.exit(3)
sys.exit(1 if fails else 0)
