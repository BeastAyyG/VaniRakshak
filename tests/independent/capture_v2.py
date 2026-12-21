"""Capture real verdict-v2 payloads from a LOCAL backend for offline consumer checks (agent H, #35).

Usage: python tests/independent/capture_v2.py <host:port> <out.json>   (loopback only)
Writes {"ws": [messages...], "rest": {...}} using stub detectors' real output.
"""
import asyncio
import json
import os
import sys
import urllib.request
import uuid
import wave

import websockets

HP, OUT = sys.argv[1], sys.argv[2]
if HP.split(":")[0] not in ("127.0.0.1", "localhost"):
    sys.exit("refusing non-loopback target")
DEMO = os.environ.get("VR_DEMO_DIR", "data/demo")
TAG = uuid.uuid4().hex[:6]


def wav(name):
    with wave.open(os.path.join(DEMO, name), "rb") as w:
        return w.readframes(w.getnframes())


async def drain(ws, t=3):
    out = []
    while True:
        try:
            out.append(json.loads(await asyncio.wait_for(ws.recv(), t)))
        except (asyncio.TimeoutError, websockets.ConnectionClosed):
            return out


def hs(sid, **kw):
    d = {"session_id": sid, "sample_rate": 16000, "protocol": {"verdict_schema": 2}, "target": {"mode": "none"}}
    d.update(kw)
    return json.dumps(d)


async def session(sid, audio, **kw):
    msgs = []
    async with websockets.connect("ws://%s/ws/stream" % HP) as ws:
        await ws.send(hs(sid, **kw))
        msgs += await drain(ws, 1)
        for i in range(0, min(len(audio), 32000 * 12), 32000):
            await ws.send(audio[i:i + 32000])
        msgs += await drain(ws, 3)
        await ws.send(json.dumps({"type": "resync"}))
        msgs += await drain(ws, 1)
        ep = max([m.get("epoch", 1) for m in msgs if isinstance(m, dict)] or [1])
        await ws.send(json.dumps({"type": "evidence_reset", "event_id": "c1", "epoch": ep, "reason": "mute"}))
        msgs += await drain(ws, 1)
        await ws.send(json.dumps({"type": "evidence_reset", "event_id": "c2", "epoch": 99, "reason": "mute"}))
        msgs += await drain(ws, 1)
    return msgs


async def main():
    out = {"ws": [], "rest": {}}
    out["ws"] += await session("cap-gen-" + TAG, wav("demo_01_genuine.wav"))
    out["ws"] += await session("cap-imp-" + TAG, wav("demo_04_impostor.wav"),
                               target={"mode": "server_default_anchor"}, prior_fraud_score=1.0, transaction_value_inr=5000000)
    # reconnect same id -> restored latch ack
    async with websockets.connect("ws://%s/ws/stream" % HP) as ws:
        await ws.send(hs("cap-imp-" + TAG, target={"mode": "server_default_anchor"}))
        out["ws"] += await drain(ws, 1)
        await ws.send(json.dumps({"type": "resync"}))
        out["ws"] += await drain(ws, 1)
    # bad handshake error message
    async with websockets.connect("ws://%s/ws/stream" % HP) as ws:
        await ws.send(json.dumps({"sample_rate": 8000, "protocol": {"verdict_schema": 2}}))
        out["ws"] += await drain(ws, 1)
    # REST batch v2 (multipart built by hand; no extra deps)
    b = "----h" + TAG
    audio = open(os.path.join(DEMO, "demo_01_genuine.wav"), "rb").read()
    parts = []
    for k, v in (("verdict_schema", "2"), ("target_mode", "none"), ("caller_id", "+91-0000000000")):
        parts.append(('--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (b, k, v)).encode())
    parts.append(('--%s\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n' % b).encode() + audio + b"\r\n")
    parts.append(("--%s--\r\n" % b).encode())
    req = urllib.request.Request("http://%s/v1/analyze" % HP, data=b"".join(parts),
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b, "X-API-Key": "demo"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out["rest"] = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        out["rest_error"] = repr(e)
    json.dump(out, open(OUT, "w"))
    print("captured ws=%d rest_keys=%s err=%s" % (len(out["ws"]), sorted(out["rest"])[:6], out.get("rest_error")))


asyncio.run(main())
