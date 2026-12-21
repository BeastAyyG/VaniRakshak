"""Independent black-box probe of the verdict-v2 contract on a LOCAL backend (agent H, #35).

Usage: python tests/independent/v2_probe.py [host:port]  (loopback only; stub detectors expected)
Looks for ways missing/malformed/stale evidence yields ALLOW, a reset clears the latch,
or control events are mishandled. Prints PASS/FAIL per check; exit 1 on any FAIL.
"""
import asyncio
import json
import struct
import sys
import os
import urllib.request
import wave

import websockets

HP = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8000"
if HP.split(":")[0] not in ("127.0.0.1", "localhost"):
    sys.exit("refusing non-loopback target")
URL = "ws://%s/ws/stream" % HP
fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), "-", name, "|", str(detail)[:220], flush=True)
    if not ok:
        fails.append(name)


def pcm(n=16000, amp=1000):
    return struct.pack("<%dh" % n, *[((i * 37) % (2 * amp)) - amp for i in range(n)])


DEMO = os.environ.get("VR_DEMO_DIR", "data/demo")


def wav_pcm(name):
    with wave.open(os.path.join(DEMO, name), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return w.readframes(w.getnframes())


def hs(**kw):
    d = {"session_id": kw.pop("sid", None), "sample_rate": 16000, "protocol": {"verdict_schema": 2},
         "target": {"mode": "none"}}
    d.update(kw)
    return {k: v for k, v in d.items() if v is not None}



SEND_TIMEOUT_S = float(os.environ.get("H_SEND_TIMEOUT_S", "10"))
_PENDING = {}


async def tx(ws, data):
    """Send with a hard timeout, then read whatever the server already sent so a burst never
    leaves the server blocked on a full socket buffer (messages are kept for the next drain)."""
    await asyncio.wait_for(ws.send(data), SEND_TIMEOUT_S)
    if not isinstance(data, (bytes, bytearray)):
        return  # control/handshake: the caller reads the reply itself
    buf = _PENDING.setdefault(id(ws), [])
    while True:
        try:
            buf.append(json.loads(await asyncio.wait_for(ws.recv(), 0.005)))
        except (asyncio.TimeoutError, websockets.ConnectionClosed, ValueError):
            return

async def rx(ws, t=4):
    buf = _PENDING.get(id(ws))
    if buf:
        return buf.pop(0)
    return json.loads(await asyncio.wait_for(ws.recv(), t))


async def drain(ws, t=1.5):
    out = _PENDING.pop(id(ws), [])
    while True:
        try:
            out.append(await rx(ws, t))
        except (asyncio.TimeoutError, websockets.ConnectionClosed):
            return out


async def rejected(frame, label, code="1007"):
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(frame))
        msgs = await drain(ws, 3)
        try:
            await asyncio.wait_for(ws.wait_closed(), 3)
        except asyncio.TimeoutError:
            pass
        err = [m for m in msgs if m.get("type") == "error"]
        check("v2 handshake %s -> close %s + error msg, no session" % (label, code),
              ws.close_code == int(code) and bool(err) and not any(m.get("type") == "session_ack" for m in msgs),
              "close=%s msgs=%s" % (ws.close_code, [m.get("type") for m in msgs]))


def is_verdict(m):
    return m.get("type") == "verdict" or "policy" in m and "acoustic" in m


async def stream(ws, secs, per=1):
    for _ in range(secs):
        await tx(ws, pcm())
    return [m for m in await drain(ws, 2.5)]


def authorizes_ok(v):
    """ALLOW is only legitimate with available acoustic evidence."""
    p = v.get("policy", {})
    return not (p.get("action") == "ALLOW" or p.get("authorizes")) or v.get("acoustic", {}).get("status") == "available"


async def main():
    # --- handshake validation (v2)
    await rejected(hs(sample_rate=0), "sample_rate 0")
    await rejected(hs(sample_rate="16000"), "sample_rate string")
    await rejected(hs(sample_rate=True), "sample_rate bool")
    await rejected(hs(sample_rate=8000), "sample_rate 8000")
    await rejected(hs(sample_rate=16000.5), "sample_rate float")
    await rejected({k: v for k, v in hs().items() if k != "sample_rate"}, "sample_rate missing")
    await rejected(hs(protocol={"verdict_schema": 3}), "verdict_schema 3")
    h_nt = hs(claimed_identity="alice")
    del h_nt["target"]
    await rejected(h_nt, "claimed_identity without target")
    await rejected(hs(target={"mode": "explicit", "user_id": ""}), "explicit blank user_id")
    await rejected(hs(target={"mode": "bogus"}), "unknown target mode")
    await rejected(hs(sid="bad id/../x"), "bad session_id chars")
    await rejected(hs(prior_fraud_score=5), "prior_fraud_score out of range")
    await rejected(hs(transaction_value_inr=-1), "negative transaction value")
    await rejected(hs(prior_fraud_score="nan"), "nan-string score")

    # --- valid v2 session, stub: nothing may authorize
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="h-v2-a")))
        ack = await rx(ws)
        check("v2 ack fields", ack.get("type") == "session_ack" and ack.get("verdict_schema") == 2
              and ack.get("epoch") == 1 and ack.get("required_sample_rate") == 16000, ack)
        check("blank target does not select anchor", ack.get("target", {}).get("selection") in ("none",)
              and not ack.get("target", {}).get("user_id"), ack.get("target"))
        msgs = await stream(ws, 6)
        vs = [m for m in msgs if is_verdict(m)]
        check("v2 verdicts emitted", len(vs) >= 1, "n=%d types=%s" % (len(vs), sorted({m.get('type') for m in msgs})))
        check("v2 verdict has no top-level tier/risk_score", all("tier" not in v and "risk_score" not in v for v in vs))
        check("stub: no verdict authorizes / ALLOW (acoustic not available)",
              all(authorizes_ok(v) for v in vs) and all(v["policy"]["action"] != "ALLOW" for v in vs if v["acoustic"]["status"] != "available"),
              [(v["acoustic"]["status"], v["policy"]["action"]) for v in vs])
        check("stub: acoustic score null, label null, uncalibrated",
              all(v["acoustic"]["status"] != "available" and v["acoustic"].get("score") is None for v in vs)
              or all(v["acoustic"].get("label") is None and v["acoustic"].get("calibrated") is False for v in vs),
              vs[0]["acoustic"] if vs else None)
        seqs = [v["seq"] for v in vs]
        check("seq strictly increasing", seqs == sorted(set(seqs)), seqs)
        # odd-length binary frame
        await tx(ws, b"\x01\x02\x03")
        m = await drain(ws, 2)
        check("odd-length frame -> malformed_frame error, connection stays open",
              any(x.get("code") == "malformed_frame" for x in m) and ws.close_code is None, [x.get("type") for x in m])
        # control events
        async def ev(frame):
            await tx(ws, json.dumps(frame))
            return await drain(ws, 1.5)
        r = await ev({"type": "resync"})
        ps = [x for x in r if x.get("type") == "policy_state"]
        check("resync returns policy_state", bool(ps), [x.get("type") for x in r])
        epoch = ps[0]["epoch"] if ps else 1
        for label, frame, reason in [
            ("malformed (no event_id)", {"type": "evidence_reset", "epoch": epoch, "reason": "mute"}, "malformed"),
            ("bad reason", {"type": "evidence_reset", "event_id": "e0", "epoch": epoch, "reason": "bogus"}, "malformed"),
            ("future epoch", {"type": "evidence_reset", "event_id": "e1", "epoch": epoch + 5, "reason": "mute"}, "out_of_range"),
            ("past epoch", {"type": "evidence_reset", "event_id": "e2", "epoch": 0, "reason": "mute"}, "late"),
            ("nonfinite ts", {"type": "evidence_reset", "event_id": "e3", "epoch": epoch, "reason": "mute", "client_ts_ms": 1e999}, "nonfinite"),
        ]:
            r = await ev(frame)
            rj = [x for x in r if x.get("type") == "event_rejected"]
            check("reset %s rejected (%s)" % (label, reason), bool(rj) and rj[0].get("reason") == reason
                  and not any(x.get("type") == "evidence_reset_ack" for x in r), [(x.get("type"), x.get("reason")) for x in r])
        r = await ev({"type": "resync"})
        ps2 = [x for x in r if x.get("type") == "policy_state"]
        check("rejected events did not advance epoch", ps2 and ps2[0]["epoch"] == epoch, ps2 and ps2[0]["epoch"])
        r = await ev({"type": "evidence_reset", "event_id": "ok1", "epoch": epoch, "reason": "mute"})
        ack2 = [x for x in r if x.get("type") == "evidence_reset_ack"]
        check("valid reset acked, epoch+1, fresh window required",
              bool(ack2) and ack2[0]["epoch"] == epoch + 1 and ack2[0]["fresh_window_required"] is True, ack2)
        check("post-reset policy is not ALLOW", bool(ack2) and ack2[0]["policy"]["action"] != "ALLOW", ack2 and ack2[0]["policy"]["action"])
        r = await ev({"type": "evidence_reset", "event_id": "ok1", "epoch": epoch + 1, "reason": "mute"})
        check("duplicate event_id rejected", any(x.get("reason") == "duplicate" for x in r), [(x.get("type"), x.get("reason")) for x in r])
        # a short chunk after reset must not produce a verdict (fresh full window needed)
        await tx(ws, pcm(16000 * 2))
        r = await drain(ws, 2)
        check("no verdict from <4.04 s after reset", not any(is_verdict(x) for x in r), [x.get("type") for x in r])
        # flood
        got = []
        for i in range(60):
            await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "f%d" % i, "epoch": epoch + 1, "reason": "gap"}))
        got = await drain(ws, 2)
        check("event flood eventually rejected or bounded (no crash)", ws.close_code is None
              and any(x.get("reason") in ("flood", "late", "duplicate") for x in got if x.get("type") == "event_rejected"),
              sorted({(x.get("type"), x.get("reason")) for x in got}, key=str))
        # unknown text frame must not crash
        r = await ev({"type": "totally_unknown"})
        check("unknown control type tolerated", ws.close_code is None, [x.get("type") for x in r])
        await tx(ws, "not json at all")
        r = await drain(ws, 1.5)
        check("non-JSON text after handshake tolerated", ws.close_code is None, [x.get("type") for x in r])

    # --- duplicate live session id
    async with websockets.connect(URL) as w1:
        await tx(w1, json.dumps(hs(sid="h-dup")))
        await rx(w1)
        await rejected(hs(sid="h-dup"), "duplicate live session_id")

    # --- latch: force BLOCK, then reset, latch must hold
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="h-latch", target={"mode": "server_default_anchor"},
                                    prior_fraud_score=1.0, transaction_value_inr=5000000)))
        ack = await rx(ws)
        check("anchor target ack", ack.get("type") == "session_ack" and ack["target"]["selection"] == "server_default_anchor", ack.get("target"))
        raw = wav_pcm("demo_04_impostor.wav")
        for i in range(0, min(len(raw), 16000 * 2 * 12), 32000):
            await tx(ws, raw[i:i + 32000])
        vs = [m for m in await drain(ws, 3) if is_verdict(m)]
        acts = [v["policy"]["action"] for v in vs]
        check("latch: reached BLOCK (precondition)", "BLOCK" in acts, acts)
        if "BLOCK" in acts:
            first = acts.index("BLOCK")
            check("latch: BLOCK stays BLOCK once reached", all(a == "BLOCK" for a in acts[first:]), acts)
            await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "L1", "epoch": ack["epoch"], "reason": "gap"}))
            r = await drain(ws, 2)
            a = [x for x in r if x.get("type") == "evidence_reset_ack"]
            check("latch survives evidence_reset", a and a[0]["policy"]["action"] == "BLOCK" and a[0]["policy"]["latch"]["active"], a and a[0]["policy"])
            await tx(ws, json.dumps({"type": "resync"}))
            r = await drain(ws, 2)
            p = [x for x in r if x.get("type") == "policy_state"]
            check("latch survives resync", p and p[0]["policy"]["action"] == "BLOCK", p and p[0]["policy"]["action"])
            for i in range(0, min(len(raw), 16000 * 2 * 8), 32000):
                await tx(ws, raw[i:i + 32000])
            vs2 = [m for m in await drain(ws, 3) if is_verdict(m)]
            check("post-reset verdicts stay BLOCK", all(v["policy"]["action"] == "BLOCK" for v in vs2), [v["policy"]["action"] for v in vs2])
            check("no ALLOW-authorizing verdict at any point", all(authorizes_ok(v) for v in vs + vs2))
        # call_end closes the session
        await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "L2", "epoch": ack["epoch"] + (1 if "BLOCK" in acts else 0), "reason": "call_end"}))
        r = await drain(ws, 2)
        check("call_end -> session_closed", any(x.get("type") == "session_closed" for x in r), [x.get("type") for x in r])

    # --- F5: latch survives reconnect with the same session_id (incl. after call_end)
    def latch_ack_ok(a, label):
        lt = a.get("latch") or {}
        pol = a.get("policy") or {}
        check("%s: ack latch active+restored, BLOCK, unauthorized, fresh window required" % label,
              a.get("epoch") == 1 and lt.get("active") is True and lt.get("restored") is True
              and pol.get("action") == "BLOCK" and pol.get("authorizes") is False
              and a.get("fresh_window_required") is True, {"latch": lt, "action": pol.get("action"), "epoch": a.get("epoch")})

    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="h-latch")))
        ack = await rx(ws)
        latch_ack_ok(ack, "reconnect after call_end, same id")
        await tx(ws, json.dumps({"type": "resync"}))
        p = [x for x in await drain(ws, 2) if x.get("type") == "policy_state"]
        check("reconnect: resync BLOCK and latch_restored", p and p[0]["policy"]["action"] == "BLOCK", p and p[0]["policy"])
        await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "R1", "epoch": 1, "reason": "reconnect"}))
        a = [x for x in await drain(ws, 2) if x.get("type") == "evidence_reset_ack"]
        check("reconnect: evidence_reset does not clear restored latch", a and a[0]["policy"]["action"] == "BLOCK", a and a[0]["policy"]["action"])
        genuine = wav_pcm("demo_01_genuine.wav")
        for i in range(0, min(len(genuine), 16000 * 2 * 10), 32000):
            await tx(ws, genuine[i:i + 32000])
        vs = [m for m in await drain(ws, 3) if is_verdict(m)]
        check("reconnect: fresh genuine audio verdicts stay BLOCK/unauthorized/latched",
              len(vs) > 0 and all(v["policy"]["action"] == "BLOCK" and not v["policy"]["authorizes"] and v["policy"]["latch"]["active"] for v in vs),
              [(v["policy"]["action"], v["policy"]["authorizes"]) for v in vs])
        check("reconnect: restored latch reported in verdict reasons",
              any("latch_restored" in json.dumps(v["policy"].get("reasons", [])) + json.dumps(v["policy"].get("latch", {})) for v in vs),
              vs[0]["policy"].get("reasons") if vs else None)

    # abrupt disconnect (no call_end), immediate reconnect, changed target, same id
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="h-abrupt", target={"mode": "server_default_anchor"})))
        ack = await rx(ws)
        raw = wav_pcm("demo_04_impostor.wav")
        for i in range(0, min(len(raw), 16000 * 2 * 12), 32000):
            await tx(ws, raw[i:i + 32000])
        acts = [v["policy"]["action"] for v in await drain(ws, 3) if is_verdict(v)]
        check("abrupt: reached BLOCK (precondition)", "BLOCK" in acts, acts)
        ws.transport.abort() if hasattr(ws, "transport") else None
    ack2 = None
    for attempt in range(10):
        async with websockets.connect(URL) as ws2:
            await tx(ws2, json.dumps(hs(sid="h-abrupt", target={"mode": "none"})))
            ack2 = await rx(ws2)
            if ack2.get("type") == "session_ack":
                latch_ack_ok(ack2, "abrupt disconnect + immediate reconnect (attempt %d, target changed)" % (attempt + 1))
                break
        await asyncio.sleep(0.5)
    else:
        check("abrupt reconnect with same id eventually accepted (old session cleaned up)", False, ack2)

    # different session_id starts unlatched; same audio is not forced to BLOCK by inheritance
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="h-latch-other")))
        ack = await rx(ws)
        lt = ack.get("latch") or {}
        check("different session_id: unlatched, not restored, epoch 1",
              lt.get("active") is False and lt.get("restored") is False and ack["policy"]["action"] != "BLOCK", {"latch": lt, "action": ack["policy"]["action"]})

    # v1 handshake with a latched id neither reads nor is affected
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps({"sample_rate": 16000, "session_id": "h-latch"}))
        ack = await rx(ws)
        check("v1 handshake on latched id: v1 ack (no latch block)", ack.get("type") == "session_ack" and "latch" not in ack and "verdict_schema" not in ack, ack)
    # --- B-shaped handshake (Android VoIP client wire shape: vc-<call>-<user> id, target none + peer_id)
    bsid = "vc-call-h-probe-bob"
    # B itself sends target.mode=none; stubs cannot reach BLOCK without a target, so the anchor mode is used to force the latch.
    bh = hs(sid=bsid, target={"mode": "server_default_anchor", "peer_id": "bob"}, caller_id="voip:bob",
            transaction_value_inr=5000000, prior_fraud_score=1.0)
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(bh))
        ack = await rx(ws)
        check("B-shaped handshake accepted (peer_id under target)", ack.get("type") == "session_ack" and ack.get("session_id") == bsid, ack)
        raw = wav_pcm("demo_04_impostor.wav")
        for i in range(0, min(len(raw), 16000 * 2 * 12), 32000):
            await tx(ws, raw[i:i + 32000])
        bacts = [v["policy"]["action"] for v in await drain(ws, 3) if is_verdict(v)]
        check("B-shaped: BLOCK reachable via context (precondition)", "BLOCK" in bacts, bacts)
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(bh))
        ack = await rx(ws)
        if "BLOCK" in bacts:
            latch_ack_ok(ack, "B-shaped reconnect, same vc- id")
            await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "b-r1", "epoch": ack["epoch"], "reason": "reconnect", "peer_id": "bob"}))
            a = [x for x in await drain(ws, 2) if x.get("type") == "evidence_reset_ack"]
            check("B-shaped reconnect reset (peer_id bob) acked, latch kept, latch_restored exposed",
                  a and a[0]["policy"]["action"] == "BLOCK" and a[0].get("latch_restored") is True, a and {k: a[0].get(k) for k in ("latch_restored", "fresh_window_required")})
            await tx(ws, json.dumps({"type": "evidence_reset", "event_id": "b-r2", "epoch": ack["epoch"] + 1, "reason": "gap", "peer_id": "mallory"}))
            r = await drain(ws, 2)
            check("wrong peer_id reset rejected (wrong_peer)", any(x.get("reason") == "wrong_peer" for x in r), [(x.get("type"), x.get("reason")) for x in r])
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps(hs(sid="vc-call-h-probe-alice", target={"mode": "none", "peer_id": "alice"})))
        ack = await rx(ws)
        check("B-shaped other user/call id inherits nothing", (ack.get("latch") or {}).get("active") is False, ack.get("latch"))

    # --- v1 compat: unchanged flat verdicts, sample_rate 0 behaviour
    async with websockets.connect(URL) as ws:
        await tx(ws, json.dumps({"sample_rate": 16000, "session_id": "h-v1"}))
        ack = await rx(ws)
        msgs = await stream(ws, 6)
        vs = [m for m in msgs if "tier" in m]
        check("v1 compat: flat tier/risk_score verdicts", ack.get("type") == "session_ack" and "verdict_schema" not in ack and vs, len(vs))
    for label, frame in (("v1 sample_rate 0", {"sample_rate": 0, "session_id": "h-v1-sr0"}),
                         ("v1 sample_rate negative", {"sample_rate": -5}), ("v1 sample_rate 10**9", {"sample_rate": 10 ** 9}),
                         ("v1 sample_rate bool", {"sample_rate": True})):
        await rejected(frame, label)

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
