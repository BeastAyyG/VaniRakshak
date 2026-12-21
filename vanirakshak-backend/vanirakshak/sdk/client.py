"""Python SDK for the VaniRakshak API.

Target: 5 lines to get going (see ``examples/sdk_demo.py``).

Verdict contract: the SDK speaks verdict-v2 (``docs/PROTOCOL.md`` section 10)
and falls back to the legacy flat verdict when the server does not. A legacy
verdict never carries acoustic evidence; :attr:`Verdict.acoustic` then reports
``status == "unavailable"`` with reason ``legacy_only_evidence`` and
:meth:`Verdict.authorized` is always False.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from .. import verdict_v2 as _v2

LEGACY_ONLY = "legacy_only_evidence"


class HandshakeRejected(RuntimeError):
    """The server refused the v2 handshake (``error`` message with a code)."""

    def __init__(self, message: dict) -> None:
        self.code = str(message.get("code", "invalid_handshake"))
        self.field = message.get("field")
        self.detail = message.get("detail")
        self.message = message
        super().__init__(f"{self.code}: {self.field}: {self.detail}")


def _legacy_acoustic() -> dict:
    return _v2.acoustic_unavailable(LEGACY_ONLY)


def _legacy_identity() -> dict:
    return {"status": "unavailable", "similarity": None, "reason": LEGACY_ONLY + "_no_target_provenance",
            "target": {"selection": "legacy_fallback", "user_id": None, "peer_id": None, "peer_verified": False}}


@dataclass
class Verdict:
    """One scored window.

    Legacy fields (``risk``, ``tier``, ``p_spoof``, ...) keep their legacy
    meaning: ``p_spoof`` is the fused posterior, NOT an acoustic score, and
    ``tier`` is the fused tier. Use :attr:`acoustic`, :attr:`identity` and
    :attr:`policy` for the separated v2 evidence.
    """

    risk: float
    tier: str
    p_spoof: float
    receipt_hash: str
    trigger_challenge: bool
    interlock_active: bool
    metrics: dict
    challenge: Optional[dict] = None
    schema_version: int = 1
    envelope: Optional[dict] = None
    parse_error: Optional[str] = None

    # -- legacy helpers ---------------------------------------------------
    @property
    def is_blocked(self) -> bool:
        return self.action == "BLOCK"

    @property
    def is_suspicious(self) -> bool:
        return self.action == "CHALLENGE"

    @property
    def reason(self) -> str:
        if self.challenge:
            return f"Challenge issued: {self.challenge['phrase']}"
        if self.is_blocked:
            m = self.metrics
            return (
                f"BLOCKED: cm_score={m.get('cm_score')} "
                f"asv={m.get('asv_consistency')} "
                f"chan_anom={m.get('channel_anomaly')} "
                f"prosody={m.get('prosody_unnatural')}"
            )
        return f"{self.tier}: risk={self.risk}"

    # -- v2 views ---------------------------------------------------------
    @property
    def acoustic(self) -> dict:
        """Audio-only evidence; ``status == "unavailable"`` for legacy servers."""
        if self.envelope is not None:
            return self.envelope["acoustic"]
        return _legacy_acoustic()

    @property
    def identity(self) -> dict:
        if self.envelope is not None:
            return self.envelope["identity"]
        return _legacy_identity()

    @property
    def policy(self) -> dict:
        if self.envelope is not None:
            p = self.envelope.get("policy") if isinstance(self.envelope, dict) else None
            return p if isinstance(p, dict) else {}
        # Legacy flat verdict: it carries no acoustic evidence, so ALLOW is
        # never exposed as an action (diagnostics stay in ``tier``/``risk``).
        tier = self.tier if isinstance(self.tier, str) else None
        return {"action": tier if tier in ("CHALLENGE", "BLOCK") else "UNASSESSED",
                "authorizes": False, "interlock_active": self.interlock_active is True, "basis": "legacy_tier"}

    @property
    def action(self) -> str:
        if self.parse_error:
            return "UNASSESSED"
        p = self.policy
        a = p.get("action")
        if not isinstance(a, str) or a not in _v2.ACTIONS:
            a = "UNASSESSED"
        latch = p.get("latch")
        latched = not (isinstance(latch, dict) and latch.get("active") is False)  # unknown counts as latched
        if self.envelope is None:
            latched = False
        if self.interlock_active is not False or (self.envelope is not None and latched):
            return "BLOCK"
        return a

    def is_expired(self, now_ms: Optional[int] = None) -> bool:
        """True once a live verdict is past ``freshness.expires_at_ms``. Legacy,
        malformed, non-numeric or non-finite expiry is treated as expired; only
        a ``batch`` verdict may have a null expiry. Never raises."""
        if not isinstance(self.envelope, dict):
            return True
        fr = self.envelope.get("freshness")
        if not isinstance(fr, dict):
            return True
        exp = fr.get("expires_at_ms")
        if exp is None:  # batch verdicts do not expire
            return fr.get("mode") != "batch"
        if not _real_number(exp):
            return True
        now = time.time() * 1000 if now_ms is None else now_ms
        if not _real_number(now):
            return True
        return float(now) >= float(exp)

    def authorized(self, now_ms: Optional[int] = None) -> bool:
        """Fail-closed: True only for a fresh v2 verdict whose policy action is
        ALLOW, acoustic status is ``available`` and no latch/interlock is
        active. Every field is type-checked here, independently of
        :func:`parse_verdict`; legacy, malformed, expired or missing evidence
        is never authorized. Never raises."""
        try:
            env = self.envelope
            if not isinstance(env, dict) or self.parse_error or self.schema_version != 2:
                return False
            p, ac = env.get("policy"), env.get("acoustic")
            if not isinstance(p, dict) or not isinstance(ac, dict):
                return False
            latch = p.get("latch")
            return bool(
                p.get("action") == "ALLOW" and p.get("authorizes") is True
                and ac.get("status") == "available"
                and isinstance(latch, dict) and latch.get("active") is False
                and p.get("interlock_active") is False and self.interlock_active is False
                and not self.is_expired(now_ms))
        except Exception:  # noqa: BLE001 - malformed input must never authorize or raise
            return False


def _real_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _failed_closed(reason: str) -> Verdict:
    return Verdict(risk=0.0, tier="UNASSESSED", p_spoof=0.0, receipt_hash="", trigger_challenge=False,
                   interlock_active=False, metrics={}, parse_error=reason)


def parse_verdict(d: Any) -> Optional[Verdict]:
    """Parse one server message. ``None`` for non-verdict messages (acks,
    control replies). A malformed verdict fails closed (UNASSESSED); a missing
    ``tier`` is never defaulted to ALLOW."""
    if not isinstance(d, dict):
        return None
    mtype = d.get("type")
    if mtype is not None and mtype != "verdict":
        return None
    if d.get("schema_version") == 2:
        try:
            # Only the revision this SDK implements may authorize anything.
            rev = d["contract_revision"]
            if not isinstance(rev, str) or rev != _v2.CONTRACT_REVISION:
                raise ValueError("contract_revision")
            legacy = d["legacy"]
            for k in ("acoustic", "identity", "policy", "freshness"):
                if not isinstance(d[k], dict):
                    raise TypeError(k)
            if d["policy"]["action"] not in _v2.ACTIONS or d["acoustic"]["status"] not in _v2.ACOUSTIC_STATUSES:
                raise ValueError("unknown enum")
            # Interlock and latch state must be affirmatively present and
            # well-typed; absence is never read as "inactive".
            pol = d["policy"]
            if not isinstance(pol["interlock_active"], bool):
                raise TypeError("interlock_active")
            if not isinstance(pol["latch"], dict) or not isinstance(pol["latch"]["active"], bool):
                raise TypeError("latch")
            return Verdict(
                risk=float(legacy["risk_score"]), tier=str(legacy["tier"]), p_spoof=float(legacy["p_spoof"]),
                receipt_hash=str(d.get("receipt_hash", "")),
                trigger_challenge=d.get("challenge") is not None,
                interlock_active=pol["interlock_active"],
                metrics=dict(legacy.get("metrics") or {}), challenge=d.get("challenge"),
                schema_version=2, envelope=d,
            )
        except (KeyError, TypeError, ValueError) as e:
            return _failed_closed(f"malformed_v2_verdict:{type(e).__name__}")
    if "tier" not in d or "risk_score" not in d:
        return None  # not a verdict (legacy ack / session_closed): skip by shape
    return Verdict(
        risk=d.get("risk_score", 0.0),
        tier=d["tier"],
        p_spoof=d.get("p_spoof", 0.0),
        receipt_hash=d.get("receipt_hash", ""),
        trigger_challenge=d.get("trigger_challenge", False),
        interlock_active=d.get("interlock_active", False),
        metrics=d.get("metrics", {}),
        challenge=d.get("challenge"),
    )


def verdict_from_analyze(body: dict) -> Verdict:
    """Build a :class:`Verdict` from a ``/v1/analyze`` JSON body. A legacy-only
    body (server without verdict-v2) yields a verdict whose acoustic
    assessment is unavailable."""
    env = body.get("verdict_v2")
    if isinstance(env, dict):
        v = parse_verdict(env)
        if v is not None:
            return v
    return Verdict(
        risk=float(body.get("calibrated_risk", body.get("overall_risk_score", 0.0)) or 0.0),
        tier=str(body.get("tier") or "UNASSESSED"), p_spoof=float(body.get("p_spoof", 0.0) or 0.0),
        receipt_hash=str(body.get("receipt_hash") or (body.get("dpdp_compliance") or {}).get("receipt_sha256", "")),
        trigger_challenge=False, interlock_active=False, metrics=dict(body.get("breakdown") or {}),
    )


class VaniRakshakClient:
    """Synchronous HTTP client + WebSocket streaming helper.

    Usage::

        from vanirakshak.sdk import VaniRakshakClient
        c = VaniRakshakClient(host="http://localhost:8000")
        c.enroll("ayush", "consent.wav")
        for v in c.stream_chunk(...): ...
    """

    def __init__(self, host: str = "http://localhost:8000", api_key: str = "demo") -> None:
        self.host = host.rstrip("/")
        self.api_key = api_key
        self._http = httpx.Client(base_url=self.host, timeout=30.0)

    def health(self) -> dict:
        return self._http.get("/v1/health").json()

    def enroll(self, user_id: str, audio_path: str) -> dict:
        with open(audio_path, "rb") as f:
            r = self._http.post(
                "/v1/enroll",
                data={"user_id": user_id},
                files={"audio": (audio_path, f, "audio/wav")},
            )
        r.raise_for_status()
        return r.json()

    def analyze(self, audio_path: str, caller_id: str = "+91-0000000000", claimed_identity: str = "") -> dict:
        """Legacy call; response shape unchanged. See :meth:`analyze_verdict`."""
        with open(audio_path, "rb") as f:
            r = self._http.post(
                "/v1/analyze",
                data={"caller_id": caller_id, "claimed_identity": claimed_identity},
                files={"audio": (audio_path, f, "audio/wav")},
            )
        r.raise_for_status()
        return r.json()

    def analyze_verdict(self, audio_path: str, caller_id: str = "+91-0000000000",
                        target_user_id: str = "", server_default_anchor: bool = False) -> Verdict:
        """verdict-v2 analysis. No ``target_user_id`` and no
        ``server_default_anchor`` means NO target (identity ``no_target``); a
        blank claim never resolves to the loaded anchor. Against a server
        without verdict-v2 the result's acoustic assessment is unavailable."""
        data: Dict[str, Any] = {"caller_id": caller_id, "verdict_schema": "2"}
        if server_default_anchor:
            data["target_mode"] = "server_default_anchor"
        elif target_user_id:
            data.update({"target_mode": "explicit", "target_user_id": target_user_id})
        else:
            data["target_mode"] = "none"
        with open(audio_path, "rb") as f:
            r = self._http.post("/v1/analyze", data=data, files={"audio": (audio_path, f, "audio/wav")})
        r.raise_for_status()
        return verdict_from_analyze(r.json())

    def tail_audit(self, n: int = 50) -> dict:
        return self._http.get("/v1/audit", params={"n": n}).json()

    def stream(
        self,
        caller_id: str = "+91-0000000000",
        claimed_user: str = "",
        sample_rate: int = 16000,
        transaction_value_inr: float = 0.0,
        target: Optional[dict] = None,
        verdict_schema: int = 2,
        session_id: Optional[str] = None,
    ) -> "StreamClient":
        return StreamClient(
            host=self.host,
            caller_id=caller_id,
            claimed_user=claimed_user,
            sample_rate=sample_rate,
            transaction_value_inr=transaction_value_inr,
            target=target,
            verdict_schema=verdict_schema,
            session_id=session_id,
        )


class StreamClient:
    """Sync WebSocket stream to ``/v1/stream``.

    Uses ``websockets.sync.client``. If the lib is missing we surface
    a clear error on first use.

    ``verdict_schema=2`` (default) asks for the v2 envelope. A server that
    does not know v2 answers with the legacy ack and flat verdicts; the SDK
    detects that from the ack (:attr:`negotiated_schema` == 1) and then
    reports acoustic assessment as unavailable. ``target`` selects the profile
    explicitly (``{"mode": "explicit", "user_id": ...}``, ``{"mode": "none"}``
    or ``{"mode": "server_default_anchor"}``); without it a non-blank
    ``claimed_user`` is sent as an explicit target and a blank one as
    ``none``. Note a legacy server resolves a blank claim to its loaded
    anchor on its own; the SDK cannot prevent that and marks such identity
    as unavailable.

    ``session_id`` identifies the CALL. Reuse the same value for every
    reconnect within one call: an active BLOCK latch is restored from it (see
    :attr:`latch`). Generate a new one only for a new call. Omitted, a fresh id
    is generated per StreamClient.
    """

    def __init__(self, host: str, caller_id: str, claimed_user: str, sample_rate: int,
                 transaction_value_inr: float, target: Optional[dict] = None, verdict_schema: int = 2,
                 session_id: Optional[str] = None) -> None:
        self._ws_url = host.replace("http://", "ws://").replace("https://", "wss://") + "/v1/stream"
        self._schema = verdict_schema
        self._handshake: Dict[str, Any] = {
            "session_id": session_id or ("sdk-stream" if verdict_schema == 1 else f"sdk-{uuid.uuid4().hex[:12]}"),
            "caller_id": caller_id,
            "claimed_identity": claimed_user if verdict_schema == 1 else "",
            "sample_rate": sample_rate,
            "transaction_value_inr": transaction_value_inr,
        }
        if verdict_schema != 1:
            self._handshake["protocol"] = {"verdict_schema": verdict_schema}
            self._handshake["target"] = target or (
                {"mode": "explicit", "user_id": claimed_user} if claimed_user else {"mode": "none"})
            # Old servers read claimed_identity and would fall back to their
            # anchor when it is blank; they cannot be told otherwise.
        self._ws = None
        self.negotiated_schema = 1
        self.session_id: Optional[str] = None
        self.epoch = 1
        self.ack: Optional[dict] = None
        self.latch: Optional[dict] = None  # latch state from the ack (v2 servers)
        self.closed_reason: Optional[str] = None
        self.last_control: Optional[dict] = None

    def __enter__(self) -> "StreamClient":
        try:
            from websockets.sync.client import connect  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "WebSocket streaming requires the `websockets` package. "
                "Install with: pip install websockets"
            ) from e
        self._ws = connect(self._ws_url, max_size=2 ** 22)
        self._ws.send(json.dumps(self._handshake))
        self._read_ack()
        return self

    def _read_ack(self) -> None:
        raw = self._ws.recv(timeout=5.0)
        ack = json.loads(raw)
        if isinstance(ack, dict) and ack.get("type") == "error":
            raise HandshakeRejected(ack)
        if not isinstance(ack, dict) or ack.get("type") != "session_ack":
            raise RuntimeError("expected session_ack as the first server message")
        self.ack = ack
        self.session_id = ack.get("session_id")
        self.negotiated_schema = 2 if ack.get("verdict_schema") == 2 else 1
        self.epoch = int(ack.get("epoch", 1))
        self.latch = ack.get("latch") if isinstance(ack.get("latch"), dict) else None

    def __exit__(self, *exc) -> None:
        if self._ws is not None:
            self._ws.close()

    def _need_ws(self):
        if self._ws is None:
            raise RuntimeError("use `with client.stream(...) as s:` first")
        return self._ws

    def _next_verdict(self, timeout: float) -> Optional[Verdict]:
        ws = self._need_ws()
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            try:
                raw = ws.recv(timeout=left)
            except Exception:
                return None
            try:
                d = json.loads(raw)
            except Exception:
                return _failed_closed("non_json_message")
            if isinstance(d, dict) and d.get("type") in ("session_closed", "error", "event_rejected",
                                                         "policy_state", "evidence_reset_ack"):
                self.last_control = d
                if d.get("type") == "session_closed":
                    self.closed_reason = str(d.get("reason", "closed"))
                    return None
                if "epoch" in d:
                    self.epoch = int(d["epoch"])
                continue
            v = parse_verdict(d)
            if v is not None:
                if v.envelope is not None:
                    self.epoch = int(v.envelope.get("epoch", self.epoch))
                return v

    def send_chunk(self, pcm_int16_bytes: bytes) -> Optional[Verdict]:
        """Send PCM and return the next verdict, or ``None`` if none arrived
        in time. ``None`` (timeout, disconnect, closed session) never means
        ALLOW: callers must not authorize on it."""
        self._need_ws().send(pcm_int16_bytes)
        return self._next_verdict(5.0)

    def reset_evidence(self, reason: str) -> Optional[dict]:
        """Tell the server current evidence is invalid (mute, gap, loss,
        replacement, reconnect, call_end). v2 only. Returns the server reply."""
        if self.negotiated_schema != 2:
            raise RuntimeError("evidence_reset requires a verdict-v2 server")
        self._need_ws().send(json.dumps({"type": "evidence_reset", "event_id": f"ev-{uuid.uuid4().hex[:12]}",
                                         "epoch": self.epoch, "reason": reason,
                                         "client_ts_ms": int(time.time() * 1000)}))
        return self._await_control(("evidence_reset_ack", "event_rejected", "session_closed"))

    def resync(self) -> Optional[dict]:
        """Ask the server for its authoritative policy state. v2 only."""
        if self.negotiated_schema != 2:
            raise RuntimeError("resync requires a verdict-v2 server")
        self._need_ws().send(json.dumps({"type": "resync"}))
        return self._await_control(("policy_state",))

    def _await_control(self, types: tuple) -> Optional[dict]:
        ws = self._need_ws()
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            try:
                d = json.loads(ws.recv(timeout=max(0.05, end - time.monotonic())))
            except Exception:
                return None
            if isinstance(d, dict) and d.get("type") in types:
                self.last_control = d
                if "epoch" in d:
                    self.epoch = int(d["epoch"])
                if d.get("type") == "session_closed":
                    self.closed_reason = str(d.get("reason", "closed"))
                return d
        return None
