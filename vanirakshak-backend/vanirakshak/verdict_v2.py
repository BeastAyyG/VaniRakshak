"""Versioned verdict contract, revision ``verdict-v2.r1`` (issue #28).

Separates three things the legacy flat verdict fused into one number:

* ``acoustic``  - evidence about the audio only (no identity, no context);
* ``identity``  - speaker similarity against an explicitly selected target;
* ``policy``    - the server's action, derived from both plus server rules.

Everything here is a pure function of its inputs so the canonical A01-A10
fixtures (``docs/contracts/verdict-v2/fixtures``) can be regenerated and
checked without a model, a socket, or a clock.

Calibration status: every threshold in :data:`PROVISIONAL` is a placeholder
awaiting dev-set evidence. None of them is copied from the legacy fused
0-100 scale. The acoustic score is a logistic squash of the countermeasure
LLR and is *not* a calibrated probability; the envelope says so.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CONTRACT_REVISION = "verdict-v2.r1"
SCHEMA_VERSION = 2
SUPPORTED_SCHEMAS = (1, 2)
REQUIRED_SAMPLE_RATE = 16000

ACTIONS = ("ALLOW", "UNASSESSED", "CHALLENGE", "BLOCK")
_SEVERITY = {a: i for i, a in enumerate(ACTIONS)}

ACOUSTIC_STATUSES = ("available", "unavailable", "simulated")
IDENTITY_STATUSES = (
    "matched", "mismatched", "inconclusive", "unenrolled", "unavailable", "simulated", "no_target",
)
TARGET_SELECTIONS = ("explicit", "server_default_anchor", "legacy_fallback", "none")

# Provisional, uncalibrated. Reported in every envelope so no client has to
# hardcode them. Replace only with values chosen on dev data.
PROVISIONAL: Dict[str, Any] = {
    "provisional": True,
    "min_rms_dbfs": -60.0,          # below this the window is silence (matches detectors/voice.py floor)
    "min_speech_ratio": 0.15,       # detectors/voice.py is_voiced boundary
    "min_speech_seconds": 1.0,      # too little speech for a stable CM score
    "min_snr_db": 5.0,              # poor-audio gate
    "identity_match_above": 0.5,    # similarity strictly above -> matched (tie -> inconclusive)
    "identity_mismatch_below": 0.10,  # reuses VR_IMPOSTOR_BLOCK_BELOW semantics; tie -> inconclusive
    "verdict_ttl_ms": 3000,         # 3 hops at 1.0 s; live sessions only
    # Optional policy floor: acoustic score at/above this forces at least CHALLENGE
    # regardless of identity. None (disabled) until a boundary is approved on dev
    # data; VR_V2_ACOUSTIC_CHALLENGE_AT may set it for evaluation.
    "acoustic_challenge_at": None,
}

_ID_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,64}$")
RESET_REASONS = ("mute", "gap", "loss", "replacement", "reconnect", "call_end")


def finite(x: Any) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _num(x: Any, nd: int = 4) -> Optional[float]:
    return round(float(x), nd) if finite(x) else None


# --------------------------------------------------------------------------
# Handshake / target selection
# --------------------------------------------------------------------------

class HandshakeError(ValueError):
    """Invalid v2 handshake. ``code`` is machine-readable, ``field`` names the key."""

    def __init__(self, code: str, field_name: str, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.code = code
        self.field = field_name
        self.detail = detail
        self.extra = extra

    def to_message(self) -> dict:
        return {"type": "error", "code": self.code, "field": self.field,
                "detail": self.detail, "contract_revision": CONTRACT_REVISION, **self.extra}


@dataclass(frozen=True)
class TargetSelection:
    selection: str = "none"      # one of TARGET_SELECTIONS
    user_id: str = ""            # resolved profile id, "" when selection == "none"
    peer_id: Optional[str] = None

    @property
    def claimed_identity(self) -> str:
        return self.user_id

    def to_dict(self) -> dict:
        return {
            "selection": self.selection,
            "user_id": self.user_id or None,
            "peer_id": self.peer_id,
            # Nothing in this slice binds the streamed audio to a peer or a
            # profile; the claim is the client's (or the server default's).
            "peer_verified": False,
        }


def legacy_target(claimed: str, *, resolved: str) -> TargetSelection:
    """Target for a schema-1 session. ``resolved`` is the post-fallback id."""
    if not resolved:
        return TargetSelection("none", "")
    return TargetSelection("explicit" if claimed else "legacy_fallback", resolved)


def parse_target(raw: Any, *, anchor_user_id: Optional[str], claimed_legacy: str = "") -> TargetSelection:
    """Resolve the v2 handshake ``target``.

    * absent / ``{"mode": "none"}``  -> no target; identity is ``no_target``.
    * ``{"mode": "explicit", "user_id": "x"}`` -> that profile; blank is rejected.
    * ``{"mode": "server_default_anchor"}`` -> the loaded anchor, labelled as
      such; rejected when no anchor is loaded.

    A blank ``claimed_identity`` in a v2 handshake never selects the anchor.
    """
    if raw is None:
        if claimed_legacy:
            raise HandshakeError("invalid_handshake", "target",
                                 "v2 handshakes select the target via 'target', not claimed_identity")
        return TargetSelection("none")
    if not isinstance(raw, dict):
        raise HandshakeError("invalid_handshake", "target", "target must be an object")
    mode = raw.get("mode")
    peer = raw.get("peer_id")
    if peer is not None and (not isinstance(peer, str) or not _ID_RE.match(peer)):
        raise HandshakeError("invalid_handshake", "target.peer_id", "peer_id must match [A-Za-z0-9._:-]{1,64}")
    if mode == "none":
        return TargetSelection("none", "", peer)
    if mode == "explicit":
        uid = raw.get("user_id")
        if not isinstance(uid, str) or not uid.strip():
            raise HandshakeError("invalid_handshake", "target.user_id",
                                 "explicit target requires a non-blank user_id")
        if len(uid) > 128:
            raise HandshakeError("invalid_handshake", "target.user_id", "user_id too long")
        return TargetSelection("explicit", uid.strip(), peer)
    if mode == "server_default_anchor":
        if not anchor_user_id:
            raise HandshakeError("target_unavailable", "target.mode", "no default anchor is loaded on this server")
        return TargetSelection("server_default_anchor", str(anchor_user_id), peer)
    raise HandshakeError("invalid_handshake", "target.mode",
                         "mode must be one of explicit, none, server_default_anchor")


def _bounded_str(h: Mapping[str, Any], key: str, default: str = "", limit: int = 128) -> str:
    v = h.get(key, default)
    if not isinstance(v, str) or len(v) > limit:
        raise HandshakeError("invalid_handshake", key, f"{key} must be a string of at most {limit} chars")
    return v


def _bounded_num(h: Mapping[str, Any], key: str, lo: float, hi: float, default: float = 0.0) -> float:
    v = h.get(key, default)
    if not finite(v) or not (lo <= float(v) <= hi):
        raise HandshakeError("invalid_handshake", key, f"{key} must be a finite number in [{lo}, {hi}]")
    return float(v)


@dataclass(frozen=True)
class Handshake:
    schema_version: int
    session_id: Optional[str]
    sample_rate: int
    caller_id: str
    target: TargetSelection
    transaction_value_inr: float
    origin_country: str
    prior_fraud_score: float


def negotiated_schema(handshake: Mapping[str, Any]) -> int:
    """1 when the client did not ask for v2 (legacy behaviour, unchanged)."""
    proto = handshake.get("protocol")
    if proto is None:
        return 1
    if not isinstance(proto, dict):
        raise HandshakeError("invalid_handshake", "protocol", "protocol must be an object")
    ver = proto.get("verdict_schema", 1)
    if isinstance(ver, bool) or not isinstance(ver, int) or ver not in SUPPORTED_SCHEMAS:
        raise HandshakeError("unsupported_schema", "protocol.verdict_schema",
                             "unsupported verdict_schema", supported=list(SUPPORTED_SCHEMAS))
    return ver


def parse_handshake_v2(h: Mapping[str, Any], *, anchor_user_id: Optional[str],
                       live_session_ids: Iterable[str] = ()) -> Handshake:
    """Strict v2 handshake. Raises :class:`HandshakeError`; never defaults the
    sample rate and never falls back to the loaded anchor."""
    sr = h.get("sample_rate")
    if "sample_rate" not in h:
        raise HandshakeError("invalid_handshake", "sample_rate", "sample_rate is required",
                             required_sample_rate=REQUIRED_SAMPLE_RATE)
    if isinstance(sr, bool) or not isinstance(sr, int):
        raise HandshakeError("invalid_handshake", "sample_rate", "sample_rate must be an integer",
                             required_sample_rate=REQUIRED_SAMPLE_RATE)
    if sr != REQUIRED_SAMPLE_RATE:
        raise HandshakeError("sample_rate_unsupported", "sample_rate",
                             f"v2 requires {REQUIRED_SAMPLE_RATE} Hz mono PCM; resample in the client",
                             required_sample_rate=REQUIRED_SAMPLE_RATE)
    sid = h.get("session_id")
    if sid is not None:
        if not isinstance(sid, str) or not _ID_RE.match(sid):
            raise HandshakeError("invalid_handshake", "session_id", "session_id must match [A-Za-z0-9._:-]{1,64}")
        if sid in set(live_session_ids):
            raise HandshakeError("session_id_in_use", "session_id", "a live session already uses this session_id")
    return Handshake(
        schema_version=SCHEMA_VERSION,
        session_id=sid,
        sample_rate=sr,
        caller_id=_bounded_str(h, "caller_id"),
        target=parse_target(h.get("target"), anchor_user_id=anchor_user_id,
                            claimed_legacy=_bounded_str(h, "claimed_identity")),
        transaction_value_inr=_bounded_num(h, "transaction_value_inr", 0.0, 1e12),
        origin_country=_bounded_str(h, "origin_country", "IN", 8),
        prior_fraud_score=_bounded_num(h, "prior_fraud_score", 0.0, 1.0),
    )


# --------------------------------------------------------------------------
# Acoustic block (audio only)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowQuality:
    duration_s: float
    rms_dbfs: Optional[float]
    speech_ratio: float
    snr_db: Optional[float]

    @property
    def speech_seconds(self) -> float:
        return self.duration_s * self.speech_ratio

    def to_dict(self) -> dict:
        return {
            "duration_s": _num(self.duration_s, 3),
            "rms_dbfs": _num(self.rms_dbfs, 2),
            "speech_ratio": _num(self.speech_ratio, 4),
            "snr_db": _num(self.snr_db, 2),
        }


def measure_window(pcm_int16: np.ndarray, sr: int, snr_db: Optional[float]) -> WindowQuality:
    from .detectors.voice import vad_stats

    x = np.asarray(pcm_int16, dtype=np.float32).ravel() / 32768.0
    if x.size == 0:
        return WindowQuality(0.0, None, 0.0, _num(snr_db))
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_db = 20.0 * math.log10(rms) if rms > 0 else None
    return WindowQuality(x.size / float(sr), rms_db, float(vad_stats(x, sr)["speech_ratio"]), _num(snr_db))


def detector_kind(cm: Any) -> str:
    """``trained`` or ``heuristic_stub``. Read from the instance; never guessed
    from a score."""
    flag = getattr(cm, "is_synthetic", None)
    if isinstance(flag, bool):
        return "heuristic_stub" if flag else "trained"
    mod = type(cm).__module__
    return "heuristic_stub" if (mod.endswith("detectors.cm") and type(cm).__name__ == "CMModel") else "trained"


def build_acoustic(cm_llr: Any, quality: Optional[WindowQuality], kind: str,
                   detector_name: str = "") -> dict:
    """Audio-only evidence. Takes no identity or context input by construction.

    ``score`` is ``1 / (1 + exp(cm_llr))``: higher = more spoof-like. It is a
    monotone squash of an uncalibrated LLR, so ``calibrated`` is always false
    and ``label`` stays null until boundaries are approved on dev data.
    """
    prov = {"detector": detector_name or None, "kind": kind, "calibration": "provisional_uncalibrated"}
    reason: Optional[str] = None
    status = "available"
    if kind == "heuristic_stub":
        # The detector itself is not evidence, whatever the audio looks like.
        status, reason = "simulated", "stub_detector"
    elif quality is None:
        status, reason = "unavailable", "no_window"
    elif quality.rms_dbfs is None or quality.rms_dbfs < PROVISIONAL["min_rms_dbfs"]:
        status, reason = "unavailable", "silence"
    elif quality.speech_ratio < PROVISIONAL["min_speech_ratio"] or \
            quality.speech_seconds < PROVISIONAL["min_speech_seconds"]:
        status, reason = "unavailable", "insufficient_speech"
    elif quality.snr_db is not None and quality.snr_db < PROVISIONAL["min_snr_db"]:
        status, reason = "unavailable", "poor_audio_quality"
    elif not finite(cm_llr):
        status, reason = "unavailable", "detector_nonfinite"

    score = None
    llr = None
    if status == "available":
        llr = _num(cm_llr, 4)
        score = _num(1.0 / (1.0 + math.exp(max(-60.0, min(60.0, float(cm_llr))))), 4)
    return {
        "status": status,
        "score": score,
        "score_kind": "cm_logistic_uncalibrated",
        "calibrated": False,
        "cm_llr": llr,
        "label": None,
        "label_reason": "no_approved_boundary",
        "quality": quality.to_dict() if quality is not None else None,
        "reason": reason,
        "provenance": prov,
    }


def acoustic_unavailable(reason: str) -> dict:
    """What a client must show when the producer sent no acoustic evidence."""
    return build_acoustic(None, None, "trained") | {"reason": reason}


# --------------------------------------------------------------------------
# Identity block (target-relative)
# --------------------------------------------------------------------------

def build_identity(target: TargetSelection, similarity: Any, enrolled: bool, synthetic_backend: bool) -> dict:
    sim: Optional[float] = None
    reason: Optional[str] = None
    if target.selection == "none":
        status, reason = "no_target", "no_target_selected"
    elif not enrolled:
        status, reason = "unenrolled", "target_not_enrolled"
    elif synthetic_backend:
        status, reason = "simulated", "synthetic_asv_backend"
    elif not finite(similarity):
        status, reason = "unavailable", "similarity_nonfinite"
    else:
        sim = _num(similarity, 4)
        s = float(similarity)
        if s > PROVISIONAL["identity_match_above"]:
            status = "matched"
        elif s < PROVISIONAL["identity_mismatch_below"]:
            status = "mismatched"
        else:
            status, reason = "inconclusive", "between_provisional_boundaries_or_tie"
    return {
        "status": status,
        "similarity": sim,
        "target": target.to_dict(),
        "backend": "synthetic" if synthetic_backend else "real",
        "reason": reason,
        "thresholds": {"match_above": PROVISIONAL["identity_match_above"],
                       "mismatch_below": PROVISIONAL["identity_mismatch_below"], "provisional": True},
    }


# --------------------------------------------------------------------------
# Policy block (server action)
# --------------------------------------------------------------------------

_OVERRIDE_REASON = {"impostor": "decisive_speaker_mismatch", "clone": "clone_rule"}


def _worse(a: str, b: str) -> str:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


def build_policy(*, legacy_tier: str, risk_score: float, override: Optional[str], acoustic_status: str,
                 latched: bool, latch_reason: Optional[str], latch_since_seq: Optional[int],
                 interlock_active: bool, challenge_open: bool,
                 acoustic_score: Optional[float] = None,
                 acoustic_challenge_at: Optional[float] = None,
                 latch_restored: bool = False, latch_released: bool = False) -> dict:
    """Server action. No acoustic or identity number is thresholded here: the
    action comes from the legacy fused tier (provisional) plus three rules:

    * acoustic not ``available`` can never yield ALLOW (-> UNASSESSED);
    * optional ``acoustic_challenge_at`` floor (disabled by default): a
      suspicious acoustic score cannot be offset by a strong voice match;
    * a latched BLOCK persists regardless of the current window;
    * ties between evidence sources resolve to the more severe action.
    """
    tier_ok = isinstance(legacy_tier, str) and legacy_tier in _SEVERITY
    inputs_ok = tier_ok and finite(risk_score)
    window_action = legacy_tier if tier_ok else "UNASSESSED"
    if (window_action == "ALLOW" and (acoustic_status != "available" or not inputs_ok)) or not tier_ok:
        window_action = "UNASSESSED"
    floor_hit = (acoustic_challenge_at is not None and acoustic_status == "available"
                 and finite(acoustic_score) and float(acoustic_score) >= float(acoustic_challenge_at))
    if floor_hit:
        window_action = _worse(window_action, "CHALLENGE")
    action = _worse(window_action, "BLOCK") if latched else window_action
    reasons: List[str] = []
    if override:
        reasons.append(_OVERRIDE_REASON.get(override, override))
    if latched:
        reasons.append("latched_block")
        if latch_restored:
            reasons.append("latch_restored")
    if latch_released and not latched:
        reasons.append("latch_released")
    if not inputs_ok:
        reasons.append("invalid_policy_input")
    if floor_hit:
        reasons.append("acoustic_suspicion_floor")
    if acoustic_status != "available":
        reasons.append("acoustic_" + acoustic_status)
    return {
        "action": action,
        "window_action": window_action,
        "authorizes": action == "ALLOW",
        "override": override,
        "override_reason": _OVERRIDE_REASON.get(override) if override else None,
        "reasons": reasons,
        "latch": {"active": bool(latched), "reason": latch_reason if latched else None,
                  "since_seq": latch_since_seq if latched else None,
                  "resolution": None},  # no authoritative-resolution channel exists in this slice
        "interlock_active": bool(interlock_active),
        "challenge_open": bool(challenge_open),
        "basis": "legacy_fusion_provisional",
        "thresholds": {"acoustic_challenge_at": acoustic_challenge_at, "provisional": True},
        "risk_score": _num(risk_score, 2),
    }


def acoustic_challenge_at_from_env() -> Optional[float]:
    raw = os.environ.get("VR_V2_ACOUSTIC_CHALLENGE_AT", "").strip()
    try:
        v = float(raw) if raw else PROVISIONAL["acoustic_challenge_at"]
    except ValueError:
        return None
    return v if v is not None and math.isfinite(v) else None


def idle_policy(*, latched: bool, latch_reason: Optional[str], latch_since_seq: Optional[int],
                latch_restored: bool = False, latch_released: bool = False) -> dict:
    """Policy when no current evidence exists (before first window, after a
    reset). Never ALLOW; a latch still holds."""
    return build_policy(legacy_tier="UNASSESSED", risk_score=0.0, override=None, acoustic_status="unavailable",
                        latched=latched, latch_reason=latch_reason, latch_since_seq=latch_since_seq,
                        interlock_active=latched, challenge_open=False, latch_restored=latch_restored,
                        latch_released=latch_released) | {
        "reasons": ["no_current_evidence"] + (["latched_block"] if latched else []) +
                   (["latch_restored"] if (latched and latch_restored) else []) +
                   (["latch_released"] if (latch_released and not latched) else [])}


# --------------------------------------------------------------------------
# Latch registry (reconnect must not release an interlock)
# --------------------------------------------------------------------------

class LatchRegistry:
    """Server-side memory of BLOCK latches, keyed by ``session_id``.

    For schema-2 sessions ``session_id`` identifies the call across
    reconnects (it is unique among live sessions, and clients must reuse it
    for the whole call). A latch written here survives socket close, so a
    reconnect cannot escape the interlock.

    With a ``store`` (:class:`vanirakshak.latch_store.SqliteLatchStore`) every
    change is committed before it is reported, and the registry is reloaded on
    start, so a restart keeps the latch. Without one it is memory-only.

    The only way to clear a latch is :meth:`release`, which the server calls
    from an authenticated, audited path; no client message reaches it.

    Fail closed: if the store was unreadable, or a write to it failed, the
    registry is *degraded* and every session id it has no record of is treated
    as latched (reason ``latch_store_unreadable`` / ``latch_store_write_failed``).

    Bounded: when full, released records go first; only then is the oldest
    active latch dropped, and that is logged at ERROR.
    """

    def __init__(self, max_entries: int = 10_000, store: Any = None) -> None:
        import threading
        from collections import OrderedDict
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, dict]" = OrderedDict()
        self.max_entries = max_entries
        self._store = store
        self._degraded: Optional[str] = None
        if store is not None:
            self._degraded = store.degraded_reason
            for sid, rec in store.load():
                self._items[sid] = rec
            self._degraded = store.degraded_reason  # load() can degrade it
            self._trim()

    @property
    def degraded(self) -> Optional[str]:
        return self._degraded

    def get(self, session_id: str) -> Optional[dict]:
        """The active latch for ``session_id`` or None. In degraded mode an id
        with no record is latched, never clean."""
        with self._lock:
            rec = self._items.get(session_id)
            if rec is None:
                if self._degraded:
                    return {"reason": self._degraded, "since_seq": None}
                return None
            if rec["state"] != "latched":
                return None
            return {"reason": rec["reason"], "since_seq": rec["since_seq"]}

    def get_release(self, session_id: str) -> Optional[dict]:
        with self._lock:
            rec = self._items.get(session_id)
            if rec is not None and rec["state"] == "released" and rec.get("release"):
                return dict(rec["release"])
            return None

    def set_if_absent(self, session_id: str, reason: Optional[str], since_seq: Optional[int]) -> None:
        with self._lock:
            rec = self._items.get(session_id)
            if rec is not None and rec["state"] == "latched":
                return
            self._items.pop(session_id, None)
            self._items[session_id] = {"state": "latched", "reason": reason, "since_seq": since_seq,
                                       "release": None}
            if self._store is not None:
                try:
                    self._store.put_latch(session_id, reason, since_seq)
                except Exception as e:  # keep the latch in memory and stop trusting "unknown = clean"
                    logger.error("latch for %s could not be stored durably (%s); degrading to "
                                 "fail-closed", session_id, e)
                    self._degraded = self._degraded or "latch_store_write_failed"
            self._trim()

    def release(self, session_id: str, record: dict) -> Optional[dict]:
        """Clear the latch for this one ``session_id``. Returns the cleared
        latch, or None when it has none. Raises LatchStoreError (latch kept)
        if the release cannot be made durable."""
        with self._lock:
            prior = self._get_active(session_id)
            if prior is None:
                return None
            if self._store is not None:
                self._store.put_release(session_id, record)   # raises -> memory untouched
            self._items.pop(session_id, None)
            self._items[session_id] = {"state": "released", "reason": None, "since_seq": None,
                                       "release": dict(record)}
            self._trim()
            return prior

    def _get_active(self, session_id: str) -> Optional[dict]:
        rec = self._items.get(session_id)
        if rec is None:
            return {"reason": self._degraded, "since_seq": None} if self._degraded else None
        if rec["state"] != "latched":
            return None
        return {"reason": rec["reason"], "since_seq": rec["since_seq"]}

    def _trim(self) -> None:
        while len(self._items) > self.max_entries:
            victim = next((k for k, v in self._items.items() if v["state"] == "released"), None)
            if victim is None:
                victim = next(iter(self._items))
                logger.error("latch registry full (%d): dropping the oldest ACTIVE latch %s",
                             self.max_entries, victim)
            self._items.pop(victim, None)
            if self._store is not None:
                try:
                    self._store.delete(victim)
                except Exception as e:
                    logger.error("could not delete evicted latch %s from the store: %s", victim, e)

    def __len__(self) -> int:
        with self._lock:
            return sum(1 for v in self._items.values() if v["state"] == "latched")

# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------

def build_envelope(*, session_id: str, seq: int, epoch: int, issued_at_ms: int, live: bool,
                   window_samples: int, sample_rate: int, acoustic: dict, identity: dict, policy: dict,
                   legacy: dict, context: dict, challenge: Optional[dict], semantic: Optional[dict],
                   receipt_hash: str) -> dict:
    ttl = int(PROVISIONAL["verdict_ttl_ms"])
    return {
        "type": "verdict",
        "schema_version": SCHEMA_VERSION,
        "contract_revision": CONTRACT_REVISION,
        "session_id": session_id,
        "seq": seq,
        "epoch": epoch,
        "freshness": {
            "mode": "live" if live else "batch",
            "issued_at_ms": issued_at_ms,
            "expires_at_ms": issued_at_ms + ttl if live else None,
            "ttl_ms": ttl if live else None,
            "ttl_provisional": True,
            "audio_window": {"samples": window_samples, "sample_rate": sample_rate,
                             "duration_ms": int(round(1000.0 * window_samples / sample_rate))},
        },
        "acoustic": acoustic,
        "identity": identity,
        "policy": policy,
        "context": context,
        "legacy": legacy,
        "challenge": challenge,
        "semantic": semantic,
        "receipt_hash": receipt_hash,
    }


def audit_summary(env: Mapping[str, Any]) -> dict:
    """Small, string/number-only digest stored in the audit chain. No audio,
    no transcript, no raw target id (the event already carries it)."""
    a, i, p = env["acoustic"], env["identity"], env["policy"]
    return {
        "schema": env["schema_version"], "revision": env["contract_revision"],
        "seq": env["seq"], "epoch": env["epoch"],
        "acoustic_status": a["status"], "acoustic_score": a["score"], "acoustic_reason": a["reason"],
        "identity_status": i["status"], "target_selection": i["target"]["selection"],
        "policy_action": p["action"], "latched": p["latch"]["active"],
    }


# --------------------------------------------------------------------------
# Client control events (A06 / A10)
# --------------------------------------------------------------------------

@dataclass
class EventGate:
    """Admits or rejects client control events. A rejected event can never
    establish, refresh or clear anything. Pure state, no I/O."""

    peer_id: Optional[str] = None
    epoch: int = 1
    _seen: Set[str] = field(default_factory=set)
    max_seen: int = 1024

    def admit(self, ev: Any) -> Tuple[bool, Optional[str]]:
        if not isinstance(ev, dict):
            return False, "malformed"
        eid = ev.get("event_id")
        if not isinstance(eid, str) or not _ID_RE.match(eid):
            return False, "malformed"
        ts = ev.get("client_ts_ms")
        if ts is not None and not finite(ts):
            return False, "nonfinite"
        ep = ev.get("epoch")
        if isinstance(ep, bool) or not isinstance(ep, int):
            return False, "malformed"
        peer = ev.get("peer_id")
        if peer is not None and (not isinstance(peer, str) or (self.peer_id and peer != self.peer_id)):
            return False, "wrong_peer"
        if self.peer_id and peer is None:
            return False, "wrong_peer"
        if eid in self._seen:
            return False, "duplicate"
        if ep < self.epoch:
            return False, "late"
        if ep > self.epoch:
            return False, "out_of_range"
        if len(self._seen) >= self.max_seen:
            return False, "flood"
        self._seen.add(eid)
        return True, None
