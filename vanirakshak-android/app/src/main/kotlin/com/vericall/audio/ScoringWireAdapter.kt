package com.vericall.audio

import org.json.JSONArray
import org.json.JSONObject

/**
 * Client side of the canonical scorer wire `verdict-v2.r1` (owner: Agent A,
 * issue #28; docs/PROTOCOL.md section 10, docs/contracts/verdict-v2/).
 *
 * Fail closed: anything that does not match the schema is Malformed and can
 * never authorize. Acoustic and identity are read from their own blocks;
 * nothing here derives an acoustic level or label from legacy risk_score,
 * p_spoof or tier.
 */
object ScoringWireAdapter {
    const val CONTRACT_REVISION = "verdict-v2.r1"
    const val SAMPLE_RATE = 16000
    val RESET_REASONS = setOf("mute", "gap", "loss", "replacement", "reconnect", "call_end")
    private val SESSION_ID = Regex("^[A-Za-z0-9._:-]{1,64}\$")
    private val EVENT_ID = Regex("^[A-Za-z0-9._:-]{1,64}\$")
    private val TIERS = setOf("ALLOW", "CHALLENGE", "BLOCK")

    enum class Action { ALLOW, UNASSESSED, CHALLENGE, BLOCK }
    enum class AcousticStatus { AVAILABLE, UNAVAILABLE, SIMULATED }

    data class Acoustic(val status: AcousticStatus, val score: Double?, val reason: String?)
    data class Identity(val status: String, val similarity: Double?, val peerId: String?, val selection: String)
    data class Policy(
        val action: Action,
        val authorizes: Boolean,
        val latchActive: Boolean,
        val latchSinceSeq: Long?,
        val interlockActive: Boolean
    )

    /**
     * Latch/interlock state as told by the server outside a verdict (ack, resync,
     * reset ack). Unknown = absent or malformed: callers must fail closed.
     */
    sealed class LatchInfo {
        object Unknown : LatchInfo()
        data class Known(val active: Boolean, val restored: Boolean, val reason: String?, val sinceSeq: Long?) : LatchInfo()
    }

    data class PolicySummary(
        val action: Action,
        val latchActive: Boolean,
        val latchReason: String?,
        val latchSinceSeq: Long?,
        val interlockActive: Boolean,
        val reasons: List<String>
    )

    data class V2Verdict(
        val raw: JSONObject,
        val sessionId: String,
        val seq: Long,
        val epoch: Long,
        val mode: String,
        val issuedAtMs: Long,
        val expiresAtMs: Long?,
        val ttlMs: Long?,
        val windowSamples: Long,
        val acoustic: Acoustic,
        val identity: Identity,
        val policy: Policy
    )

    sealed class Event {
        /** session_ack. verdictSchema is null for a v1 server (old server). */
        data class Ack(
            val sessionId: String?, val verdictSchema: Int?, val contractRevision: String?,
            val epoch: Long?, val requiredSampleRate: Int?,
            /** F5: a latch restored for this session_id, or Unknown when absent/malformed. */
            val latch: LatchInfo = LatchInfo.Unknown,
            val freshWindowRequired: Boolean? = null
        ) : Event()
        data class Verdict(val verdict: V2Verdict) : Event()
        data class LegacyVerdict(val raw: JSONObject) : Event()
        data class ResetAck(
            val eventId: String?, val epoch: Long, val freshWindowRequired: Boolean, val action: Action?,
            val latch: LatchInfo = LatchInfo.Unknown
        ) : Event()
        data class PolicyState(
            val epoch: Long, val lastSeq: Long, val freshWindowRequired: Boolean, val action: Action?,
            val latch: LatchInfo = LatchInfo.Unknown
        ) : Event()
        data class Rejected(val reason: String, val eventId: String?, val epoch: Long?) : Event()
        data class Error(val code: String, val field: String?, val detail: String?) : Event()
        object SessionClosed : Event()
        data class Unknown(val type: String) : Event()
        data class Malformed(val reason: String) : Event()
    }

    // ------------------------------------------------------------------
    // Outbound
    // ------------------------------------------------------------------

    /**
     * v2 handshake. v2 is opt-in via protocol.verdict_schema; sample_rate is
     * required and fixed; the legacy claimed_identity field is never sent
     * (a v2 handshake that sets it without target is rejected). peer_id goes
     * under target.peer_id when known.
     */
    fun buildHandshake(
        sessionId: String,
        targetMode: String = "none",
        targetUserId: String? = null,
        peerId: String? = null,
        callerId: String = ""
    ): JSONObject {
        val target = JSONObject().put("mode", targetMode)
        if (targetMode == "explicit" && !targetUserId.isNullOrBlank()) target.put("user_id", targetUserId)
        if (!peerId.isNullOrBlank()) target.put("peer_id", peerId)
        return JSONObject()
            .put("session_id", sessionId)
            .put("sample_rate", SAMPLE_RATE)
            .put("protocol", JSONObject().put("verdict_schema", 2))
            .put("target", target)
            .put("caller_id", callerId)
            .put("transaction_value_inr", 0)
            .put("origin_country", "IN")
            .put("prior_fraud_score", 0)
    }

    fun buildEvidenceReset(
        eventId: String, epoch: Long, reason: String, peerId: String?, clientTsMs: Double? = null
    ): JSONObject {
        require(reason in RESET_REASONS) { "reason" }
        require(EVENT_ID.matches(eventId)) { "event_id" }
        val j = JSONObject().put("type", "evidence_reset").put("event_id", eventId)
            .put("epoch", epoch).put("reason", reason)
        if (!peerId.isNullOrBlank()) j.put("peer_id", peerId)
        if (clientTsMs != null && clientTsMs.isFinite()) j.put("client_ts_ms", clientTsMs)
        return j
    }

    fun buildResync(): JSONObject = JSONObject().put("type", "resync")

    /** protocol.verdict_schema must be 1 or 2 when present; absent means v1. */
    fun validateSchema(h: JSONObject): Pair<String, String?>? {
        val protocol = h.optJSONObject("protocol") ?: return null
        return if (intLike(protocol.opt("verdict_schema")) !in setOf(1L, 2L)) "unsupported_schema" to "protocol.verdict_schema" else null
    }

    /**
     * Client-side pre-flight of the section 10.3 rules that need no server
     * state beyond what the caller passes. Returns (code, field) or null.
     */
    fun validateHandshake(
        h: JSONObject, anchorLoaded: Boolean = false, liveSessionIds: Set<String> = emptySet()
    ): Pair<String, String?>? {
        validateSchema(h)?.let { return it }
        if (intLike(h.optJSONObject("protocol")?.opt("verdict_schema")) != 2L) return null // v1 rules are the server's
        if (intLike(h.opt("sample_rate")) == null) return "invalid_handshake" to "sample_rate"
        if (intLike(h.opt("sample_rate")) != SAMPLE_RATE.toLong()) return "sample_rate_unsupported" to "sample_rate"
        val sid = h.opt("session_id")
        if (sid != null && sid != JSONObject.NULL) {
            if (sid !is String || !SESSION_ID.matches(sid)) return "invalid_handshake" to "session_id"
            if (sid in liveSessionIds) return "session_id_in_use" to "session_id"
        }
        val target = h.opt("target")
        if (target == null && h.optString("claimed_identity").isNotBlank()) return "invalid_handshake" to "target"
        if (target != null) {
            if (target !is JSONObject) return "invalid_handshake" to "target"
            when (target.optString("mode")) {
                "explicit" -> if (target.optString("user_id").isBlank()) return "invalid_handshake" to "target.user_id"
                "none" -> {}
                "server_default_anchor" -> if (!anchorLoaded) return "target_unavailable" to "target.mode"
                else -> return "invalid_handshake" to "target.mode"
            }
        }
        val fraud = h.opt("prior_fraud_score")
        if (fraud != null && (fraud !is Number || !fraud.toDouble().isFinite() || fraud.toDouble() < 0 || fraud.toDouble() > 1)) {
            return "invalid_handshake" to "prior_fraud_score"
        }
        val tx = h.opt("transaction_value_inr")
        if (tx != null && (tx !is Number || !tx.toDouble().isFinite() || tx.toDouble() < 0)) {
            return "invalid_handshake" to "transaction_value_inr"
        }
        return null
    }

    // ------------------------------------------------------------------
    // Inbound
    // ------------------------------------------------------------------

    fun classify(text: String): Event {
        val json = try { JSONObject(text) } catch (e: Exception) { return Event.Malformed("json") }
        return when (val type = json.opt("type")) {
            "session_ack" -> Event.Ack(
                (json.opt("session_id") as? String)?.ifBlank { null },
                intLike(json.opt("verdict_schema"))?.toInt(),
                json.opt("contract_revision") as? String,
                intLike(json.opt("epoch")),
                intLike(json.opt("required_sample_rate"))?.toInt(),
                latchInfo(json),
                json.opt("fresh_window_required") as? Boolean
            )
            "verdict" -> parseV2(json)
            "evidence_reset_ack" -> try {
                Event.ResetAck(
                    json.opt("event_id") as? String, req(intLike(json.opt("epoch")), "epoch"),
                    json.opt("fresh_window_required") as? Boolean ?: throw Bad("fresh_window_required"),
                    actionOrNull(json.optJSONObject("policy")), latchInfo(json)
                )
            } catch (b: Bad) { Event.Malformed("malformed_evidence_reset_ack:${b.field}") }
            "policy_state" -> try {
                Event.PolicyState(
                    req(intLike(json.opt("epoch")), "epoch"), req(intLike(json.opt("last_seq")), "last_seq"),
                    json.opt("fresh_window_required") as? Boolean ?: throw Bad("fresh_window_required"),
                    actionOrNull(json.optJSONObject("policy")), latchInfo(json)
                )
            } catch (b: Bad) { Event.Malformed("malformed_policy_state:${b.field}") }
            "event_rejected" -> Event.Rejected(
                json.opt("reason") as? String ?: "malformed", json.opt("event_id") as? String, intLike(json.opt("epoch"))
            )
            "error" -> Event.Error(
                json.opt("code") as? String ?: "unknown", json.opt("field") as? String, json.opt("detail") as? String
            )
            "session_closed" -> Event.SessionClosed
            null -> if (legacyShape(json)) Event.LegacyVerdict(json) else Event.Unknown("")
            else -> Event.Unknown(type.toString())
        }
    }

    /** v1 flat verdict: risk_score plus a valid tier. A missing tier is not a verdict. */
    private fun legacyShape(j: JSONObject) =
        j.opt("risk_score") is Number && (j.opt("tier") as? String) in TIERS

    private class Bad(val field: String) : Exception()

    private fun req(v: Long?, f: String): Long = v ?: throw Bad(f)
    private fun intLike(v: Any?): Long? = when (v) { is Int -> v.toLong(); is Long -> v; else -> null }
    private fun obj(j: JSONObject, k: String): JSONObject = j.opt(k) as? JSONObject ?: throw Bad(k)
    private fun str(j: JSONObject, k: String): String = (j.opt(k) as? String)?.takeIf { it.isNotEmpty() } ?: throw Bad(k)
    private fun strOrNull(j: JSONObject, k: String): String? = when (val v = j.opt(k)) {
        null, JSONObject.NULL -> null
        is String -> v
        else -> throw Bad(k)
    }
    private fun long(j: JSONObject, k: String): Long = intLike(j.opt(k)) ?: throw Bad(k)
    private fun longOrNull(j: JSONObject, k: String): Long? = when (val v = j.opt(k)) {
        null, JSONObject.NULL -> null
        else -> intLike(v) ?: throw Bad(k)
    }
    private fun bool(j: JSONObject, k: String): Boolean = j.opt(k) as? Boolean ?: throw Bad(k)
    /** Finite number in [lo, hi], or null for JSON null / absent. Anything else is malformed. */
    private fun numOrNull(j: JSONObject, k: String, lo: Double? = null, hi: Double? = null): Double? =
        when (val v = j.opt(k)) {
            null, JSONObject.NULL -> null
            is Number -> {
                val d = v.toDouble()
                if (!d.isFinite() || (lo != null && d < lo) || (hi != null && d > hi)) throw Bad(k)
                d
            }
            else -> throw Bad(k)
        }

    /** Policy block of an ack / policy_state / evidence_reset_ack, or null if absent or malformed. */
    private fun policySummary(p: Any?): PolicySummary? {
        val o = p as? JSONObject ?: return null
        return try {
            val action = actionOf(o.opt("action") as? String) ?: return null
            val latch = obj(o, "latch")
            val reasons = (o.opt("reasons") as? JSONArray) ?: return null
            PolicySummary(
                action, bool(latch, "active"), strOrNull(latch, "reason"), longOrNull(latch, "since_seq"),
                bool(o, "interlock_active"), (0 until reasons.length()).map { reasons.optString(it) }
            )
        } catch (b: Bad) { null }
    }

    /**
     * Latch state from `latch` (session_ack) and/or `policy` (+ top-level
     * `latch_restored`). Fail closed: a present-but-malformed field, or no
     * usable source at all, is Unknown. If either source says latched, it is.
     * A BLOCK action outside a verdict means "latched" (nothing else yields it).
     */
    private fun latchInfo(json: JSONObject): LatchInfo {
        var fromLatch: LatchInfo.Known? = null
        val raw = json.opt("latch")
        if (raw === JSONObject.NULL) return LatchInfo.Unknown
        if (raw != null) {
            val o = raw as? JSONObject ?: return LatchInfo.Unknown
            fromLatch = try {
                LatchInfo.Known(bool(o, "active"), bool(o, "restored"), strOrNull(o, "reason"), longOrNull(o, "since_seq"))
            } catch (b: Bad) { return LatchInfo.Unknown }
        }
        val pol = policySummary(json.opt("policy"))
        if (json.has("policy") && pol == null) return LatchInfo.Unknown
        val restoredTop = json.opt("latch_restored")
        if (restoredTop != null && restoredTop !is Boolean) return LatchInfo.Unknown
        val fromPolicy = pol?.let {
            LatchInfo.Known(
                it.latchActive || it.interlockActive || it.action == Action.BLOCK,
                (restoredTop as? Boolean) ?: it.reasons.contains("latch_restored"),
                it.latchReason, it.latchSinceSeq
            )
        }
        return when {
            fromLatch == null && fromPolicy == null -> LatchInfo.Unknown
            fromLatch == null -> fromPolicy!!
            fromPolicy == null -> fromLatch
            else -> LatchInfo.Known(
                fromLatch.active || fromPolicy.active, fromLatch.restored || fromPolicy.restored,
                fromLatch.reason ?: fromPolicy.reason, fromLatch.sinceSeq ?: fromPolicy.sinceSeq
            )
        }
    }

    private fun actionOf(s: String?): Action? = Action.values().firstOrNull { it.name == s }
    private fun actionOrNull(policy: JSONObject?): Action? = actionOf(policy?.opt("action") as? String)

    private fun parseV2(json: JSONObject): Event = try {
        if (intLike(json.opt("schema_version")) != 2L) throw Bad("schema_version")
        if (json.opt("contract_revision") != CONTRACT_REVISION) throw Bad("contract_revision")
        val fr = obj(json, "freshness")
        val mode = str(fr, "mode")
        if (mode != "live" && mode != "batch") throw Bad("freshness.mode")
        val expires = longOrNull(fr, "expires_at_ms")
        if (mode == "live" && expires == null) throw Bad("freshness.expires_at_ms")
        val win = obj(fr, "audio_window")
        if (long(win, "sample_rate") != SAMPLE_RATE.toLong()) throw Bad("audio_window.sample_rate")
        val samples = long(win, "samples").also { if (it < 0) throw Bad("audio_window.samples") }

        val a = obj(json, "acoustic")
        val status = when (a.opt("status")) {
            "available" -> AcousticStatus.AVAILABLE
            "unavailable" -> AcousticStatus.UNAVAILABLE
            "simulated" -> AcousticStatus.SIMULATED
            else -> throw Bad("acoustic.status")
        }
        val score = try { numOrNull(a, "score", 0.0, 1.0) } catch (b: Bad) { throw Bad("acoustic.score") }
        val aReason = strOrNull(a, "reason")
        if (status == AcousticStatus.AVAILABLE) {
            if (score == null) throw Bad("acoustic.score")
        } else if (score != null) {
            throw Bad("acoustic.score")
        }
        if (a.opt("label") != null && a.opt("label") != JSONObject.NULL) throw Bad("acoustic.label")

        val i = obj(json, "identity")
        val idStatus = str(i, "status")
        if (idStatus !in setOf("matched", "mismatched", "inconclusive", "unenrolled", "unavailable", "simulated", "no_target")) {
            throw Bad("identity.status")
        }
        val target = obj(i, "target")
        val identity = Identity(
            idStatus, numOrNull(i, "similarity"), strOrNull(target, "peer_id"), str(target, "selection")
        )

        val p = obj(json, "policy")
        val action = actionOf(p.opt("action") as? String) ?: throw Bad("policy.action")
        val latch = obj(p, "latch")
        val policy = Policy(
            action, bool(p, "authorizes"), bool(latch, "active"), longOrNull(latch, "since_seq"),
            bool(p, "interlock_active")
        )
        val seq = long(json, "seq").also { if (it < 1) throw Bad("seq") }
        val epoch = long(json, "epoch").also { if (it < 1) throw Bad("epoch") }
        Event.Verdict(
            V2Verdict(
                json, str(json, "session_id"), seq, epoch, mode,
                long(fr, "issued_at_ms"), expires, longOrNull(fr, "ttl_ms"), samples,
                Acoustic(status, score, aReason), identity, policy
            )
        )
    } catch (b: Bad) {
        Event.Malformed("malformed_v2_verdict:${b.field}")
    }

    // ------------------------------------------------------------------
    // Fixture-level client view (A05, A06, A10 client_parse)
    // ------------------------------------------------------------------

    data class ClientView(
        val none: Boolean = false,
        val schemaVersion: Int? = null,
        val parseError: String? = null,
        val acousticStatus: String? = null,
        val acousticReason: String? = null,
        val acousticScore: Double? = null,
        val identityStatus: String? = null,
        val action: String? = null,
        val authorized: Boolean = false,
        val expired: Boolean = false
    )

    /** [nowMs] is in the verdict's own (server) clock, as in A's fixtures. */
    fun clientView(text: String, nowMs: Long? = null): ClientView = when (val e = classify(text)) {
        is Event.Verdict -> {
            val v = e.verdict
            val expired = v.expiresAtMs != null && nowMs != null && nowMs >= v.expiresAtMs
            ClientView(
                schemaVersion = 2, acousticStatus = v.acoustic.status.name.lowercase(),
                acousticReason = v.acoustic.reason, acousticScore = v.acoustic.score,
                identityStatus = v.identity.status, action = v.policy.action.name,
                authorized = isAuthorizing(v) && !expired, expired = expired
            )
        }
        is Event.Malformed -> ClientView(parseError = e.reason, action = Action.UNASSESSED.name)
        is Event.LegacyVerdict -> ClientView(
            schemaVersion = 1, acousticStatus = "unavailable", acousticReason = "legacy_only_evidence",
            identityStatus = "unavailable", action = Action.UNASSESSED.name
        )
        else -> ClientView(none = true)
    }

    /** Server-side facts only; callers add freshness, epoch and source checks. */
    fun isAuthorizing(v: V2Verdict): Boolean =
        v.policy.action == Action.ALLOW && v.policy.authorizes &&
            v.acoustic.status == AcousticStatus.AVAILABLE &&
            !v.policy.latchActive && !v.policy.interlockActive
}
