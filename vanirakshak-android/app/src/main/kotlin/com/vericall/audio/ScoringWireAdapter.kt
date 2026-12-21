package com.vericall.audio

import org.json.JSONObject

/**
 * PROVISIONAL adapter between scorer JSON and B's routing. This is the only
 * place that knows candidate v2 field names. A owns the canonical envelope
 * (issue #28, fixtures A01-A10); when it lands, change the constants and
 * [classify] here and nothing else in B's code.
 *
 * Provisional recognition rule for a typed verdict: `type` in [TYPED_TYPES]
 * or an integer `schema_version` >= 2. It never requires `risk_score` or
 * `p_spoof`. Optional echo fields B can bind to (all nullable): `call_id`,
 * `peer`, `stream_generation`, `window_end_sample`, `session_id`.
 */
object ScoringWireAdapter {
    val TYPED_TYPES = setOf("verdict_v2", "verdict.v2")
    const val ACK = "session_ack"

    sealed class Event {
        data class Ack(val sessionId: String?) : Event()
        /** Typed v2 verdict. [spoofScore] is surfaced raw and only when finite. */
        data class Typed(
            val raw: JSONObject,
            val sessionId: String?,
            val callId: String?,
            val peer: String?,
            val generation: Long?,
            val windowEndSample: Long?,
            val spoofScore: Double?
        ) : Event()
        /** Old shape: top-level risk_score. */
        data class Legacy(val raw: JSONObject) : Event()
        data class Unknown(val type: String) : Event()
        data class Malformed(val reason: String) : Event()
    }

    fun classify(text: String): Event {
        val json = try { JSONObject(text) } catch (e: Exception) {
            return Event.Malformed("json")
        }
        val type = json.optString("type")
        if (type == ACK) return Event.Ack(json.optString("session_id").ifBlank { null })
        val typed = type in TYPED_TYPES || json.optInt("schema_version", 0) >= 2
        if (typed) {
            val score = readScore(json) ?: if (hasScoreKey(json)) {
                return Event.Malformed("nonfinite_score")
            } else null
            return Event.Typed(
                raw = json,
                sessionId = json.optString("session_id").ifBlank { null },
                callId = json.optString("call_id").ifBlank { null },
                peer = json.optString("peer").ifBlank { null },
                generation = longOrNull(json, "stream_generation"),
                windowEndSample = longOrNull(json, "window_end_sample"),
                spoofScore = score
            )
        }
        if (json.has("risk_score")) return Event.Legacy(json)
        return Event.Unknown(type)
    }

    private fun scoreHolder(json: JSONObject): JSONObject = json.optJSONObject("acoustic") ?: json

    private fun hasScoreKey(json: JSONObject) = scoreHolder(json).let { it.has("spoof_score") && !it.isNull("spoof_score") }

    private fun readScore(json: JSONObject): Double? {
        val h = scoreHolder(json)
        if (!h.has("spoof_score") || h.isNull("spoof_score")) return null
        val d = h.optDouble("spoof_score", Double.NaN)
        return if (d.isNaN() || d.isInfinite()) null else d
    }

    private fun longOrNull(json: JSONObject, key: String): Long? =
        if (json.has(key) && !json.isNull(key)) json.optLong(key, Long.MIN_VALUE).takeIf { it != Long.MIN_VALUE } else null
}
