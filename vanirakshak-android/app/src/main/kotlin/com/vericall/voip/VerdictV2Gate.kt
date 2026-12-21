package com.vericall.voip

import com.vericall.audio.ScoringWireAdapter
import com.vericall.audio.ScoringWireAdapter.V2Verdict
import java.util.UUID

/** A pending evidence_reset control event. */
data class ResetCommand(val eventId: String, val epoch: Long, val reason: String, val peerId: String?)

data class V2Decision(
    val accepted: Boolean,
    val reason: InvalidationReason?,
    val verdict: V2Verdict?,
    val authorized: Boolean
)

/**
 * Per-scorer-session state for verdict-v2.r1: session and peer binding,
 * strictly increasing seq, evidence epoch, freshness (expires_at_ms), the
 * latch, and the evidence_reset handshake. Pure and clock-injected.
 *
 * Fail closed: after any invalidation no earlier verdict authorizes. While a
 * reset is awaiting its ack every verdict is refused, because the server may
 * not have admitted the reset yet and the epoch of anything arriving is
 * unknowable. Verdicts from an older epoch are late and discarded.
 */
class VerdictV2Gate(private val expectedPeerId: String?, private val newId: () -> String = { UUID.randomUUID().toString() }) {
    private var sessionId: String? = null
    private var epoch = 1L
    private var lastSeq = 0L
    private var latched = false
    private var last: V2Verdict? = null
    /** localReceiptMs - issuedAtMs: maps the server's expires_at_ms onto the local clock. */
    private var offsetMs = 0L
    private var inFlight: ResetCommand? = null
    private var queuedReason: String? = null
    private var awaitingResync = false
    private var rejectedWith: String? = null
    private var reissueCount = 0
    private var reconnectResetOwed = false

    @Synchronized fun currentEpoch() = epoch
    @Synchronized fun isLatched() = latched
    @Synchronized fun resetPending() = inFlight != null
    @Synchronized fun lastVerdict(): V2Verdict? = last

    /** Drop the last verdict (unparsable or hostile input must not leave one authorizing). */
    @Synchronized fun revoke() { last = null }

    /** New scorer session (first connect or reconnect): everything earlier is gone. */
    @Synchronized
    fun bindSession(id: String?, ackEpoch: Long?) {
        sessionId = id
        epoch = ackEpoch ?: 1L
        lastSeq = 0
        latched = false
        last = null
        inFlight = null
        queuedReason = null
        awaitingResync = false
        reissueCount = 0
    }

    /** Reconnect observed: nothing authorizes until a fresh verdict, and a reset is owed on the new session. */
    @Synchronized
    fun onReconnect() {
        last = null
        inFlight = null
        queuedReason = null
        reconnectResetOwed = true
        sessionId = null // refuse everything until the new ack rebinds
    }

    /** True once, after a rebind that follows a reconnect. */
    @Synchronized
    fun takeReconnectResetOwed(): Boolean = reconnectResetOwed.also { reconnectResetOwed = false }

    /** Returns the command to send now, or null when it was queued behind an unacked reset. */
    @Synchronized
    fun requestReset(reason: String, peerOverride: String? = null): ResetCommand? {
        require(reason in ScoringWireAdapter.RESET_REASONS)
        last = null
        if (inFlight != null) {
            queuedReason = reason
            return null
        }
        return issue(reason, peerOverride)
    }

    private fun issue(reason: String, peerOverride: String? = null): ResetCommand {
        val cmd = ResetCommand("rst-" + newId().take(24), epoch, reason, peerOverride ?: expectedPeerId)
        inFlight = cmd
        return cmd
    }

    /** Ack for our reset: adopt the new epoch. Returns a queued reset to send next, if any. */
    @Synchronized
    fun onResetAck(eventId: String?, ackEpoch: Long): ResetCommand? {
        val cmd = inFlight ?: return null
        if (eventId != null && eventId != cmd.eventId) return null
        epoch = ackEpoch
        inFlight = null
        awaitingResync = false
        reissueCount = 0
        last = null
        return queuedReason?.let { queuedReason = null; issue(it) }
    }

    /**
     * event_rejected for our reset. Returns true when the caller should send
     * a resync to learn the server epoch. Verdicts stay refused meanwhile.
     */
    @Synchronized
    fun onEventRejected(eventId: String?, reason: String): Boolean {
        val cmd = inFlight ?: return false
        if (eventId != null && eventId != cmd.eventId) return false
        if (reason == "late" || reason == "out_of_range" || reason == "duplicate") {
            awaitingResync = true
            rejectedWith = reason
            return true
        }
        return false // malformed / wrong_peer / flood / nonfinite: stay failed closed
    }

    /** policy_state after a resync. Returns a corrected reset to re-send, if one is still needed. */
    @Synchronized
    fun onPolicyState(stateEpoch: Long): ResetCommand? {
        if (!awaitingResync) return null
        awaitingResync = false
        val cmd = inFlight ?: return null
        epoch = stateEpoch
        if (rejectedWith == "duplicate" || reissueCount >= 2) {
            // Server already admitted it (or we keep failing: stay closed only when it never admitted).
            if (rejectedWith == "duplicate") {
                inFlight = null
                return queuedReason?.let { queuedReason = null; issue(it) }
            }
            return null
        }
        reissueCount++
        inFlight = null
        return issue(cmd.reason)
    }

    @Synchronized
    fun acceptVerdict(v: V2Verdict, localNowMs: Long): V2Decision {
        fun no(r: InvalidationReason) = V2Decision(false, r, null, false)
        if (inFlight != null) return no(InvalidationReason.RESET_PENDING)
        val sid = sessionId ?: return no(InvalidationReason.WRONG_SESSION)
        if (v.sessionId != sid) return no(InvalidationReason.WRONG_SESSION)
        if (v.identity.peerId != expectedPeerId) return no(InvalidationReason.WRONG_PEER)
        if (v.epoch < epoch) return no(InvalidationReason.STALE_EPOCH)
        if (v.epoch > epoch) return no(InvalidationReason.EPOCH_AHEAD)
        if (v.seq <= lastSeq) return no(InvalidationReason.DUPLICATE_OR_LATE)
        lastSeq = v.seq
        offsetMs = localNowMs - v.issuedAtMs
        if (v.policy.latchActive || v.policy.interlockActive) latched = true
        last = v
        return V2Decision(true, null, v, authorizedAt(localNowMs))
    }

    /** Local-clock expiry of the last accepted verdict, or null when none/batch. */
    @Synchronized
    fun expiresAtLocalMs(): Long? = last?.expiresAtMs?.plus(offsetMs)

    /** True only if the last accepted verdict still authorizes at [localNowMs]. */
    @Synchronized
    fun authorizedAt(localNowMs: Long): Boolean {
        val v = last ?: return false
        if (inFlight != null || latched || sessionId == null) return false
        if (v.epoch != epoch) return false
        val exp = v.expiresAtMs
        if (v.mode == "live" && (exp == null || localNowMs >= exp + offsetMs)) return false
        return ScoringWireAdapter.isAuthorizing(v)
    }

    companion object {
        /** Map B's stream invalidation to the wire reason; null means no evidence_reset is due. */
        fun resetReasonFor(r: InvalidationReason): String? = when (r) {
            InvalidationReason.MUTE -> "mute"
            InvalidationReason.GAP, InvalidationReason.OVERLAP -> "gap"
            InvalidationReason.LOSS, InvalidationReason.DELIVERY_FAILURE -> "loss"
            InvalidationReason.REPLACEMENT, InvalidationReason.SOURCE_CHANGED -> "replacement"
            InvalidationReason.RECONNECT -> "reconnect"
            InvalidationReason.CALL_END -> "call_end"
            else -> null
        }
    }
}
