package com.vericall.voip

/** Why current evidence was withdrawn or a frame/verdict was refused. */
enum class InvalidationReason {
    MUTE, GAP, LOSS, REPLACEMENT, RECONNECT, CALL_END, WRONG_PEER,
    STALE_GENERATION, DUPLICATE_OR_LATE, OVERLAP, DELIVERY_FAILURE,
    UNFRAMED_SOURCE, MALFORMED_FRAME, SOURCE_MISMATCH, SOURCE_CHANGED,
    EXPIRED, NOT_FRESH, WINDOW_OUT_OF_EPOCH,
    WRONG_SESSION, STALE_EPOCH, EPOCH_AHEAD, RESET_PENDING, MALFORMED_VERDICT
}

enum class Freshness { NO_EVIDENCE, FRESH, WARMING, INVALIDATED }

/**
 * Snapshot handed to presentation (D). playbackClaimAllowed is a constant
 * false in this build: arrival of data-channel PCM does not show what the
 * local user hears.
 */
data class StreamStatus(
    val callId: String,
    val peer: String,
    val freshness: Freshness,
    val origin: AudioOrigin?,
    val generation: Long,
    val epoch: Int,
    val lastSeq: Long,
    val acceptedSamples: Long,
    val missingFrames: Long,
    val lastReason: InvalidationReason?,
    val transitMs: Long?,
    val ageMs: Long?,
    val playbackClaimAllowed: Boolean = false,
    val label: String = COOPERATIVE_LABEL
) {
    companion object {
        const val COOPERATIVE_LABEL =
            "Cooperative prototype: peer microphone PCM relayed over a data channel. " +
                "Not verified as the audio this device plays."
    }
}

sealed class FrameDecision {
    data class Accept(val frame: PcmFrame, val epoch: Int) : FrameDecision()
    data class Reject(val reason: InvalidationReason) : FrameDecision()
}

data class VerdictDecision(
    val accepted: Boolean,
    val reason: InvalidationReason?,
    val origin: AudioOrigin?,
    val epoch: Int
)

/**
 * Per-call receiver state for the data-channel PCM stream. Decides which
 * frames may reach the scorer and whether a verdict may be shown, using
 * source, stream generation, sequence, sample continuity and arrival time.
 *
 * A fresh instance is made per call; [end] makes it reject everything after,
 * so late callbacks from a finished call cannot refresh anything.
 *
 * Clock: all times are caller-supplied monotonic milliseconds. Sender and
 * receiver clocks differ; transit is reported relative to the smallest
 * observed offset, which measures jitter, not one-way latency.
 */
class RemoteStreamTracker(
    val callId: String,
    val peer: String,
    private val expiryMs: Long = 1500,
    private val freshWindowSamples: Long = 16000,
    private val expectedOrigin: AudioOrigin? = null
) {
    private var ended = false
    private var generation = -1L
    private var epoch = 0
    private var origin: AudioOrigin? = null
    private var lastSeq = -1L
    private var nextSample = 0L
    private var epochSamples = 0L
    private var epochStartSample = 0L
    private var acceptedSamples = 0L
    private var missingFrames = 0L
    private var lastArrivalMs = -1L
    private var minOffsetMs = Long.MAX_VALUE
    private var lastTransit: Long? = null
    private var invalidated = true
    private var muted = false
    private var lastReason: InvalidationReason? = null

    /**
     * Called (under this tracker's lock; keep it short) each time evidence is
     * invalidated, so the owner can send evidence_reset. Repeated mute markers
     * fire once.
     */
    @Volatile var onInvalidated: ((InvalidationReason) -> Unit)? = null

    @Synchronized
    fun onFrame(payload: DecodedPayload, fromCallId: String, fromPeer: String, nowMs: Long): FrameDecision {
        if (ended) return FrameDecision.Reject(InvalidationReason.CALL_END)
        if (fromCallId != callId || fromPeer != peer) {
            return FrameDecision.Reject(InvalidationReason.WRONG_PEER)
        }
        val frame = when (payload) {
            is DecodedPayload.Framed -> payload.frame
            is DecodedPayload.Unframed -> return reject(InvalidationReason.UNFRAMED_SOURCE)
            is DecodedPayload.Malformed -> return reject(InvalidationReason.MALFORMED_FRAME)
        }
        if (frame.origin == AudioOrigin.VERIFIED_RECEIVED_MEDIA) {
            // A data-channel sender cannot attest decoded received media.
            return reject(InvalidationReason.SOURCE_MISMATCH)
        }
        if (expectedOrigin != null && frame.origin != expectedOrigin) {
            return reject(InvalidationReason.SOURCE_MISMATCH)
        }
        if (generation >= 0 && frame.generation < generation) {
            return FrameDecision.Reject(InvalidationReason.STALE_GENERATION)
        }
        var newEpoch = generation < 0
        if (generation >= 0 && frame.generation > generation) {
            invalidate(InvalidationReason.REPLACEMENT)
            newEpoch = true
        } else if (generation >= 0) {
            if (frame.origin != origin) {
                invalidate(InvalidationReason.SOURCE_CHANGED)
                newEpoch = true
            } else if (frame.seq <= lastSeq) {
                return FrameDecision.Reject(InvalidationReason.DUPLICATE_OR_LATE)
            } else if (!frame.muted && frame.startSample < nextSample) {
                invalidate(InvalidationReason.OVERLAP)
                lastSeq = frame.seq
                return FrameDecision.Reject(InvalidationReason.OVERLAP)
            } else if (frame.seq != lastSeq + 1) {
                missingFrames += frame.seq - lastSeq - 1
                invalidate(InvalidationReason.LOSS)
                newEpoch = true
            } else if (!frame.muted && frame.startSample != nextSample) {
                invalidate(InvalidationReason.GAP)
                newEpoch = true
            }
        }
        if (frame.muted) {
            lastSeq = frame.seq
            generation = frame.generation
            origin = frame.origin
            val wasMuted = muted
            muted = true
            lastArrivalMs = nowMs
            if (!wasMuted) invalidate(InvalidationReason.MUTE)
            return FrameDecision.Reject(InvalidationReason.MUTE)
        }
        if (newEpoch || muted) {
            epoch += 1
            epochSamples = 0
            epochStartSample = frame.startSample
            if (generation < 0 || frame.generation > generation) {
                nextSample = frame.startSample
            }
        }
        muted = false
        generation = frame.generation
        origin = frame.origin
        lastSeq = frame.seq
        nextSample = frame.endSample
        epochSamples += frame.samples.size
        acceptedSamples += frame.samples.size
        lastArrivalMs = nowMs
        val offset = nowMs - frame.senderMonoMs
        if (offset < minOffsetMs) minOffsetMs = offset
        lastTransit = offset - minOffsetMs
        if (epochSamples >= freshWindowSamples) invalidated = false
        return FrameDecision.Accept(frame, epoch)
    }

    /** Scorer socket dropped or refused a chunk: samples were lost. */
    @Synchronized
    fun onDeliveryFailure() {
        if (!ended) invalidate(InvalidationReason.DELIVERY_FAILURE)
    }

    /** Scorer session replaced (reconnect): the server holds no earlier windows. */
    @Synchronized
    fun onReconnect() {
        if (!ended) invalidate(InvalidationReason.RECONNECT)
    }

    /** Data channel replaced or restarted. */
    @Synchronized
    fun onReplacement() {
        if (!ended) invalidate(InvalidationReason.REPLACEMENT)
    }

    @Synchronized
    fun onLocalLoss() {
        if (!ended) invalidate(InvalidationReason.LOSS)
    }

    @Synchronized
    fun end() {
        if (!ended) invalidate(InvalidationReason.CALL_END)
        ended = true
    }

    /**
     * Decide whether a scorer result may be shown. [claim*] arguments are
     * what the event itself echoed (null when the wire does not carry them).
     */
    @Synchronized
    fun acceptVerdict(
        nowMs: Long,
        claimCallId: String? = null,
        claimPeer: String? = null,
        claimGeneration: Long? = null,
        claimWindowEndSample: Long? = null
    ): VerdictDecision {
        fun no(r: InvalidationReason) = VerdictDecision(false, r, origin, epoch)
        if (ended) return no(InvalidationReason.CALL_END)
        if (claimCallId != null && claimCallId != callId) return no(InvalidationReason.WRONG_PEER)
        if (claimPeer != null && claimPeer != peer) return no(InvalidationReason.WRONG_PEER)
        if (generation < 0 || lastArrivalMs < 0) return no(InvalidationReason.NOT_FRESH)
        if (claimGeneration != null && claimGeneration != generation) {
            return no(InvalidationReason.STALE_GENERATION)
        }
        if (claimWindowEndSample != null &&
            (claimWindowEndSample < epochStartSample + 1 || claimWindowEndSample > nextSample)
        ) {
            return no(InvalidationReason.WINDOW_OUT_OF_EPOCH)
        }
        if (muted) return no(InvalidationReason.MUTE)
        if (nowMs - lastArrivalMs > expiryMs) return no(InvalidationReason.EXPIRED)
        if (invalidated) return no(InvalidationReason.NOT_FRESH)
        return VerdictDecision(true, null, origin, epoch)
    }

    @Synchronized
    fun status(nowMs: Long): StreamStatus {
        val age = if (lastArrivalMs >= 0) nowMs - lastArrivalMs else null
        val fresh = when {
            generation < 0 || lastArrivalMs < 0 -> Freshness.NO_EVIDENCE
            ended || muted -> Freshness.INVALIDATED
            age != null && age > expiryMs -> Freshness.INVALIDATED
            invalidated -> if (epochSamples > 0) Freshness.WARMING else Freshness.INVALIDATED
            else -> Freshness.FRESH
        }
        return StreamStatus(
            callId, peer, fresh, origin, generation, epoch, lastSeq, acceptedSamples,
            missingFrames, lastReason, lastTransit, age
        )
    }

    private fun reject(r: InvalidationReason): FrameDecision {
        lastReason = r
        return FrameDecision.Reject(r)
    }

    private fun invalidate(r: InvalidationReason) {
        onInvalidated?.invoke(r)
        invalidated = true
        lastReason = r
        epochSamples = 0
        epochStartSample = nextSample
    }
}
