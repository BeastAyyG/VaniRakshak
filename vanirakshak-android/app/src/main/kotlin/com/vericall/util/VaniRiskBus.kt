package com.vericall.util

import com.vericall.model.RiskLevel
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Single in-process channel for live analysis results.
 *
 * The foreground guard service owns the microphone, so it is the only publisher.
 * The guard screen subscribes instead of opening a second AudioRecord - two
 * AudioRecord instances on the same source fight each other and one silently
 * returns zero frames.
 */
object VaniRiskBus {

    /** Guard pipeline phase. LISTENING = armed on-device, server idle; SCORING = WS streaming. */
    enum class ListenState { LISTENING, SCORING }

    /**
     * Where a snapshot came from. Its risk/synthetic/speakerMatch numbers are legacy and are never rendered;
     * the presentation layer picks the wording from this (see EvidenceMapper.fromSnapshot).
     * UNSPECIFIED: serverDriven true = legacy server, false = local heuristic.
     */
    enum class Origin { UNSPECIFIED, SERVER_LEGACY, LOCAL_HEURISTIC, STATUS }

    data class Snapshot(
        val risk: Int,
        val synthetic: Int,
        val speakerMatch: Int,
        val level: RiskLevel,
        val message: String,
        /** Server-driven tier per docs/PROTOCOL.md §5 (ALLOW/CHALLENGE/BLOCK). Null = on-device fallback. */
        val tier: String? = null,
        /** True when the server computed this verdict (WS stream); false = local heuristic. */
        val serverDriven: Boolean = false,
        /** Active challenge phrase from verdict.challenge.phrase, if any. */
        val challengePhrase: String? = null,
        val challengeInstructions: String? = null,
        /** SHA-256 audit receipt from verdict.receipt_hash, if any. */
        val receiptHash: String? = null,
        /** Server interlock_active flag. One-way latch enforced by callers. */
        val interlockActive: Boolean = false,
        /** WS session id that produced this verdict (needed for challenge grading). Null when offline. */
        val sessionId: String? = null,
        /** ARMED-mode phase. Defaults to SCORING so existing publishers are unaffected. */
        val listenState: ListenState = ListenState.SCORING,
        val origin: Origin = Origin.UNSPECIFIED
    ) {
        companion object {
            /** A plain status line written by our own code (not a verdict, no numbers). */
            fun status(message: String, listenState: ListenState = ListenState.SCORING) = Snapshot(
                0, 0, 0, RiskLevel.WARNING, message, listenState = listenState, origin = Origin.STATUS
            )
        }
    }

    private val listeners = CopyOnWriteArraySet<(Snapshot) -> Unit>()
    private val amplitudeListeners = CopyOnWriteArraySet<(Float) -> Unit>()

    @Volatile
    var last: Snapshot? = null
        private set

    fun publish(snapshot: Snapshot) {
        last = snapshot
        listeners.toList().forEach { it(snapshot) }
    }

    fun publishAmplitude(amplitude: Float) {
        amplitudeListeners.toList().forEach { it(amplitude) }
    }

    fun addListener(listener: (Snapshot) -> Unit) {
        listeners += listener
        last?.let(listener)
    }

    fun removeListener(listener: (Snapshot) -> Unit) {
        listeners -= listener
    }

    fun addAmplitudeListener(listener: (Float) -> Unit) {
        amplitudeListeners += listener
    }

    fun removeAmplitudeListener(listener: (Float) -> Unit) {
        amplitudeListeners -= listener
    }

    /**
     * Real state of the guard's link to the server, so the screen never claims "streaming"
     * while the socket is down. ENDED = the call is over; nothing on screen may be live.
     */
    enum class Link { NONE, ARMED, CONNECTING, STREAMING, RECONNECTING, OFFLINE, ENDED }

    private val linkListeners = CopyOnWriteArraySet<(Link) -> Unit>()

    @Volatile
    var link: Link = Link.NONE
        private set

    fun publishLink(state: Link) {
        // ENDED stays until the next call starts (NONE) or reset(); a late callback cannot revive it.
        if (link == Link.ENDED && state != Link.NONE) return
        link = state
        linkListeners.toList().forEach { it(state) }
    }

    fun addLinkListener(listener: (Link) -> Unit) {
        linkListeners += listener
        listener(link)
    }

    fun removeLinkListener(listener: (Link) -> Unit) {
        linkListeners -= listener
    }

    /** Clears the retained snapshot and link for the next call. Listeners are not told. */
    fun reset() {
        last = null
        link = Link.NONE
    }
}
