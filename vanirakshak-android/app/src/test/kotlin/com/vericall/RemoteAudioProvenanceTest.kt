package com.vericall

import com.vericall.audio.ScoringWireAdapter
import com.vericall.voip.AudioOrigin
import com.vericall.voip.DecodedPayload
import com.vericall.voip.FrameDecision
import com.vericall.voip.Freshness
import com.vericall.voip.InvalidationReason
import com.vericall.voip.PcmFrame
import com.vericall.voip.PcmFrameCodec
import com.vericall.voip.PcmFrameSequencer
import com.vericall.voip.RemoteStreamTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * Deterministic synthetic tests. No microphone, no network, no calls: frames
 * are built in memory and pushed through the real codec and tracker.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class RemoteAudioProvenanceTest {

    private val N = 1600
    private val WINDOW = 3200L
    private fun marker(v: Int) = ShortArray(N) { v.toShort() }

    private fun tracker(expected: AudioOrigin? = null) =
        RemoteStreamTracker("call-1", "bob", expiryMs = 1500, freshWindowSamples = WINDOW, expectedOrigin = expected)

    private fun send(
        t: RemoteStreamTracker, f: PcmFrame, now: Long, call: String = "call-1", peer: String = "bob"
    ): FrameDecision = t.onFrame(PcmFrameCodec.decode(PcmFrameCodec.encode(f)), call, peer, now)

    /** Feed [n] consecutive frames; returns the clock after the last one. */
    private fun feed(t: RemoteStreamTracker, s: PcmFrameSequencer, n: Int, start: Long, origin: AudioOrigin = AudioOrigin.LIVE_MIC): Long {
        var now = start
        repeat(n) {
            now += 100
            send(t, s.next(origin, marker(1000), now), now)
        }
        return now
    }

    @Test fun codecRoundTripAndMalformed() {
        val f = PcmFrame(AudioOrigin.TEST_FEEDER, false, 7, 3, 4800, 123456, shortArrayOf(1, -2, 3))
        val d = PcmFrameCodec.decode(PcmFrameCodec.encode(f)) as DecodedPayload.Framed
        assertEquals(AudioOrigin.TEST_FEEDER, d.frame.origin)
        assertEquals(7L, d.frame.generation); assertEquals(3L, d.frame.seq)
        assertEquals(4800L, d.frame.startSample); assertEquals(123456L, d.frame.senderMonoMs)
        assertEquals(listOf<Short>(1, -2, 3), d.frame.samples.toList())
        assertTrue(PcmFrameCodec.decode(ByteArray(8)) is DecodedPayload.Unframed)
        assertTrue(PcmFrameCodec.decode(ByteArray(7)) is DecodedPayload.Malformed)
        val enc = PcmFrameCodec.encode(f)
        assertTrue(PcmFrameCodec.decode(enc.copyOf(enc.size - 2)) is DecodedPayload.Malformed)
    }

    @Test fun directionalMarkersStayOnTheirOwnDirection() {
        val aliceTx = PcmFrameSequencer(); val bobTx = PcmFrameSequencer()
        val atBob = RemoteStreamTracker("c", "alice", freshWindowSamples = WINDOW)   // Bob's view of Alice
        val atAlice = RemoteStreamTracker("c", "bob", freshWindowSamples = WINDOW)   // Alice's view of Bob
        var now = 0L
        repeat(2) {
            now += 100
            val fa = aliceTx.next(AudioOrigin.LIVE_MIC, marker(+1000), now)   // Alice marker: +1000
            val fb = bobTx.next(AudioOrigin.LIVE_MIC, marker(-1000), now)     // Bob marker: -1000
            val ra = atBob.onFrame(PcmFrameCodec.decode(PcmFrameCodec.encode(fa)), "c", "alice", now) as FrameDecision.Accept
            val rb = atAlice.onFrame(PcmFrameCodec.decode(PcmFrameCodec.encode(fb)), "c", "bob", now) as FrameDecision.Accept
            assertTrue(ra.frame.samples.all { it > 0 })   // Bob scores Alice's voice only
            assertTrue(rb.frame.samples.all { it < 0 })   // Alice scores Bob's voice only
        }
        // Cross-feeding Bob's frames into Bob's own view of Alice is a wrong-peer event.
        val echo = bobTx.next(AudioOrigin.LIVE_MIC, marker(-1000), now + 100)
        val r = atBob.onFrame(PcmFrameCodec.decode(PcmFrameCodec.encode(echo)), "c", "bob", now + 100)
        assertEquals(InvalidationReason.WRONG_PEER, (r as FrameDecision.Reject).reason)
        assertTrue(atBob.acceptVerdict(now + 100).accepted)
    }

    @Test fun mismatchedFeederIsRejectedWhenLiveMicExpected() {
        val t = tracker(expected = AudioOrigin.LIVE_MIC)
        val s = PcmFrameSequencer()
        val r = send(t, s.next(AudioOrigin.TEST_FEEDER, marker(5), 100), 100)
        assertEquals(InvalidationReason.SOURCE_MISMATCH, (r as FrameDecision.Reject).reason)
        assertFalse(t.acceptVerdict(150).accepted)
    }

    @Test fun feederIsLabelledAndNeverClaimsPlayback() {
        val t = tracker(); val s = PcmFrameSequencer()
        val now = feed(t, s, 2, 0, AudioOrigin.TEST_FEEDER)
        val v = t.acceptVerdict(now)
        assertTrue(v.accepted)
        assertEquals(AudioOrigin.TEST_FEEDER, v.origin)
        val st = t.status(now)
        assertFalse(st.playbackClaimAllowed)
        assertTrue(st.label.contains("Cooperative prototype"))
    }

    @Test fun sourceSwitchMidStreamInvalidatesEvidence() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        assertTrue(t.acceptVerdict(now).accepted)
        now += 100
        send(t, s.next(AudioOrigin.TEST_FEEDER, marker(9), now), now)
        assertEquals(InvalidationReason.NOT_FRESH, t.acceptVerdict(now).reason)
        assertEquals(InvalidationReason.SOURCE_CHANGED, t.status(now).lastReason)
        now = feed(t, s, 2, now, AudioOrigin.TEST_FEEDER)
        val v = t.acceptVerdict(now)
        assertTrue(v.accepted); assertEquals(AudioOrigin.TEST_FEEDER, v.origin)
    }

    @Test fun firstFrameAloneIsNotFreshEvidence() {
        val t = tracker(); val s = PcmFrameSequencer()
        assertEquals(InvalidationReason.NOT_FRESH, t.acceptVerdict(0).reason)
        val now = feed(t, s, 1, 0)
        assertFalse(t.acceptVerdict(now).accepted)
        assertEquals(Freshness.WARMING, t.status(now).freshness)
        assertTrue(t.acceptVerdict(feed(t, s, 1, now)).accepted)
    }

    @Test fun overlapIsRejectedAndRequiresFreshWindow() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        val gen = t.status(now).generation
        val bad = PcmFrame(AudioOrigin.LIVE_MIC, false, gen, t.status(now).lastSeq + 1, 800, now + 50, marker(1))
        val r = send(t, bad, now + 50)
        assertEquals(InvalidationReason.OVERLAP, (r as FrameDecision.Reject).reason)
        assertFalse(t.acceptVerdict(now + 60).accepted)
    }

    @Test fun lossCountsMissingFramesAndInvalidates() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        s.next(AudioOrigin.LIVE_MIC, marker(1), 0); s.next(AudioOrigin.LIVE_MIC, marker(1), 0) // dropped in transit
        now += 100
        send(t, s.next(AudioOrigin.LIVE_MIC, marker(1), now), now)
        val st = t.status(now)
        assertEquals(2L, st.missingFrames)
        assertEquals(InvalidationReason.LOSS, st.lastReason)
        assertFalse(t.acceptVerdict(now).accepted)
        now = feed(t, s, 2, now)
        assertTrue(t.acceptVerdict(now).accepted)
    }

    @Test fun sampleGapWithContiguousSeqInvalidates() {
        val t = tracker()
        val g = 1L
        send(t, PcmFrame(AudioOrigin.LIVE_MIC, false, g, 0, 0, 100, marker(1)), 100)
        send(t, PcmFrame(AudioOrigin.LIVE_MIC, false, g, 1, 5000, 200, marker(1)), 200)
        assertEquals(InvalidationReason.GAP, t.status(200).lastReason)
        assertFalse(t.acceptVerdict(200).accepted)
    }

    @Test fun duplicateAndLateFramesAreRejectedWithoutRefreshing() {
        val t = tracker(); val s = PcmFrameSequencer()
        val f0 = s.next(AudioOrigin.LIVE_MIC, marker(1), 100)
        send(t, f0, 100)
        send(t, s.next(AudioOrigin.LIVE_MIC, marker(1), 200), 200)
        send(t, s.next(AudioOrigin.LIVE_MIC, marker(1), 300), 300)
        val dup = send(t, f0, 5000)
        assertEquals(InvalidationReason.DUPLICATE_OR_LATE, (dup as FrameDecision.Reject).reason)
        assertEquals(InvalidationReason.EXPIRED, t.acceptVerdict(5000).reason) // dup did not refresh arrival time
    }

    @Test fun muteInvalidatesAndUnmuteNeedsNewGenerationAndWindow() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        assertTrue(t.acceptVerdict(now).accepted)
        now += 100
        val r = send(t, s.mutedMarker(AudioOrigin.LIVE_MIC, now), now)
        assertEquals(InvalidationReason.MUTE, (r as FrameDecision.Reject).reason)
        assertEquals(InvalidationReason.MUTE, t.acceptVerdict(now).reason)
        s.newGeneration()
        now = feed(t, s, 1, now)
        assertFalse(t.acceptVerdict(now).accepted)
        now = feed(t, s, 1, now)
        assertTrue(t.acceptVerdict(now).accepted)
        assertEquals(2, t.status(now).epoch)
    }

    @Test fun replacementStaleGenerationAndOldGenerationFrames() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        val oldGenFrame = s.next(AudioOrigin.LIVE_MIC, marker(1), now)
        s.newGeneration()
        now = feed(t, s, 1, now)
        assertEquals(InvalidationReason.REPLACEMENT, t.status(now).lastReason)
        val late = send(t, oldGenFrame, now + 10)
        assertEquals(InvalidationReason.STALE_GENERATION, (late as FrameDecision.Reject).reason)
        assertEquals(InvalidationReason.STALE_GENERATION,
            t.acceptVerdict(now, claimGeneration = oldGenFrame.generation).reason)
    }

    @Test fun reconnectAndDeliveryFailureInvalidate() {
        val t = tracker(); val s = PcmFrameSequencer()
        var now = feed(t, s, 3, 0)
        t.onReconnect()
        assertEquals(InvalidationReason.RECONNECT, t.status(now).lastReason)
        assertFalse(t.acceptVerdict(now).accepted)
        now = feed(t, s, 2, now)
        assertTrue(t.acceptVerdict(now).accepted)
        t.onDeliveryFailure()
        assertEquals(InvalidationReason.DELIVERY_FAILURE, t.status(now).lastReason)
        assertFalse(t.acceptVerdict(now).accepted)
    }

    @Test fun expiryAfterSilence() {
        val t = tracker(); val s = PcmFrameSequencer()
        val now = feed(t, s, 3, 0)
        assertTrue(t.acceptVerdict(now + 1500).accepted)
        assertEquals(InvalidationReason.EXPIRED, t.acceptVerdict(now + 1501).reason)
        assertEquals(Freshness.INVALIDATED, t.status(now + 1501).freshness)
    }

    @Test fun callEndRejectsLateCallbacks() {
        val t = tracker(); val s = PcmFrameSequencer()
        val now = feed(t, s, 3, 0)
        t.end()
        val r = send(t, s.next(AudioOrigin.LIVE_MIC, marker(1), now + 100), now + 100)
        assertEquals(InvalidationReason.CALL_END, (r as FrameDecision.Reject).reason)
        assertEquals(InvalidationReason.CALL_END, t.acceptVerdict(now + 100).reason)
    }

    @Test fun wrongPeerAndWrongCallEventsAreBlocked() {
        val t = tracker(); val s = PcmFrameSequencer()
        val now = feed(t, s, 3, 0)
        val r = send(t, s.next(AudioOrigin.LIVE_MIC, marker(1), now + 100), now + 100, call = "call-OLD")
        assertEquals(InvalidationReason.WRONG_PEER, (r as FrameDecision.Reject).reason)
        assertEquals(InvalidationReason.WRONG_PEER, t.acceptVerdict(now, claimPeer = "mallory").reason)
        assertEquals(InvalidationReason.WRONG_PEER, t.acceptVerdict(now, claimCallId = "call-OLD").reason)
    }

    @Test fun verdictWindowOutsideCurrentEpochIsBlocked() {
        val t = tracker(); val s = PcmFrameSequencer()
        val now = feed(t, s, 3, 0) // samples 0..4800
        assertTrue(t.acceptVerdict(now, claimWindowEndSample = 4800).accepted)
        assertEquals(InvalidationReason.WINDOW_OUT_OF_EPOCH, t.acceptVerdict(now, claimWindowEndSample = 9999).reason)
    }

    @Test fun unframedAndVerifiedMediaClaimsAreRefused() {
        val t = tracker()
        val u = t.onFrame(PcmFrameCodec.decode(ByteArray(3200)), "call-1", "bob", 10)
        assertEquals(InvalidationReason.UNFRAMED_SOURCE, (u as FrameDecision.Reject).reason)
        val v = send(t, PcmFrame(AudioOrigin.VERIFIED_RECEIVED_MEDIA, false, 1, 0, 0, 5, marker(1)), 20)
        assertEquals(InvalidationReason.SOURCE_MISMATCH, (v as FrameDecision.Reject).reason)
    }

    // ---- wire adapter (provisional names; see ScoringWireAdapter) ----

    @Test fun typedEventRoutesWithoutLegacyRiskFields() {
        val e = ScoringWireAdapter.classify(
            """{"type":"verdict_v2","session_id":"s1","call_id":"c","stream_generation":4,"window_end_sample":4800,
               "acoustic":{"spoof_score":null}}"""
        )
        assertTrue(e is ScoringWireAdapter.Event.Typed)
        e as ScoringWireAdapter.Event.Typed
        assertNull(e.spoofScore); assertEquals(4L, e.generation); assertEquals(4800L, e.windowEndSample)
        val byVersion = ScoringWireAdapter.classify("""{"schema_version":2,"acoustic":{"spoof_score":0.31}}""")
        assertEquals(0.31, (byVersion as ScoringWireAdapter.Event.Typed).spoofScore!!, 1e-9)
    }

    @Test fun legacyAckUnknownAndMalformedAreDistinct() {
        assertTrue(ScoringWireAdapter.classify("""{"risk_score":10,"p_spoof":0.1}""") is ScoringWireAdapter.Event.Legacy)
        assertTrue(ScoringWireAdapter.classify("""{"type":"session_ack","session_id":"x"}""") is ScoringWireAdapter.Event.Ack)
        assertTrue(ScoringWireAdapter.classify("""{"type":"something"}""") is ScoringWireAdapter.Event.Unknown)
        assertTrue(ScoringWireAdapter.classify("not json") is ScoringWireAdapter.Event.Malformed)
        assertTrue(ScoringWireAdapter.classify("""{"schema_version":2,"acoustic":{"spoof_score":"NaN"}}""") is ScoringWireAdapter.Event.Malformed)
    }
}
