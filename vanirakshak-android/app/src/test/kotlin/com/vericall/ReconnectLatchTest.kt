package com.vericall

import com.vericall.audio.ScoringWireAdapter
import com.vericall.audio.ScoringWireAdapter.Action
import com.vericall.audio.ScoringWireAdapter.Event
import com.vericall.audio.ScoringWireAdapter.LatchInfo
import com.vericall.audio.VaniStreamingClient
import com.vericall.voip.InvalidationReason
import com.vericall.voip.VerdictV2Gate
import com.vericall.voip.VoipCallManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * F5 (VR-A 1eb9996, docs/PROTOCOL.md 10.6): an active BLOCK latch survives a
 * reconnect of the same call. The session_id is the call identity. Synthetic
 * acks only; nothing here opens a socket.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class ReconnectLatchTest {

    private val none = LatchInfo.Known(false, false, null, null)

    private fun policy(action: String, latchActive: Boolean, interlock: Boolean = latchActive, reasons: String = "[]") =
        """{"action":"$action","window_action":"$action","authorizes":false,"override":null,"override_reason":null,"reasons":$reasons,
           "latch":{"active":$latchActive,"reason":${if (latchActive) "\"impostor\"" else "null"},"since_seq":${if (latchActive) 3 else "null"},"resolution":null},
           "interlock_active":$interlock,"challenge_open":false,"basis":"legacy_fusion_provisional",
           "thresholds":{"acoustic_challenge_at":null,"provisional":true},"risk_score":null}"""

    /** Shape of A's F5 session_ack. */
    private fun ack(session: String = "vc-call-1-bob", latch: String? = """{"active":true,"restored":true,"reason":"impostor","since_seq":3}""",
                    pol: String? = policy("BLOCK", true, reasons = """["no_current_evidence","latched_block","latch_restored"]""")) =
        """{"type":"session_ack","session_id":"$session","verdict_schema":2,"contract_revision":"verdict-v2.r1","epoch":1,
           "required_sample_rate":16000,"provisional":true,"fresh_window_required":true
           ${if (latch != null) ",\"latch\":$latch" else ""}${if (pol != null) ",\"policy\":$pol" else ""}}"""

    private fun parseAck(text: String) = ScoringWireAdapter.classify(text) as Event.Ack

    private fun verdictJson(seq: Long, epoch: Long, session: String, latch: Boolean = false, action: String = "ALLOW", auth: Boolean = true) =
        """{"type":"verdict","schema_version":2,"contract_revision":"verdict-v2.r1","session_id":"$session","seq":$seq,"epoch":$epoch,
        "freshness":{"mode":"live","issued_at_ms":1000000,"expires_at_ms":1003000,"ttl_ms":3000,"ttl_provisional":true,
          "audio_window":{"samples":64640,"sample_rate":16000,"duration_ms":4040}},
        "acoustic":{"status":"available","score":0.05,"score_kind":"cm_logistic_uncalibrated","calibrated":false,"cm_llr":3.0,
          "label":null,"label_reason":"no_approved_boundary","quality":null,"reason":null,
          "provenance":{"detector":"d","kind":"trained","calibration":"provisional_uncalibrated"}},
        "identity":{"status":"matched","similarity":0.9,"backend":"real","reason":null,
          "target":{"selection":"none","user_id":null,"peer_id":"bob","peer_verified":false},
          "thresholds":{"match_above":0.5,"mismatch_below":0.1,"provisional":true}},
        "policy":${policy(action, latch).replace("\"authorizes\":false", "\"authorizes\":$auth")},
        "context":{"risk_weight":0.0,"semantic_risk":0.0},
        "legacy":{"risk_score":1.0,"p_spoof":0.01,"tier":"ALLOW","p_spoof_semantics":"legacy_fused_posterior_not_acoustic","metrics":{}},
        "challenge":null,"semantic":null,"receipt_hash":"x"}"""

    private fun verdict(text: String) = (ScoringWireAdapter.classify(text) as Event.Verdict).verdict
    private fun gate() = VerdictV2Gate("bob", newId = { "n" })

    // ---------------- session id: stable per call, new per call ----------------

    @Test fun v2ClientKeepsTheCallSessionIdAcrossEveryReconnect() {
        val c = VaniStreamingClient("ws://127.0.0.1:1/x", verdictSchema = 2, fixedSessionId = "vc-call-1-bob")
        assertEquals("vc-call-1-bob", c.sessionId)
        var id = c.sessionId
        repeat(6) { id = VaniStreamingClient.sessionIdForConnect(id, 2) }
        assertEquals("vc-call-1-bob", id)
    }

    @Test fun v2ClientWithoutAnIdGetsOneAtConstructionAndKeepsIt() {
        val c = VaniStreamingClient("ws://127.0.0.1:1/x", verdictSchema = 2)
        assertEquals(c.sessionId, VaniStreamingClient.sessionIdForConnect(c.sessionId, 2))
        assertNotEquals(c.sessionId, VaniStreamingClient("ws://127.0.0.1:1/x", verdictSchema = 2).sessionId) // new client = new call
    }

    @Test fun v1KeepsRotatingTheIdPerConnect() {
        assertNotEquals("android-x", VaniStreamingClient.sessionIdForConnect("android-x", 1))
    }

    @Test fun newCallGetsANewSessionIdAndEachUserHasItsOwn() {
        val a = VoipCallManager.scorerSessionId("call-1", "bob")
        assertEquals(a, VoipCallManager.scorerSessionId("call-1", "bob"))
        assertNotEquals(a, VoipCallManager.scorerSessionId("call-2", "bob"))
        assertNotEquals(a, VoipCallManager.scorerSessionId("call-1", "alice"))
        val awkward = VoipCallManager.scorerSessionId("0b9e4d3a-7f2c-4b1e-8d55-1a2b3c4d5e6f", "user name/\u00e9@x".repeat(5))
        assertTrue(awkward, Regex("^[A-Za-z0-9._:-]{1,64}$").matches(awkward))
        assertNull(ScoringWireAdapter.validateHandshake(ScoringWireAdapter.buildHandshake(awkward, "none", null, "bob")))
    }

    // ---------------- ack parsing ----------------

    @Test fun restoredLatchAckParses() {
        val a = parseAck(ack())
        assertEquals(LatchInfo.Known(true, true, "impostor", 3L), a.latch)
        assertEquals(true, a.freshWindowRequired)
        assertEquals("vc-call-1-bob", a.sessionId)
    }

    @Test fun cleanAckIsKnownNotLatched() {
        val a = parseAck(ack(latch = """{"active":false,"restored":false,"reason":null,"since_seq":null}""", pol = policy("UNASSESSED", false)))
        assertEquals(LatchInfo.Known(false, false, null, null), a.latch)
    }

    @Test fun latchCanComeFromPolicyAloneAndEitherSourceWins() {
        assertEquals(true, (parseAck(ack(latch = null)).latch as LatchInfo.Known).active) // policy BLOCK, no latch key
        val conflict = parseAck(ack(latch = """{"active":false,"restored":false,"reason":null,"since_seq":null}"""))
        assertTrue("policy says BLOCK/latched, so latched", (conflict.latch as LatchInfo.Known).active)
        val interlockOnly = parseAck(ack(latch = null, pol = policy("CHALLENGE", false, interlock = true)))
        assertTrue((interlockOnly.latch as LatchInfo.Known).active)
    }

    @Test fun malformedOrMissingLatchIsUnknown() {
        val bad = listOf(
            ack(latch = null, pol = null),                                                              // nothing at all
            ack(latch = "null", pol = null),
            ack(latch = "\"yes\"", pol = null),                                                         // not an object
            ack(latch = """{"active":"true","restored":false,"reason":null,"since_seq":null}""", pol = null),
            ack(latch = """{"active":true,"reason":null,"since_seq":null}""", pol = null),              // restored missing
            ack(latch = """{"active":true,"restored":true,"reason":7,"since_seq":null}""", pol = null),
            ack(latch = """{"active":false,"restored":false,"reason":null,"since_seq":null}""", pol = """{"action":"ALLOW"}"""), // policy malformed
            ack(latch = """{"active":false,"restored":false,"reason":null,"since_seq":null}""", pol = "\"BLOCK\"")
        )
        bad.forEachIndexed { i, text -> assertEquals("case $i", LatchInfo.Unknown, parseAck(text).latch) }
    }

    @Test fun policyStateAndResetAckCarryLatch() {
        val ps = ScoringWireAdapter.classify(
            """{"type":"policy_state","epoch":1,"last_seq":0,"fresh_window_required":true,"latch_restored":true,"policy":${policy("BLOCK", true)}}"""
        ) as Event.PolicyState
        assertEquals(LatchInfo.Known(true, true, "impostor", 3L), ps.latch)
        assertEquals(Action.BLOCK, ps.action)
        val ra = ScoringWireAdapter.classify(
            """{"type":"evidence_reset_ack","epoch":2,"fresh_window_required":true,"latch_restored":false,"event_id":"e","policy":${policy("UNASSESSED", false)}}"""
        ) as Event.ResetAck
        assertEquals(LatchInfo.Known(false, false, null, null), ra.latch)
        val noPolicy = ScoringWireAdapter.classify("""{"type":"evidence_reset_ack","epoch":2,"fresh_window_required":true}""") as Event.ResetAck
        assertEquals(LatchInfo.Unknown, noPolicy.latch)
        val badRestored = ScoringWireAdapter.classify(
            """{"type":"policy_state","epoch":1,"last_seq":0,"fresh_window_required":true,"latch_restored":"yes","policy":${policy("BLOCK", true)}}"""
        ) as Event.PolicyState
        assertEquals(LatchInfo.Unknown, badRestored.latch)
    }

    // ---------------- gate ----------------

    @Test fun restoredLatchIsBlockBeforeAnyVerdictOrFreshAudio() {
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, parseAck(ack()).latch)
        assertTrue(g.isLatched()); assertTrue(g.latchWasRestored())
        assertEquals(Action.BLOCK, g.effectiveAction())
        assertNull("no verdict yet", g.lastVerdict())
        assertFalse(g.authorizedAt(0))
        assertEquals("impostor" to 3L, g.latchDetail())
        // fresh valid audio produces a window the server still blocks, and one that claims otherwise never authorizes
        assertFalse(g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-1-bob", latch = true, action = "BLOCK", auth = false)), 10).authorized)
        assertFalse(g.acceptVerdict(verdict(verdictJson(2, 1, "vc-call-1-bob", latch = false, action = "ALLOW", auth = true)), 11).authorized)
        assertEquals(Action.BLOCK, g.effectiveAction())
    }

    @Test fun resetDoesNotClearARestoredLatch() {
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, parseAck(ack()).latch)
        val cmd = g.requestReset("mute")!!
        // even a reset ack that (wrongly) reports no latch cannot release it
        g.onResetAck(cmd.eventId, 2, none)
        assertTrue(g.isLatched()); assertEquals(Action.BLOCK, g.effectiveAction())
        val cmd2 = g.requestReset("gap")!!
        g.onResetAck(cmd2.eventId, 3, null)
        assertFalse(g.acceptVerdict(verdict(verdictJson(1, 3, "vc-call-1-bob")), 5).authorized)
        assertTrue(g.isLatched())
    }

    @Test fun resetAckAndPolicyStateCanRevealALatchTheAckMissed() {
        val g = gate()
        g.bindSession("c", 1, none)
        assertFalse(g.isLatched())
        val cmd = g.requestReset("loss")!!
        g.onResetAck(cmd.eventId, 2, LatchInfo.Known(true, true, "clone", 7))
        assertTrue(g.isLatched()); assertEquals("clone" to 7L, g.latchDetail())
        val g2 = gate()
        g2.bindSession("c", 1, none)
        g2.onPolicyState(1, LatchInfo.Known(true, true, null, null))
        assertTrue(g2.isLatched())
    }

    @Test fun sameCallReconnectKeepsTheLatchEvenIfTheNewAckForgot() {
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, none)
        g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-1-bob", latch = true, action = "BLOCK", auth = false)), 1)
        assertTrue(g.isLatched())
        g.onReconnect()
        assertTrue("latch survives the disconnect", g.isLatched())
        g.bindSession("vc-call-1-bob", 1, none) // e.g. a server restart lost its registry
        assertTrue(g.isLatched()); assertEquals(Action.BLOCK, g.effectiveAction())
        assertFalse(g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-1-bob", latch = false)), 2).authorized)
    }

    @Test fun differentSessionIdIsIsolated() {
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, LatchInfo.Known(true, true, "impostor", 3))
        assertTrue(g.isLatched())
        g.onReconnect()
        g.bindSession("vc-call-2-bob", 1, none) // a genuinely new call
        assertFalse(g.isLatched()); assertFalse(g.latchWasRestored())
        assertEquals(Action.UNASSESSED, g.effectiveAction())
        assertTrue(g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-2-bob")), 3).authorized)
        // a brand-new gate (new call object) never inherits anything
        val fresh = gate(); fresh.bindSession("vc-call-9-bob", 1, none)
        assertFalse(fresh.isLatched())
    }

    @Test fun unknownLatchFailsClosedUntilAWellFormedVerdictStatesIt() {
        for (text in listOf(ack(latch = null, pol = null), ack(latch = "\"x\"", pol = null))) {
            val g = gate()
            g.bindSession("vc-call-1-bob", 1, parseAck(text).latch)
            assertTrue(g.isLatchUnknown())
            assertFalse(g.authorizedAt(0))
            assertEquals(Action.UNASSESSED, g.effectiveAction())
        }
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, LatchInfo.Unknown)
        // a verdict carries policy.latch (required by the schema): inactive resolves unknown, active latches
        assertTrue(g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-1-bob")), 1).authorized)
        val g2 = gate()
        g2.bindSession("vc-call-1-bob", 1, LatchInfo.Unknown)
        assertFalse(g2.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-1-bob", latch = true, action = "BLOCK", auth = false)), 1).authorized)
        assertTrue(g2.isLatched())
        // a reset reply with missing latch info marks it unknown again; the reset never clears an active latch
        val g3 = gate(); g3.bindSession("c", 1, none)
        val cmd = g3.requestReset("mute")!!
        g3.onResetAck(cmd.eventId, 2, LatchInfo.Unknown)
        assertTrue(g3.isLatchUnknown())
        assertFalse(g3.authorizedAt(0))
    }

    @Test fun wrongSessionVerdictCannotRideARestoredLatchSession() {
        val g = gate()
        g.bindSession("vc-call-1-bob", 1, none)
        assertEquals(InvalidationReason.WRONG_SESSION, g.acceptVerdict(verdict(verdictJson(1, 1, "vc-call-2-bob")), 1).reason)
    }
}
