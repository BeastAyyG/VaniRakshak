package com.vericall

import com.vericall.audio.ScoringWireAdapter
import com.vericall.audio.ScoringWireAdapter.Action
import com.vericall.audio.ScoringWireAdapter.Event
import com.vericall.voip.AudioOrigin
import com.vericall.voip.InvalidationReason
import com.vericall.voip.PcmFrame
import com.vericall.voip.PcmFrameCodec
import com.vericall.voip.PcmFrameSequencer
import com.vericall.voip.RemoteStreamTracker
import com.vericall.voip.VerdictV2Gate
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

/**
 * Client conformance to Agent A's canonical contract verdict-v2.r1
 * (VR-A commit 6f79097). Fixtures are read from A's worktree by absolute path
 * (override with -DVR_A_CONTRACT_DIR=...). A missing directory fails the test:
 * silently skipping would hide the very drift this test exists to catch.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class VerdictV2ContractTest {

    private val dir = File(
        System.getProperty("VR_A_CONTRACT_DIR")
            ?: System.getenv("VR_A_CONTRACT_DIR")
            ?: "D:\\VaniRakshak-Complete\\VR-A\\docs\\contracts\\verdict-v2"
    )

    private fun fixture(id: String): JSONObject {
        val f = File(dir, "fixtures/$id.json")
        assertTrue("A's fixture missing: $f", f.isFile)
        return JSONObject(f.readText(Charsets.UTF_8))
    }

    private fun allFixtures() = (1..10).map { fixture("A%02d".format(it)) }
    private fun steps(fx: JSONObject): List<JSONObject> =
        (0 until fx.getJSONArray("steps").length()).map { fx.getJSONArray("steps").getJSONObject(it) }

    /** Dotted-path read: "acoustic.status". */
    private fun at(j: JSONObject, path: String): Any? {
        var cur: Any? = j
        for (p in path.split(".")) {
            cur = (cur as? JSONObject)?.opt(p) ?: return null
            if (cur === JSONObject.NULL) return null
        }
        return cur
    }

    private fun merge(base: JSONObject, over: JSONObject) {
        for (k in over.keys()) {
            val ov = over.get(k)
            val bv = base.opt(k)
            if (ov is JSONObject && bv is JSONObject) merge(bv, ov) else base.put(k, ov)
        }
    }

    // ---------------- A's fixtures ----------------

    @Test fun allTenFixturesAreRevisionR1() {
        val fx = allFixtures()
        assertEquals(10, fx.size)
        fx.forEachIndexed { i, f ->
            assertEquals("A%02d".format(i + 1), f.getString("fixture_id"))
            assertEquals(ScoringWireAdapter.CONTRACT_REVISION, f.getString("contract_revision"))
        }
    }

    @Test fun everyClientParseExpectationHolds() {
        var n = 0
        for (fx in allFixtures()) for (s in steps(fx)) {
            if (s.getString("kind") != "client_parse") continue
            n++
            val msg = s.get("message").toString()
            val now = if (s.has("now_ms") && !s.isNull("now_ms")) s.getLong("now_ms") else null
            val v = ScoringWireAdapter.clientView(msg, now)
            val exp = s.getJSONObject("expect")
            val tag = "${fx.getString("fixture_id")}/${s.getString("name")}"
            for (k in exp.keys()) {
                val want = exp.opt(k).let { if (it === JSONObject.NULL) null else it }
                when (k) {
                    "schema_version" -> assertEquals(tag, (want as Int), v.schemaVersion)
                    "acoustic.status" -> assertEquals(tag, want, v.acousticStatus)
                    "acoustic.reason" -> assertEquals(tag, want, v.acousticReason)
                    "acoustic.score" -> assertEquals(tag, want, v.acousticScore)
                    "identity.status" -> assertEquals(tag, want, v.identityStatus)
                    "authorized" -> assertEquals(tag, want, v.authorized)
                    "expired" -> assertEquals(tag, want, v.expired)
                    "action" -> assertEquals(tag, want, v.action)
                    "none" -> assertEquals(tag, want, v.none)
                    // A's reference runner reports a Python KeyError; the Kotlin parser names the field.
                    "parse_error" -> assertTrue("$tag: ${v.parseError}", v.parseError!!.startsWith("malformed_v2_verdict:"))
                    else -> throw AssertionError("$tag: unhandled expectation key $k")
                }
            }
        }
        assertEquals("client_parse steps in A05, A06 (2), A10 (2)", 5, n)
    }

    /** Rebuild a full envelope from each evidence step's expected blocks and parse it with B's parser. */
    @Test fun everyEvidenceExpectationParsesAndNeverReassuresWithoutAcoustic() {
        val template = steps(fixture("A10")).first { it.optString("name") == "fresh_verdict_authorized" }
            .getJSONObject("message").toString()
        var n = 0
        for (fx in allFixtures()) for (s in steps(fx)) {
            if (s.getString("kind") != "evidence") continue
            n++
            val exp = s.getJSONObject("expect")
            val env = JSONObject(template)
            exp.optJSONObject("acoustic")?.let { merge(env.getJSONObject("acoustic"), it) }
            exp.optJSONObject("identity")?.let { merge(env.getJSONObject("identity"), it) }
            exp.optJSONObject("policy")?.let { merge(env.getJSONObject("policy"), it) }
            val tag = "${fx.getString("fixture_id")}/${s.getString("name")}"
            val ev = ScoringWireAdapter.classify(env.toString())
            assertTrue("$tag -> $ev", ev is Event.Verdict)
            val v = (ev as Event.Verdict).verdict
            at(exp, "acoustic.status")?.let { assertEquals(tag, it, v.acoustic.status.name.lowercase()) }
            if (exp.optJSONObject("acoustic")?.has("score") == true) {
                val want = at(exp, "acoustic.score") as Number?
                if (want == null) assertNull(tag, v.acoustic.score) else assertEquals(tag, want.toDouble(), v.acoustic.score!!, 1e-9)
            }
            at(exp, "acoustic.reason")?.let { assertEquals(tag, it, v.acoustic.reason) }
            at(exp, "identity.status")?.let { assertEquals(tag, it, v.identity.status) }
            at(exp, "policy.action")?.let { assertEquals(tag, it, v.policy.action.name) }
            if (v.acoustic.status != ScoringWireAdapter.AcousticStatus.AVAILABLE) {
                assertNull(tag, v.acoustic.score)
                assertFalse("$tag: no acoustic evidence must never authorize", ScoringWireAdapter.isAuthorizing(v))
            }
        }
        assertTrue("evidence steps seen: $n", n >= 30)
    }

    @Test fun handshakeAndNegotiationFixturesMatchClientPreflight() {
        var n = 0
        for (fx in allFixtures()) for (s in steps(fx)) {
            val kind = s.getString("kind")
            if (kind != "handshake" && kind != "negotiate") continue
            val exp = s.getJSONObject("expect")
            val input = s.getJSONObject("input") // not re-serialized: 16000.0 must stay a double
            if (kind == "handshake" && !input.has("protocol")) input.put("protocol", JSONObject().put("verdict_schema", 2))
            val live = (s.optJSONArray("live_session_ids") ?: JSONArray()).let { a -> (0 until a.length()).map { a.getString(it) }.toSet() }
            val anchor = !s.isNull("anchor_user_id") && s.has("anchor_user_id")
            val tag = "${fx.getString("fixture_id")}/${s.getString("name")}"
            n++
            val err = if (kind == "negotiate") ScoringWireAdapter.validateSchema(input) else ScoringWireAdapter.validateHandshake(input, anchor, live)
            when {
                exp.has("error") -> {
                    assertNotNull(tag, err)
                    assertEquals(tag, exp.getString("error"), err!!.first)
                    assertEquals(tag, exp.getString("field"), err.second)
                }
                kind == "negotiate" -> {
                    assertNull(tag, err)
                    val schema = input.optJSONObject("protocol")?.optInt("verdict_schema", 1) ?: 1
                    assertEquals(tag, exp.getInt("schema"), schema)
                }
                else -> { // ok: target resolution
                    assertNull(tag, err)
                    val mode = input.optJSONObject("target")?.optString("mode") ?: "none"
                    val sel = if (mode == "none" || !input.has("target")) "none" else mode
                    assertEquals(tag, exp.getString("target.selection"), sel)
                }
            }
        }
        assertTrue("handshake/negotiate steps seen: $n", n >= 15)
    }

    @Test fun resetOpsInFixturesProduceWellFormedEvents() {
        var n = 0
        for (fx in allFixtures()) for (s in steps(fx)) {
            val ops = s.optJSONArray("ops") ?: continue
            for (i in 0 until ops.length()) {
                val op = ops.getJSONObject(i)
                if (op.optString("op") != "reset") continue
                n++
                val j = ScoringWireAdapter.buildEvidenceReset(op.getString("event_id"), op.getLong("epoch"), op.getString("reason"), "peer-a")
                assertEquals("evidence_reset", j.getString("type"))
                assertEquals(op.getString("event_id"), j.getString("event_id"))
                assertEquals(op.getLong("epoch"), j.getLong("epoch"))
                assertEquals("peer-a", j.getString("peer_id"))
            }
        }
        assertTrue(n >= 3)
    }

    // ---------------- handshake, ack, builders ----------------

    @Test fun v2HandshakeIsOptInStrictAndCarriesPeerUnderTarget() {
        val h = ScoringWireAdapter.buildHandshake("android-123", "none", null, "bob", "voip:bob")
        assertEquals(2, h.getJSONObject("protocol").getInt("verdict_schema"))
        assertEquals(16000, h.getInt("sample_rate"))
        assertEquals("none", h.getJSONObject("target").getString("mode"))
        assertEquals("bob", h.getJSONObject("target").getString("peer_id"))
        assertFalse("legacy claim must not be sent", h.has("claimed_identity"))
        assertNull(ScoringWireAdapter.validateHandshake(h))
        val explicit = ScoringWireAdapter.buildHandshake("s", "explicit", "enrolled-1", null)
        assertEquals("enrolled-1", explicit.getJSONObject("target").getString("user_id"))
        assertFalse(explicit.getJSONObject("target").has("peer_id"))
        // a legacy-style handshake would be refused by the server
        val legacy = JSONObject().put("sample_rate", 16000).put("claimed_identity", "x").put("protocol", JSONObject().put("verdict_schema", 2))
        assertEquals("invalid_handshake" to "target", ScoringWireAdapter.validateHandshake(legacy))
    }

    @Test fun ackV2VersusOldServer() {
        val v2 = ScoringWireAdapter.classify(
            """{"type":"session_ack","session_id":"s1","verdict_schema":2,"contract_revision":"verdict-v2.r1","epoch":1,"required_sample_rate":16000}"""
        ) as Event.Ack
        assertEquals(2, v2.verdictSchema); assertEquals(1L, v2.epoch); assertEquals(16000, v2.requiredSampleRate)
        val old = ScoringWireAdapter.classify("""{"type":"session_ack","session_id":"s1"}""") as Event.Ack
        assertNull(old.verdictSchema)
    }

    @Test fun controlEventsAndErrorsClassify() {
        assertTrue(ScoringWireAdapter.classify("""{"type":"evidence_reset_ack","epoch":2,"fresh_window_required":true,"policy":{"action":"UNASSESSED"},"event_id":"r1"}""") is Event.ResetAck)
        assertTrue(ScoringWireAdapter.classify("""{"type":"policy_state","epoch":2,"last_seq":1,"fresh_window_required":true,"policy":{"action":"BLOCK"}}""") is Event.PolicyState)
        assertEquals("late", (ScoringWireAdapter.classify("""{"type":"event_rejected","reason":"late","event_id":"x","epoch":1}""") as Event.Rejected).reason)
        assertEquals("sample_rate_unsupported", (ScoringWireAdapter.classify("""{"type":"error","code":"sample_rate_unsupported","field":"sample_rate"}""") as Event.Error).code)
        assertTrue(ScoringWireAdapter.classify("""{"type":"evidence_reset_ack","fresh_window_required":true}""") is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify("""{"type":"session_closed"}""") === Event.SessionClosed)
    }

    @Test fun evidenceResetBuilderRejectsBadInputAndDropsNonFiniteTimestamp() {
        val j = ScoringWireAdapter.buildEvidenceReset("rst-1", 3, "loss", null, Double.NaN)
        assertFalse(j.has("client_ts_ms")); assertFalse(j.has("peer_id"))
        assertEquals(12.5, ScoringWireAdapter.buildEvidenceReset("rst-1", 3, "gap", "p", 12.5).getDouble("client_ts_ms"), 0.0)
        try { ScoringWireAdapter.buildEvidenceReset("rst-1", 3, "bogus", null); throw AssertionError("reason") } catch (e: IllegalArgumentException) {}
        try { ScoringWireAdapter.buildEvidenceReset("bad id!", 3, "gap", null); throw AssertionError("id") } catch (e: IllegalArgumentException) {}
    }

    // ---------------- verdict parsing ----------------

    private fun verdictJson(
        seq: Long = 1, epoch: Long = 1, session: String = "s1", peer: String? = "bob", action: String = "ALLOW",
        authorizes: Boolean = true, accStatus: String = "available", score: String = "0.0474", reason: String = "null",
        latch: Boolean = false, issued: Long = 1_000_000, expires: Long = 1_003_000, window: String = "16000"
    ) = """{"type":"verdict","schema_version":2,"contract_revision":"verdict-v2.r1","session_id":"$session","seq":$seq,"epoch":$epoch,
        "freshness":{"mode":"live","issued_at_ms":$issued,"expires_at_ms":$expires,"ttl_ms":3000,"ttl_provisional":true,
          "audio_window":{"samples":64640,"sample_rate":$window,"duration_ms":4040}},
        "acoustic":{"status":"$accStatus","score":$score,"score_kind":"cm_logistic_uncalibrated","calibrated":false,"cm_llr":null,
          "label":null,"label_reason":"no_approved_boundary","quality":null,"reason":$reason,
          "provenance":{"detector":"d","kind":"trained","calibration":"provisional_uncalibrated"}},
        "identity":{"status":"matched","similarity":0.9,"backend":"real","reason":null,
          "target":{"selection":"none","user_id":null,"peer_id":${if (peer == null) "null" else "\"$peer\""},"peer_verified":false},
          "thresholds":{"match_above":0.5,"mismatch_below":0.1,"provisional":true}},
        "policy":{"action":"$action","window_action":"$action","authorizes":$authorizes,"override":null,"override_reason":null,"reasons":[],
          "latch":{"active":$latch,"reason":null,"since_seq":null,"resolution":null},"interlock_active":false,"challenge_open":false,
          "basis":"legacy_fusion_provisional","thresholds":{"acoustic_challenge_at":null,"provisional":true},"risk_score":1.0},
        "context":{"risk_weight":0.0,"semantic_risk":0.0},
        "legacy":{"risk_score":99.0,"p_spoof":0.99,"tier":"BLOCK","p_spoof_semantics":"legacy_fused_posterior_not_acoustic","metrics":{}},
        "challenge":null,"semantic":null,"receipt_hash":"x"}"""

    private fun verdict(text: String): ScoringWireAdapter.V2Verdict = (ScoringWireAdapter.classify(text) as Event.Verdict).verdict

    @Test fun typedVerdictNeedsNoLegacyFieldsAndIgnoresThem() {
        val noLegacy = JSONObject(verdictJson()).apply { remove("legacy") }.toString()
        assertTrue(ScoringWireAdapter.classify(noLegacy) is Event.Verdict)
        // legacy says BLOCK / p_spoof 0.99; the acoustic block and policy are what B reads
        val v = verdict(verdictJson())
        assertEquals(0.0474, v.acoustic.score!!, 1e-9)
        assertEquals(Action.ALLOW, v.policy.action)
        assertTrue(ScoringWireAdapter.isAuthorizing(v))
    }

    @Test fun unavailableOrSimulatedAcousticHasNullScoreAndNeverAuthorizes() {
        for (st in listOf("unavailable", "simulated")) {
            val v = verdict(verdictJson(accStatus = st, score = "null", reason = "\"silence\""))
            assertNull(v.acoustic.score)
            assertFalse("ALLOW + authorizes:true must still not authorize without acoustic", ScoringWireAdapter.isAuthorizing(v))
            // a score on an unavailable window is a contract violation
            assertTrue(ScoringWireAdapter.classify(verdictJson(accStatus = st, score = "0.2", reason = "\"silence\"")) is Event.Malformed)
        }
        assertTrue(ScoringWireAdapter.classify(verdictJson(score = "null")) is Event.Malformed) // available needs a score
    }

    @Test fun outOfRangeAndNonFiniteScoresAreMalformed() {
        for (bad in listOf("1.01", "-0.01", "\"NaN\"", "\"0.5\"", "true", "1e999")) {
            val e = ScoringWireAdapter.classify(verdictJson(score = bad))
            assertTrue("score=$bad -> $e", e is Event.Malformed)
        }
        assertTrue(ScoringWireAdapter.classify(verdictJson(score = "0")) is Event.Verdict)
        assertTrue(ScoringWireAdapter.classify(verdictJson(score = "1")) is Event.Verdict)
    }

    @Test fun structuralViolationsAreMalformed() {
        assertTrue(ScoringWireAdapter.classify(verdictJson(window = "8000")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson(action = "MAYBE")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson().replace("\"seq\":1", "\"seq\":0")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson().replace("\"seq\":1", "\"seq\":1.0")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson().replace("verdict-v2.r1", "verdict-v2.r9")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson().replace("\"label\":null", "\"label\":\"clone\"")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify(verdictJson().replace("\"mode\":\"live\"", "\"mode\":\"live\",\"x\":1").replace("\"expires_at_ms\":1003000", "\"expires_at_ms\":null")) is Event.Malformed)
        assertTrue(ScoringWireAdapter.classify("""{"type":"verdict","schema_version":2}""") is Event.Malformed)
    }

    // ---------------- gate: session, peer, seq, epoch, expiry, latch ----------------

    private fun gate(peer: String? = "bob"): VerdictV2Gate =
        VerdictV2Gate(peer, newId = { "id" + (counter++) }).also { it.bindSession("s1", 1, ScoringWireAdapter.LatchInfo.Known(false, false, null, null)) }
    private var counter = 0

    @Test fun acceptsThenRejectsDuplicateLateWrongSessionWrongPeer() {
        val g = gate()
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 1)), 100).accepted)
        assertEquals(InvalidationReason.DUPLICATE_OR_LATE, g.acceptVerdict(verdict(verdictJson(seq = 1)), 110).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 3)), 120).accepted)
        assertEquals(InvalidationReason.DUPLICATE_OR_LATE, g.acceptVerdict(verdict(verdictJson(seq = 2)), 130).reason)
        assertEquals(InvalidationReason.WRONG_SESSION, g.acceptVerdict(verdict(verdictJson(seq = 4, session = "other")), 140).reason)
        assertEquals(InvalidationReason.WRONG_PEER, g.acceptVerdict(verdict(verdictJson(seq = 4, peer = "mallory")), 140).reason)
        assertEquals(InvalidationReason.WRONG_PEER, g.acceptVerdict(verdict(verdictJson(seq = 4, peer = null)), 140).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 4)), 150).accepted)
        // a rejected event never refreshes: last accepted is seq 4
        assertEquals(4L, g.lastVerdict()!!.seq)
        // without an expected peer, any echoed peer is wrong
        val g2 = gate(null)
        assertEquals(InvalidationReason.WRONG_PEER, g2.acceptVerdict(verdict(verdictJson(peer = "bob")), 1).reason)
        assertTrue(g2.acceptVerdict(verdict(verdictJson(peer = null)), 1).accepted)
    }

    @Test fun epochMustMatchAndOldEpochIsLate() {
        val g = gate()
        assertEquals(InvalidationReason.EPOCH_AHEAD, g.acceptVerdict(verdict(verdictJson(epoch = 2)), 1).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 1, epoch = 1)), 1).accepted)
        g.requestReset("mute")
        g.onResetAck(null, 2)
        assertEquals(InvalidationReason.STALE_EPOCH, g.acceptVerdict(verdict(verdictJson(seq = 2, epoch = 1)), 5).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 2, epoch = 2)), 6).accepted)
    }

    @Test fun expiryUsesServerTtlOnTheLocalClock() {
        val g = gate()
        val d = g.acceptVerdict(verdict(verdictJson(issued = 1_000_000, expires = 1_003_000)), 50_000)
        assertTrue(d.authorized)
        assertEquals(53_000L, g.expiresAtLocalMs())
        assertTrue(g.authorizedAt(52_999))
        assertFalse("authorizes nothing at or after expires_at_ms", g.authorizedAt(53_000))
        // already expired when it arrives: accepted for display, never authorizing
        val g2 = gate()
        assertFalse(g2.acceptVerdict(verdict(verdictJson(issued = 1_000_000, expires = 1_000_000)), 7).authorized)
    }

    @Test fun latchIsStickyEvenIfLaterVerdictClaimsNone() {
        val g = gate()
        assertFalse(g.acceptVerdict(verdict(verdictJson(seq = 1, action = "BLOCK", authorizes = false, latch = true)), 1).authorized)
        assertTrue(g.isLatched())
        val d = g.acceptVerdict(verdict(verdictJson(seq = 2, action = "ALLOW", authorizes = true, latch = false)), 2)
        assertTrue(d.accepted)
        assertFalse("latch holds until authoritative resolution (none exists in r1)", d.authorized)
        // a reset does not clear the latch
        g.requestReset("replacement"); g.onResetAck(null, 2)
        assertTrue(g.isLatched())
        assertFalse(g.acceptVerdict(verdict(verdictJson(seq = 3, epoch = 2)), 3).authorized)
    }

    @Test fun policyAuthorizesFalseOrChallengeNeverAuthorizes() {
        val g = gate()
        assertFalse(g.acceptVerdict(verdict(verdictJson(seq = 1, authorizes = false)), 1).authorized)
        assertFalse(g.acceptVerdict(verdict(verdictJson(seq = 2, action = "CHALLENGE", authorizes = true)), 1).authorized)
        assertFalse(g.acceptVerdict(verdict(verdictJson(seq = 3, action = "UNASSESSED", authorizes = false)), 1).authorized)
    }

    // ---------------- reset behaviour ----------------

    @Test fun everyResetReasonStopsTheOldVerdictAuthorizing() {
        for (reason in listOf("mute", "gap", "loss", "replacement", "reconnect", "call_end")) {
            val g = gate()
            assertTrue(g.acceptVerdict(verdict(verdictJson()), 10).authorized)
            if (reason == "reconnect") g.onReconnect() else assertNotNull(g.requestReset(reason))
            assertFalse("after $reason", g.authorizedAt(11))
            assertNull(g.lastVerdict())
        }
    }

    @Test fun resetFlowRefusesVerdictsUntilAckThenOnlyNewEpoch() {
        val g = gate()
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 1)), 10).authorized)
        val cmd = g.requestReset("mute")!!
        assertEquals(1L, cmd.epoch); assertEquals("mute", cmd.reason); assertEquals("bob", cmd.peerId)
        assertTrue(g.resetPending())
        assertFalse(g.authorizedAt(11))
        // a verdict computed before the server saw the reset
        assertEquals(InvalidationReason.RESET_PENDING, g.acceptVerdict(verdict(verdictJson(seq = 2, epoch = 1)), 12).reason)
        assertNull(g.onResetAck(cmd.eventId, 2))
        assertFalse(g.resetPending())
        assertEquals(2L, g.currentEpoch())
        assertEquals(InvalidationReason.STALE_EPOCH, g.acceptVerdict(verdict(verdictJson(seq = 2, epoch = 1)), 13).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 2, epoch = 2)), 14).authorized)
    }

    @Test fun resetDuringResetIsQueuedAndSentAfterAckWithTheNewEpoch() {
        val g = gate()
        val first = g.requestReset("mute")!!
        assertNull(g.requestReset("gap"))
        val next = g.onResetAck(first.eventId, 2)!!
        assertEquals("gap", next.reason); assertEquals(2L, next.epoch)
        assertNull(g.onResetAck("unrelated", 9)) // wrong event id ignored
        assertTrue(g.resetPending())
        g.onResetAck(next.eventId, 3)
        assertEquals(3L, g.currentEpoch())
    }

    @Test fun lateRejectionTriggersResyncAndCorrectedReset() {
        val g = gate()
        val cmd = g.requestReset("loss")!!
        assertTrue(g.onEventRejected(cmd.eventId, "late"))
        assertFalse(g.authorizedAt(1))
        val again = g.onPolicyState(4)!!
        assertEquals(4L, again.epoch); assertEquals("loss", again.reason)
        assertNull(g.onResetAck(again.eventId, 5)); assertEquals(5L, g.currentEpoch())
        // wrong_peer cannot be repaired by resync: stays failed closed
        val g2 = gate()
        val c2 = g2.requestReset("gap")!!
        assertFalse(g2.onEventRejected(c2.eventId, "wrong_peer"))
        assertTrue(g2.resetPending())
        assertFalse(g2.acceptVerdict(verdict(verdictJson()), 1).accepted)
        // duplicate: server already admitted it
        val g3 = gate()
        val c3 = g3.requestReset("gap")!!
        assertTrue(g3.onEventRejected(c3.eventId, "duplicate"))
        assertNull(g3.onPolicyState(2)); assertFalse(g3.resetPending()); assertEquals(2L, g3.currentEpoch())
    }

    @Test fun reconnectIsANewSessionWithAResetOwed() {
        val g = gate()
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 1)), 10).authorized)
        g.onReconnect()
        assertEquals(InvalidationReason.WRONG_SESSION, g.acceptVerdict(verdict(verdictJson(seq = 2)), 11).reason)
        g.bindSession("s2", 1, ScoringWireAdapter.LatchInfo.Known(false, false, null, null))
        assertTrue(g.takeReconnectResetOwed()); assertFalse(g.takeReconnectResetOwed())
        assertEquals(InvalidationReason.WRONG_SESSION, g.acceptVerdict(verdict(verdictJson(seq = 1, session = "s1")), 12).reason)
        assertTrue(g.acceptVerdict(verdict(verdictJson(seq = 1, session = "s2")), 13).accepted)
    }

    @Test fun revokeClearsAuthorization() {
        val g = gate()
        g.acceptVerdict(verdict(verdictJson()), 1)
        g.revoke()
        assertFalse(g.authorizedAt(2))
    }

    @Test fun streamInvalidationsMapToWireReasons() {
        val m = mapOf(
            InvalidationReason.MUTE to "mute", InvalidationReason.GAP to "gap", InvalidationReason.OVERLAP to "gap",
            InvalidationReason.LOSS to "loss", InvalidationReason.DELIVERY_FAILURE to "loss",
            InvalidationReason.REPLACEMENT to "replacement", InvalidationReason.SOURCE_CHANGED to "replacement",
            InvalidationReason.RECONNECT to "reconnect", InvalidationReason.CALL_END to "call_end"
        )
        for ((k, v) in m) assertEquals(v, VerdictV2Gate.resetReasonFor(k))
        assertNull(VerdictV2Gate.resetReasonFor(InvalidationReason.WRONG_PEER))
        assertNull(VerdictV2Gate.resetReasonFor(InvalidationReason.DUPLICATE_OR_LATE))
    }

    // ---------------- tracker -> reset wiring ----------------

    @Test fun trackerFiresInvalidationOncePerEpisodeWithTheRightReason() {
        val seen = mutableListOf<InvalidationReason>()
        val t = RemoteStreamTracker("c", "bob", freshWindowSamples = 3200)
        t.onInvalidated = { seen += it }
        val s = PcmFrameSequencer()
        fun frame(f: PcmFrame, now: Long) = t.onFrame(PcmFrameCodec.decode(PcmFrameCodec.encode(f)), "c", "bob", now)
        fun pcm(now: Long) = s.next(AudioOrigin.LIVE_MIC, ShortArray(1600) { 5 }, now)
        frame(pcm(100), 100); frame(pcm(200), 200)
        assertTrue(seen.isEmpty())
        frame(s.mutedMarker(AudioOrigin.LIVE_MIC, 300), 300)
        frame(s.mutedMarker(AudioOrigin.LIVE_MIC, 400), 400) // repeated marker: no second reset
        assertEquals(listOf(InvalidationReason.MUTE), seen)
        s.newGeneration()
        frame(pcm(500), 500)
        assertEquals(InvalidationReason.REPLACEMENT, seen.last())
        pcm(600) // lost in transit
        frame(pcm(700), 700)
        assertEquals(InvalidationReason.LOSS, seen.last())
        frame(pcm(800), 800)
        frame(PcmFrame(AudioOrigin.TEST_FEEDER, false, s.currentGeneration, 99, 0, 900, ShortArray(1600)), 900)
        assertEquals(InvalidationReason.SOURCE_CHANGED, seen.first { it == InvalidationReason.SOURCE_CHANGED })
        t.onDeliveryFailure()
        assertEquals(InvalidationReason.DELIVERY_FAILURE, seen.last())
        t.onReconnect()
        assertEquals(InvalidationReason.RECONNECT, seen.last())
        t.end()
        assertEquals(InvalidationReason.CALL_END, seen.last())
    }
}
