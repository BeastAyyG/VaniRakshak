package com.vericall

import com.vericall.audio.ScoringWireAdapter
import com.vericall.audio.ScoringWireAdapter.Event
import com.vericall.audio.ScoringWireAdapter.V2Verdict
import com.vericall.model.RiskLevel
import com.vericall.presentation.EvidenceMapper
import com.vericall.presentation.EvidencePanel
import com.vericall.presentation.EvidenceTracker
import com.vericall.presentation.Tone
import com.vericall.util.VaniRiskBus
import com.vericall.voip.AudioOrigin
import com.vericall.voip.Freshness
import com.vericall.voip.InvalidationReason
import com.vericall.voip.StreamStatus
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
 * What the screens and notifications may say (issue #31). Fixtures are A's verdict-v2.r1
 * fixtures (override the directory with -DVR_A_CONTRACT_DIR). A missing directory fails.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class EvidencePresentationTest {

    private val dir = File(
        System.getProperty("VR_A_CONTRACT_DIR") ?: System.getenv("VR_A_CONTRACT_DIR")
            ?: "D:\\VaniRakshak-Complete\\VR-A\\docs\\contracts\\verdict-v2"
    )

    private fun fixture(id: String): JSONObject {
        val f = File(dir, "fixtures/$id.json")
        assertTrue("A's fixture missing: $f", f.isFile)
        return JSONObject(f.readText(Charsets.UTF_8))
    }

    private fun steps(fx: JSONObject) = (0 until fx.getJSONArray("steps").length()).map { fx.getJSONArray("steps").getJSONObject(it) }

    private fun merge(base: JSONObject, over: JSONObject) {
        for (k in over.keys()) {
            val ov = over.get(k)
            val bv = base.opt(k)
            if (ov is JSONObject && bv is JSONObject) merge(bv, ov) else base.put(k, ov)
        }
    }

    private val template: String by lazy {
        steps(fixture("A10")).first { it.optString("name") == "fresh_verdict_authorized" }.getJSONObject("message").toString()
    }

    /** A fresh authorizing envelope with the given blocks overlaid. */
    private fun envelope(
        acoustic: JSONObject? = null, identity: JSONObject? = null, policy: JSONObject? = null, seq: Long? = null
    ): V2Verdict {
        val env = JSONObject(template)
        acoustic?.let { merge(env.getJSONObject("acoustic"), it) }
        identity?.let { merge(env.getJSONObject("identity"), it) }
        policy?.let { merge(env.getJSONObject("policy"), it) }
        seq?.let { env.put("seq", it) }
        val ev = ScoringWireAdapter.classify(env.toString())
        assertTrue("template must parse: $ev", ev is Event.Verdict)
        return (ev as Event.Verdict).verdict
    }

    private fun j(s: String) = JSONObject(s)

    private val unavailable = { reason: String ->
        j("""{"status":"unavailable","score":null,"cm_llr":null,"reason":"$reason"}""")
    }

    /** No text may carry a percentage, a clone/authenticity claim or a green "verified". */
    private fun assertNoUnsupportedClaim(tag: String, p: EvidencePanel) {
        val all = (listOf(p.stateWord, p.headline, p.acoustic, p.identity, p.policy, p.acousticShort, p.identityShort) +
            listOfNotNull(p.latch, p.note)).joinToString(" | ")
        assertFalse("$tag: percentage in: $all", all.contains('%'))
        for (bad in listOf("deepfake", "verified", "Authentic voice", "AI voice", "detected", "impersonation", "spliced", "p_spoof")) {
            assertFalse("$tag: '$bad' in: $all", all.contains(bad, ignoreCase = true))
        }
        // "clone" only ever appears negated ("is not a voice clone", "not a clone finding")
        Regex("clone", RegexOption.IGNORE_CASE).findAll(all).forEach {
            val before = all.substring(maxOf(0, it.range.first - 24), it.range.first)
            assertTrue("$tag: unnegated clone in: $all", before.contains("not a"))
        }
        assertFalse("$tag: a non-ALLOW or non-authorizing panel must not read as allow", !p.authorizes && p.stateWord.startsWith("ALLOW"))
        assertTrue("$tag: icon is part of the text", p.icon.isNotBlank())
    }

    // ------------------------------------------------------------------ A fixtures, data-driven

    @Test fun everyFixtureEvidenceStepRendersWithoutUnsupportedClaims() {
        var n = 0
        for (i in 1..10) {
            val fx = fixture("A%02d".format(i))
            for (s in steps(fx)) {
                if (s.getString("kind") != "evidence") continue
                val exp = s.getJSONObject("expect")
                val v = envelope(exp.optJSONObject("acoustic"), exp.optJSONObject("identity"), exp.optJSONObject("policy"))
                val tag = "${fx.getString("fixture_id")}/${s.getString("name")}"
                // authorized exactly as B's gate would say it for a fresh, unlatched window
                val authorized = ScoringWireAdapter.isAuthorizing(v)
                val p = EvidenceMapper.fromVerdict(v, authorized)
                n++
                assertNoUnsupportedClaim(tag, p)
                assertEquals(tag, authorized, p.authorizes)
                if (v.acoustic.status != ScoringWireAdapter.AcousticStatus.AVAILABLE) {
                    assertFalse("$tag: no acoustic evidence never authorizes", p.authorizes)
                    assertTrue("$tag: acoustic line names unavailability or simulation: ${p.acoustic}",
                        p.acoustic.startsWith("unavailable") || p.acoustic.startsWith("SIMULATED"))
                    assertFalse("$tag: no score is shown", Regex("\\d\\.\\d{3}").containsMatchIn(p.acoustic))
                }
                when (v.policy.action) {
                    ScoringWireAdapter.Action.BLOCK -> assertEquals(tag, "BLOCK", p.stateWord)
                    ScoringWireAdapter.Action.CHALLENGE -> assertEquals(tag, "CHALLENGE", p.stateWord)
                    ScoringWireAdapter.Action.UNASSESSED -> assertEquals(tag, "NOT ASSESSED", p.stateWord)
                    else -> {}
                }
            }
        }
        assertTrue("evidence steps seen: $n", n >= 30)
    }

    // ------------------------------------------------------------------ acoustic

    @Test fun lowSpoofScoreIsNotProofAndNeverGreen() {
        val v = envelope(j("""{"status":"available","score":0.0474,"cm_llr":3.0,"reason":null}"""),
            policy = j("""{"action":"ALLOW","window_action":"ALLOW","authorizes":true}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = true)
        assertEquals("ALLOW (no proof)", p.stateWord)
        assertEquals(Tone.NEUTRAL, p.tone)
        assertTrue(p.acoustic, p.acoustic.contains("not proof of authenticity"))
        assertTrue(p.acoustic, p.acoustic.contains("uncalibrated"))
        assertTrue(p.acoustic, p.acoustic.contains("0.047"))
        assertTrue(p.policy, p.policy.contains("does not prove the caller is genuine"))
        assertNoUnsupportedClaim("low score", p)
    }

    @Test fun highScoreWithAllowPolicyIsNotAClonePercentageEither() {
        val v = envelope(j("""{"status":"available","score":0.97,"cm_llr":-3.5,"reason":null}"""),
            policy = j("""{"action":"CHALLENGE","window_action":"CHALLENGE","authorizes":false}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = false)
        assertEquals("CHALLENGE", p.stateWord)
        assertEquals(Tone.CAUTION, p.tone)
        assertFalse(p.acoustic.contains("%"))
        assertFalse(p.acoustic.contains("clone", ignoreCase = true))
        assertNoUnsupportedClaim("high score", p)
    }

    @Test fun insufficientSpeechPoorAudioSilenceStubAndNoWindowAreNamedAndNeverAuthorize() {
        val cases = mapOf(
            "insufficient_speech" to "not enough speech",
            "poor_audio_quality" to "audio quality too poor",
            "silence" to "silent",
            "stub_detector" to "placeholder",
            "no_window" to "no audio window",
            "detector_nonfinite" to "unusable"
        )
        for ((reason, words) in cases) {
            val v = envelope(unavailable(reason), policy = j("""{"action":"UNASSESSED","window_action":"UNASSESSED","authorizes":false}"""))
            val p = EvidenceMapper.fromVerdict(v, ScoringWireAdapter.isAuthorizing(v))
            assertTrue("$reason: ${p.acoustic}", p.acoustic.contains(words))
            assertEquals("NOT ASSESSED", p.stateWord)
            assertFalse(p.authorizes)
            assertNoUnsupportedClaim(reason, p)
        }
    }

    @Test fun allowActionWithoutAcousticEvidenceDoesNotAuthorize() {
        val v = envelope(unavailable("silence"), policy = j("""{"action":"ALLOW","window_action":"ALLOW","authorizes":true}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = false)
        assertEquals("NOT AUTHORIZING", p.stateWord)
        assertTrue(p.policy, p.policy.contains("no acoustic evidence"))
        assertFalse(p.authorizes)
    }

    @Test fun simulatedEvidenceIsLabelledSimulated() {
        val v = envelope(j("""{"status":"simulated","score":null,"cm_llr":null,"reason":"stub_detector"}"""),
            identity = j("""{"status":"simulated","similarity":null,"backend":"synthetic"}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = false)
        assertTrue(p.acoustic, p.acoustic.startsWith("SIMULATED"))
        assertTrue(p.identity, p.identity.startsWith("SIMULATED"))
        assertEquals("Simulated", p.acousticShort)
        assertEquals("Simulated", p.identityShort)
        assertTrue(p.note.toString(), p.note!!.contains("SIMULATED"))
        assertFalse(p.authorizes)
        assertNoUnsupportedClaim("simulated", p)
    }

    @Test fun syntheticIdentityBackendIsLabelledSimulatedEvenIfStatusLooksReal() {
        val v = envelope(identity = j("""{"status":"matched","similarity":0.95,"backend":"synthetic"}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = true)
        assertTrue(p.identity, p.identity.startsWith("SIMULATED"))
        assertFalse(p.identity.contains("0.95"))
    }

    // ------------------------------------------------------------------ identity

    @Test fun mismatchIsAnIdentityStatementNotACloneClaim() {
        val v = envelope(identity = j("""{"status":"mismatched","similarity":0.05}"""),
            policy = j("""{"action":"ALLOW","window_action":"ALLOW","authorizes":true}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = true)
        assertTrue(p.identity, p.identity.contains("does not match the selected target"))
        assertTrue(p.identity, p.identity.contains("not a voice clone"))
        assertEquals("Differs from target", p.identityShort)
        // identity alone does not change the policy state word
        assertEquals("ALLOW (no proof)", p.stateWord)
        assertFalse(p.acoustic.contains("clone", ignoreCase = true))
        assertNoUnsupportedClaim("mismatch", p)
    }

    @Test fun matchedIsIdentityOnlyAndDoesNotAuthenticate() {
        val v = envelope(identity = j("""{"status":"matched","similarity":0.93}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = true)
        assertTrue(p.identity, p.identity.contains("identity only"))
        assertTrue(p.identity, p.identity.contains("nothing about whether the audio is genuine"))
        assertEquals("Matches target", p.identityShort)
        assertNoUnsupportedClaim("matched", p)
    }

    @Test fun inconclusiveUnenrolledNoTargetAndUnavailableIdentityAreDistinct() {
        fun id(status: String) = EvidenceMapper.fromVerdict(
            envelope(identity = j("""{"status":"$status","similarity":null,"reason":null}""")), true
        )
        assertEquals("Inconclusive", id("inconclusive").identityShort)
        assertEquals("Not enrolled", id("unenrolled").identityShort)
        assertEquals("No target", id("no_target").identityShort)
        assertEquals("Unavailable", id("unavailable").identityShort)
        assertTrue(id("unenrolled").identity.contains("nothing was compared"))
        assertTrue(id("no_target").identity.contains("nothing was compared"))
    }

    @Test fun serverTextIsDataNotMarkup() {
        val v = envelope(identity = j("""{"status":"unavailable","similarity":null,"reason":"x\u0007\ny ${"z".repeat(200)}"}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = false)
        assertFalse(p.identity.any { it.isISOControl() })
        assertTrue(p.identity.length < 120)
    }

    // ------------------------------------------------------------------ policy, reasons, window action

    @Test fun reasonsAndWindowActionComeFromThePolicyBlock() {
        val v = envelope(policy = j("""{"action":"CHALLENGE","window_action":"BLOCK","authorizes":false,"reasons":["acoustic_suspicion","context"]}"""))
        val p = EvidenceMapper.fromVerdict(v, authorized = false)
        assertTrue(p.policy, p.policy.contains("Latest window alone: BLOCK"))
        assertTrue(p.policy, p.policy.contains("Reasons: acoustic_suspicion, context"))
        assertEquals("CHALLENGE", p.stateWord)
    }

    // ------------------------------------------------------------------ tracker: latch, expiry, reset, malformed, reconnect

    private fun activeTracker() = EvidenceTracker().also { it.onCallActive(true) }

    @Test fun noCallShowsNothingAndEventsAfterTheCallEndedAreIgnored() {
        val t = EvidenceTracker()
        assertEquals("NO CALL", t.panel.stateWord)
        val v = envelope()
        assertEquals("NO CALL", t.onVerdict(v, true, null).stateWord)
        t.onCallActive(true)
        t.onVerdict(v, true, null)
        assertEquals("NO CALL", t.onCallActive(false).stateWord)
        assertEquals("NO CALL", t.onVerdict(v, true, null).stateWord)
    }

    @Test fun callStartsCollectingNotReassuring() {
        val p = activeTracker().panel
        assertEquals("COLLECTING", p.stateWord)
        assertFalse(p.authorizes)
        assertTrue(p.acoustic, p.acoustic.startsWith("unavailable"))
        assertNoUnsupportedClaim("collecting", p)
    }

    @Test fun restoredLatchShowsBlockBeforeAnyVerdict() {
        val t = activeTracker()
        val p = t.onLatch(isLatched = true, wasRestored = true, isUnknown = false, reason = "decisive_speaker_mismatch")
        assertEquals("BLOCK", p.stateWord)
        assertEquals(Tone.ALERT, p.tone)
        assertTrue(p.latch!!, p.latch!!.contains("restored by the server after a reconnect, before any new audio"))
        assertTrue(p.latch!!, p.latch!!.contains("cannot be released from this phone"))
        assertFalse(p.authorizes)
        assertNoUnsupportedClaim("restored latch", p)
    }

    @Test fun latchSurvivesFreshAllowVerdictsRejectionsResetsAndReconnects() {
        val t = activeTracker()
        t.onLatch(true, false, false, null)
        val allow = envelope()
        assertEquals("BLOCK", t.onVerdict(allow, true, AudioOrigin.LIVE_MIC).stateWord)
        assertFalse(t.panel.authorizes)
        assertEquals("BLOCK", t.onRejected(InvalidationReason.EXPIRED).stateWord)
        assertEquals("BLOCK", t.onRejected(InvalidationReason.MALFORMED_VERDICT).stateWord)
        assertEquals("BLOCK", t.onInvalidated("reconnect").stateWord)
        assertEquals("BLOCK", t.onLegacyOnly().stateWord)
        assertEquals("BLOCK", t.onUnavailable("backend unreachable").stateWord)
        assertEquals("BLOCK", t.onLatch(false, false, false, null).stateWord) // a later "not latched" ack does not clear it
        assertTrue(t.panel.latch!!.contains("latched"))
        // only the end of the call clears it, and a new call starts clean
        assertEquals("NO CALL", t.onCallActive(false).stateWord)
        assertEquals("COLLECTING", t.onCallActive(true).stateWord)
    }

    @Test fun latchInsideAVerdictAlsoHolds() {
        val t = activeTracker()
        val v = envelope(policy = j("""{"action":"BLOCK","window_action":"BLOCK","authorizes":false,
            "latch":{"active":true,"reason":"clone_rule","since_seq":3,"resolution":null},"interlock_active":true}"""))
        val p = t.onVerdict(v, false, AudioOrigin.LIVE_MIC)
        assertEquals("BLOCK", p.stateWord)
        assertTrue(p.latch!!, p.latch!!.contains("since window 3"))
        // later windows that say ALLOW do not release it
        assertEquals("BLOCK", t.onVerdict(envelope(seq = 4), true, AudioOrigin.LIVE_MIC).stateWord)
    }

    @Test fun expiredEvidenceLeavesNoReassuringVerdict() {
        val t = activeTracker()
        assertEquals("ALLOW (no proof)", t.onVerdict(envelope(), true, AudioOrigin.LIVE_MIC).stateWord)
        val p = t.onRejected(InvalidationReason.EXPIRED)
        assertEquals("EXPIRED", p.stateWord)
        assertFalse(p.authorizes)
        assertFalse(p.policy.contains("ALLOW"))
        assertTrue(p.acoustic, p.acoustic.contains("expired"))
        assertNoUnsupportedClaim("expired", p)
    }

    @Test fun everyRefusalReasonDropsTheLastVerdict() {
        for (r in InvalidationReason.values()) {
            val t = activeTracker()
            t.onVerdict(envelope(), true, AudioOrigin.LIVE_MIC)
            val p = t.onRejected(r)
            assertFalse("$r", p.authorizes)
            assertFalse("$r leaves a reassuring state: ${p.stateWord}", p.stateWord.startsWith("ALLOW"))
            assertFalse("$r: ${p.policy}", p.policy.contains("server action ALLOW"))
            assertNoUnsupportedClaim(r.name, p)
        }
    }

    @Test fun malformedWrongCallAndStaleEpochAreDiscardedWithAnHonestReason() {
        assertTrue(EvidenceMapper.rejected(InvalidationReason.MALFORMED_VERDICT).headline.contains("unreadable"))
        assertTrue(EvidenceMapper.rejected(InvalidationReason.WRONG_SESSION).headline.contains("different call"))
        assertTrue(EvidenceMapper.rejected(InvalidationReason.WRONG_PEER).headline.contains("different call"))
        assertTrue(EvidenceMapper.rejected(InvalidationReason.STALE_EPOCH).headline.contains("late or out-of-order"))
    }

    @Test fun evidenceResetReturnsToCollectingWithNothingAssessed() {
        val t = activeTracker()
        t.onVerdict(envelope(), true, AudioOrigin.LIVE_MIC)
        for (reason in listOf("mute", "gap", "loss", "replacement", "reconnect", "call_end")) {
            val p = t.onInvalidated(reason)
            assertEquals(reason, "COLLECTING", p.stateWord)
            assertFalse(p.authorizes)
            assertTrue(p.headline.contains(reason))
        }
    }

    @Test fun streamStatusInvalidatedAndWarmingMeanCollectingFreshMeansKeepWhatIsShown() {
        val t = activeTracker()
        t.onVerdict(envelope(), true, AudioOrigin.LIVE_MIC)
        fun st(f: Freshness, r: InvalidationReason? = null) = StreamStatus(
            "c", "bob", f, AudioOrigin.LIVE_MIC, 1, 1, 1, 0, 0, r, null, null
        )
        assertEquals("ALLOW (no proof)", t.onStream(st(Freshness.FRESH)).stateWord)
        assertEquals("COLLECTING", t.onStream(st(Freshness.INVALIDATED, InvalidationReason.GAP)).stateWord)
        assertEquals("COLLECTING", t.onStream(st(Freshness.WARMING)).stateWord)
        assertEquals("COLLECTING", t.onStream(st(Freshness.NO_EVIDENCE)).stateWord)
    }

    @Test fun unknownLatchStateIsNotReassuring() {
        val t = activeTracker()
        val p = t.onLatch(isLatched = false, wasRestored = false, isUnknown = true, reason = null)
        assertEquals("INTERLOCK UNKNOWN", p.stateWord)
        assertFalse(p.authorizes)
        // a well-formed verdict states the latch and ends "unknown"
        assertEquals("ALLOW (no proof)", t.onVerdict(envelope(), true, AudioOrigin.LIVE_MIC).stateWord)
    }

    @Test fun testFeederIsLabelled() {
        val p = activeTracker().onVerdict(envelope(), true, AudioOrigin.TEST_FEEDER)
        assertTrue(p.note!!, p.note!!.contains("TEST FEEDER"))
    }

    @Test fun relayedAudioIsNotClaimedAsWhatThePhonePlays() {
        val p = activeTracker().onVerdict(envelope(), true, AudioOrigin.LIVE_MIC)
        assertTrue(p.note!!, p.note!!.contains("not confirmed to be what this phone plays"))
    }

    // ------------------------------------------------------------------ legacy and old servers

    @Test fun legacyOnlyServerShowsAcousticUnavailableAndNeverAuthorizes() {
        val t = activeTracker()
        val p = t.onLegacyOnly()
        assertEquals("NOT ASSESSED", p.stateWord)
        assertTrue(p.acoustic, p.acoustic.contains("legacy fields only"))
        assertFalse(p.authorizes)
        assertNoUnsupportedClaim("legacy only", p)
    }

    private fun legacySnap(tier: String?, risk: Int, synth: Int, match: Int, interlock: Boolean = false, server: Boolean = true,
                           origin: VaniRiskBus.Origin = VaniRiskBus.Origin.UNSPECIFIED, msg: String = "m") =
        VaniRiskBus.Snapshot(
            risk, synth, match, if (tier == "BLOCK") RiskLevel.DANGER else RiskLevel.SAFE, msg, tier = tier,
            serverDriven = server, interlockActive = interlock, origin = origin
        )

    @Test fun legacyNumbersAreNeverRenderedAndSyntheticPercentagesAreGone() {
        // the old hardcoded identity numbers 4/95 and 98/8 and an arbitrary legacy risk
        for ((risk, synth, match) in listOf(Triple(6, 4, 98), Triple(92, 95, 8), Triple(89, 94, 26), Triple(11, 5, 96))) {
            for (tier in listOf("ALLOW", "CHALLENGE", "BLOCK", null)) {
                val p = EvidenceMapper.fromSnapshot(legacySnap(tier, risk, synth, match))
                val all = p.spoken()
                for (n in listOf(risk, synth, match)) {
                    assertFalse("$tier $n in: $all", Regex("(?<![0-9.])$n(?![0-9])").containsMatchIn(all))
                }
                assertNoUnsupportedClaim("legacy $tier", p)
                assertFalse("legacy never authorizes", p.authorizes)
            }
        }
    }

    @Test fun legacyTierIsShownAsServerActionOnly() {
        assertEquals("BLOCK", EvidenceMapper.fromSnapshot(legacySnap("BLOCK", 90, 90, 10)).stateWord)
        assertEquals("BLOCK", EvidenceMapper.fromSnapshot(legacySnap("ALLOW", 5, 5, 95, interlock = true)).stateWord)
        assertEquals("CHALLENGE", EvidenceMapper.fromSnapshot(legacySnap("CHALLENGE", 50, 50, 50)).stateWord)
        val allow = EvidenceMapper.fromSnapshot(legacySnap("ALLOW", 2, 2, 99))
        assertEquals("NOT ASSESSED", allow.stateWord)
        assertEquals(Tone.NEUTRAL, allow.tone)
        assertTrue(allow.headline, allow.headline.contains("not authorization"))
        assertEquals("NOT ASSESSED", EvidenceMapper.fromSnapshot(legacySnap(null, 99, 99, 1)).stateWord)
    }

    @Test fun onDeviceHeuristicWordingIsReplacedNotRelayed() {
        val s = legacySnap(null, 97, 98, 3, server = false, msg = "Abnormal spectral dynamics - neural voice clone confirmed.")
        val p = EvidenceMapper.fromSnapshot(s)
        assertEquals("NOT ASSESSED", p.stateWord)
        assertFalse(p.spoken().contains("confirmed"))
        assertFalse(p.spoken().contains("neural"))
        assertTrue(p.headline, p.headline.contains("not a verdict"))
        val safe = EvidenceMapper.fromSnapshot(s.copy(message = "Authentic biological vocal micro-tremors verified.", level = RiskLevel.SAFE))
        assertFalse(safe.spoken().contains("Authentic"))
        assertFalse(safe.spoken().contains("verified"))
    }

    @Test fun aLatchedBlockAlsoHoldsOverLocalHeuristicAndStatusSnapshots() {
        val local = legacySnap("BLOCK", 0, 0, 0, interlock = true, server = false)
        assertEquals("BLOCK", EvidenceMapper.fromSnapshot(local).stateWord)
        assertEquals("BLOCK", EvidenceMapper.fromSnapshot(VaniRiskBus.Snapshot.status("x").copy(tier = "BLOCK", interlockActive = true)).stateWord)
    }

    @Test fun statusSnapshotsShowTheirOwnLineWithoutNumbers() {
        val p = EvidenceMapper.fromSnapshot(VaniRiskBus.Snapshot.status("Listening for money-talk - server wakes on match."))
        assertEquals("STATUS", p.stateWord)
        assertTrue(p.headline.contains("Listening"))
        assertFalse(p.authorizes)
    }

    @Test fun manualIdentityCheckIsIdentityOnlyWithNoInventedNumbers() {
        val ok = EvidenceMapper.identityCheck(available = true, isTarget = true, reason = null)
        val bad = EvidenceMapper.identityCheck(available = true, isTarget = false, reason = null)
        val na = EvidenceMapper.identityCheck(available = false, isTarget = false, reason = "timeout")
        assertTrue(ok.headline, ok.headline.contains("identity only"))
        assertTrue(bad.headline, bad.headline.contains("not a voice clone"))
        assertEquals(Tone.CAUTION, bad.tone) // a different speaker warns; it does not BLOCK
        assertTrue(na.headline.contains("unavailable"))
        for (p in listOf(ok, bad, na)) {
            assertNoUnsupportedClaim("identity check", p)
            assertFalse(p.authorizes)
        }
    }

    // ------------------------------------------------------------------ removed code and sources

    @Test fun theUnusedPSpoofPolicyIsGone() {
        try {
            Class.forName("com.vericall.voip.VoipVerdictPolicy")
            throw AssertionError("VoipVerdictPolicy (p_spoof thresholds) must be removed")
        } catch (e: ClassNotFoundException) { /* expected */ }
    }

    @Test fun presentationSourcesHaveNoHardcodedVerdictsOrPercentages() {
        val root = File("src/main/kotlin/com/vericall")
        assertTrue("run from the app module: ${File(".").absolutePath}", root.isDirectory)
        val banned = listOf(
            Regex("""synthetic\s*=\s*if"""), Regex("""speakerMatch\s*=\s*if"""), Regex("""risk\s*=\s*if \(verdict"""),
            Regex("""pSpoof\s*>="""), Regex("""Authentic voice verified""", RegexOption.IGNORE_CASE),
            Regex("""AUTHENTIC HUMAN VOICE"""), Regex("""AI voice-clone impersonation""", RegexOption.IGNORE_CASE),
            Regex("""\$\{?(synthetic|speakerMatch|risk)\}?\s*%"""), Regex("""Forensic incident report filed"""),
            Regex("""forensic compliance""", RegexOption.IGNORE_CASE), Regex("""No deepfake detected""")
        )
        val files = listOf(
            "service/VaniCallGuardService.kt", "temp/TempContactDetailActivity.kt", "temp/TempContactsActivity.kt",
            "util/VaniNotificationHelper.kt", "voip/VoipCallActivity.kt", "voip/VoipVerdictPolicy.kt", "model/VaniContact.kt",
            "presentation/EvidencePanel.kt", "shield/VaniScamShieldController.kt"
        )
        for (f in files) {
            val text = File(root, f).readText()
            for (b in banned) assertNull("$f matches ${b.pattern}", b.find(text))
        }
        val strings = File("src/main/res/values/strings.xml").readText()
        for (s in listOf("notif_live_detail", "notif_demo_detail", "notif_summary_detail", "notif_live_title")) {
            val line = Regex("""<string name="$s">(.*)</string>""").find(strings)!!.groupValues[1]
            assertFalse("$s must carry no percentage: $line", line.contains("%%") || line.contains("%d"))
        }
        assertNotNull(Regex("""SIMULATED""").find(strings))
    }
}
