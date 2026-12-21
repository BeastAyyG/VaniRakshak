package com.vericall

import android.app.NotificationManager
import android.content.Context
import android.os.Looper
import androidx.test.core.app.ApplicationProvider
import com.vericall.audio.VaniStreamingClient
import com.vericall.presentation.EvidenceMapper
import com.vericall.presentation.EvidenceTracker
import com.vericall.presentation.GuardScreenText
import com.vericall.service.GuardStartGate
import com.vericall.model.RiskLevel
import com.vericall.util.VaniCallRouter
import com.vericall.util.VaniNotificationHelper
import com.vericall.util.VaniRiskBus
import com.vericall.util.VaniRiskBus.Link
import com.vericall.voip.AudioOrigin
import com.vericall.voip.Freshness
import com.vericall.voip.StreamStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

/** Emulator call-screen defects 1-4 (PR #43). Each test fails on the code before the fix. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CallScreenDefectsTest {

    @Before
    fun setUp() = VaniRiskBus.reset()

    // 1. The header chip follows the real stream state.
    @Test
    fun chipOnlySaysStreamingWhenStreaming() {
        assertTrue(GuardScreenText.chip(Link.STREAMING).contains("streaming"))
        for (l in listOf(Link.NONE, Link.ARMED, Link.CONNECTING, Link.RECONNECTING, Link.OFFLINE, Link.ENDED)) {
            val s = GuardScreenText.chip(l)
            assertFalse("$l must not read as live streaming: $s", s.contains("streaming 16") || s.startsWith("Live"))
        }
        assertTrue(GuardScreenText.chip(Link.OFFLINE).contains("offline"))
        assertTrue(GuardScreenText.chip(Link.RECONNECTING).contains("reconnecting"))
    }

    @Test
    fun deadServerReportsOfflineAndNeverStreaming() {
        val seen = mutableListOf<Link>()
        val client = VaniStreamingClient("ws://127.0.0.1:1/ws/stream").apply { onLink = { seen += it } }
        client.start()
        val deadline = System.currentTimeMillis() + 10_000
        while (seen.isEmpty() && System.currentTimeMillis() < deadline) {
            shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(50)
        }
        client.release()
        assertEquals(Link.OFFLINE, seen.firstOrNull())
        assertFalse(seen.contains(Link.STREAMING))
    }

    // 2. After the call: CALL ENDED, nothing live, last verdict kept as a labelled final summary.
    @Test
    fun endingTheCallPublishesEndedBeforeClearingTheBus() {
        val seen = mutableListOf<Link>()
        VaniRiskBus.addLinkListener { seen += it }
        VaniCallRouter.onEnded(ApplicationProvider.getApplicationContext())
        assertTrue(seen.contains(Link.ENDED))
        assertEquals(Link.NONE, VaniRiskBus.link) // next call starts clean
    }

    @Test
    fun endedIsNotRevivedByALateCallback() {
        VaniRiskBus.publishLink(Link.STREAMING)
        VaniRiskBus.publishLink(Link.ENDED)
        VaniRiskBus.publishLink(Link.STREAMING)
        assertEquals(Link.ENDED, VaniRiskBus.link)
    }

    @Test
    fun endedScreenWordsAndFinalSummary() {
        assertEquals("CALL ENDED", GuardScreenText.badge(Link.ENDED))
        assertEquals("LIVE CALL", GuardScreenText.badge(Link.STREAMING))
        val block = EvidenceMapper.latchedPanel(false, null, null)
        val fin = GuardScreenText.finalSummary(block)
        assertEquals("BLOCK", fin.stateWord) // last verdict stays visible
        assertTrue(fin.headline.startsWith("Final summary of the ended call"))
        assertTrue(fin.note!!.contains("not live"))
        assertFalse(fin.authorizes)
        assertTrue(GuardScreenText.finalSummary(null).headline.contains("No verdict"))
    }

    // 3. Guard start is idempotent per call.
    @Test
    fun secondStartForTheSameCallIsIgnored() {
        assertTrue(GuardStartGate.shouldStart(null, "9876543210"))
        assertFalse(GuardStartGate.shouldStart("9876543210", "9876543210"))
        assertFalse(GuardStartGate.shouldStart("9876543210", "+91 98765 43210"))
        assertFalse(GuardStartGate.shouldStart("", "")) // unknown number: still one session
        assertTrue(GuardStartGate.shouldStart("9876543210", "9123456780")) // a different call
    }

    // 4. A dead scoring backend ends in "Scoring unavailable", not COLLECTING forever.
    @Test
    fun scorerThatGaveUpStaysUnavailableAndAuthorizesNothing() {
        val t = EvidenceTracker()
        t.onCallActive(true)
        t.onScorerGaveUp("backend unreachable")
        fun st(f: Freshness) = StreamStatus("c1", "bob", f, null as AudioOrigin?, -1, 0, -1, 0, 0, null, null, null)
        t.onStream(st(Freshness.NO_EVIDENCE))
        t.onInvalidated("reconnect")
        val p = t.panel
        assertEquals("NOT ASSESSED", p.stateWord)
        assertTrue(p.headline.contains("Scoring is unavailable"))
        assertFalse(p.authorizes)
        assertFalse(p.stateWord == "COLLECTING")
        // a new call starts fresh
        t.onCallActive(false)
        assertEquals("COLLECTING", t.onCallActive(true).stateWord)
    }

    // 3b. One app notification per call: the verdict replaces the foreground-service one in place.
    @Test
    fun oneAppNotificationAcrossListeningBlockAndEnd() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val nm = ctx.getSystemService(NotificationManager::class.java)
        fun live() = nm.activeNotifications.filter { it.id == VaniNotificationHelper.ID_LIVE }

        // What startForeground posts: same id, null tag.
        nm.notify(VaniNotificationHelper.ID_LIVE, VaniNotificationHelper.buildAnalyzingNotification(ctx, "Aarav", "9876543210", true))
        assertEquals(1, live().size)

        val block = VaniRiskBus.Snapshot(
            90, 90, 10, RiskLevel.DANGER, "x", tier = "BLOCK", serverDriven = true, interlockActive = true
        )
        VaniNotificationHelper.showLiveRiskNotification(ctx, "Aarav", "9876543210", block, true)
        VaniNotificationHelper.showLiveRiskNotification(ctx, "Aarav", "9876543210", block, true)
        assertEquals("verdict must update the service notification, not add one", 1, live().size)
        assertEquals(null, live().single().tag)
        assertTrue(live().single().notification.extras.getString("android.title")!!.contains("BLOCK"))

        VaniNotificationHelper.cancelLive(ctx)
        assertEquals(0, live().size)
    }}
