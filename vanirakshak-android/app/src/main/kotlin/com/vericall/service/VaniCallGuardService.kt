package com.vericall.service

import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.content.ContextCompat
import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.vericall.audio.VaniKeywordTrigger
import com.vericall.audio.VaniLiveVoiceAnalyzer
import com.vericall.audio.VaniSpeakerVerifier
import com.vericall.audio.VaniStreamingClient
import com.vericall.util.VaniBackendConfig
import com.vericall.model.RiskLevel
import com.vericall.model.VaniContact
import com.vericall.shield.VaniCoercionOverlay
import com.vericall.shield.VaniForegroundWatcher
import com.vericall.shield.VaniScamShieldController
import com.vericall.util.VaniCallRouter
import com.vericall.util.VaniNotificationHelper
import com.vericall.util.VaniRiskBus

/**
 * Sole owner of the microphone during a call.
 *
 * Anything that wants live results - the ongoing notification, the guard screen -
 * subscribes to [VaniRiskBus]. Opening a second AudioRecord from the activity
 * would starve this one, so the activity must never do it.
 */
class VaniCallGuardService : Service() {

    private var analyzer: VaniLiveVoiceAnalyzer? = null
    private var streamingClient: VaniStreamingClient? = null
    private var streamCapture: AudioRecord? = null
    private var streamThread: Thread? = null
    @Volatile private var streaming = false
    @Volatile private var fellBackToLocal = false
    /** One-way latch: once the server says BLOCK/interlock, we never downgrade. */
    @Volatile private var latchedBlock = false
    private var foregroundWatcher: VaniForegroundWatcher? = null
    private var callerName: String = "Caller"
    private var activePhone: String? = null
    private var keywordTrigger: VaniKeywordTrigger? = null

    /**
     * One-way latch at the publishing point: once the server said BLOCK/interlock, no later
     * snapshot (status line, identity check, local heuristic) may show anything weaker for
     * the rest of the call, and nothing on this phone releases it.
     */
    private fun publishLatched(s: VaniRiskBus.Snapshot) {
        if (s.interlockActive || s.tier == "BLOCK") latchedBlock = true
        VaniRiskBus.publish(
            if (latchedBlock && !(s.tier == "BLOCK" && s.interlockActive)) {
                s.copy(tier = "BLOCK", level = RiskLevel.DANGER, interlockActive = true)
            } else s
        )
    }


    /** Sent by the UI "Verify Speaker" button to ask the backend model:
     *  "is this the enrolled target voice (Modi ji)?" */
    companion object {
        const val ACTION_VERIFY_SPEAKER = "com.vericall.action.VERIFY_SPEAKER"
        private const val TAG = "VaniGuard"
    }

    private val verifyReceiver = object : android.content.BroadcastReceiver() {
        override fun onReceive(context: android.content.Context?, intent: android.content.Intent?) {
            if (intent?.action == ACTION_VERIFY_SPEAKER) triggerSpeakerVerify()
        }
    }
    /** onStartCommand runs on every RINGING/OFFHOOK; guard against double registration. */
    private var verifyReceiverRegistered = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val name = intent?.getStringExtra(VaniNotificationHelper.EXTRA_CALLER_NAME) ?: "Caller"
        val phone = intent?.getStringExtra(VaniNotificationHelper.EXTRA_CALLER_PHONE) ?: ""
        val enrolled = intent?.getBooleanExtra(VaniNotificationHelper.EXTRA_CALLER_ENROLLED, false) ?: false

        // RINGING, OFFHOOK and the guard screen can all start this service for the same call.
        // One call = one session and one notification: later starts are no-ops.
        if (!GuardStartGate.shouldStart(activePhone, phone)) {
            android.util.Log.i(TAG, "Guard already running for this call; ignoring duplicate start")
            return START_NOT_STICKY
        }
        activePhone = phone

        callerName = name
        android.util.Log.i(TAG, "Guard started for $name ($phone), enrolled=$enrolled")

        // Initialize Scam-Shield session orchestrator
        VaniScamShieldController.onCallStarted(name, phone)
        if (foregroundWatcher == null) {
            foregroundWatcher = VaniForegroundWatcher(this).apply { start() }
        }

        VaniNotificationHelper.createChannels(this)
        val notif = VaniNotificationHelper.buildAnalyzingNotification(this, name, phone, enrolled)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                VaniNotificationHelper.ID_LIVE,
                notif,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            )
        } else {
            startForeground(VaniNotificationHelper.ID_LIVE, notif)
        }

        analyzer?.stopListening()
        stopStreaming()
        fellBackToLocal = false
        latchedBlock = false
        VaniRiskBus.publishLink(VaniRiskBus.Link.NONE)

        // Listen for the manual "Verify Speaker" broadcast (fired by the UI button).
        if (!verifyReceiverRegistered) {
            registerReceiver(
                verifyReceiver,
                android.content.IntentFilter(ACTION_VERIFY_SPEAKER),
                android.content.Context.RECEIVER_NOT_EXPORTED
            )
            verifyReceiverRegistered = true
        }

        if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            publishLatched(
                VaniRiskBus.Snapshot.status(getString(com.vericall.R.string.analyzer_no_permission)
                )
            )
            VaniRiskBus.last?.let { VaniNotificationHelper.showLiveRiskNotification(this, name, phone, it, enrolled) }
            return START_NOT_STICKY
        }

        val contact = VaniContact(
            id = "live_call",
            name = name,
            phone = phone,
            relation = "Live incoming call",
            isVoiceEnrolled = enrolled
        )

        // Keyword-gated wake-up (default): stay ARMED on-device and only open
        // the server stream once money-talk is heard. Falls back to immediate
        // streaming when the gate is off or SpeechRecognizer is unavailable.
        if (VaniBackendConfig.isKeywordGate(this) &&
            android.speech.SpeechRecognizer.isRecognitionAvailable(this)
        ) {
            startArmedMode(name, phone, enrolled, contact)
        } else {
            // Server-driven path first (PROTOCOL §1–§5); on-device heuristic is the
            // offline fallback, not a competing verdict engine.
            startServerStream(name, phone, enrolled, contact)
        }

        return START_NOT_STICKY
    }

    /**
     * Server-driven path: capture 16 kHz mono PCM and stream it over the WS
     * socket (handshake → binary frames). The server owns tier + interlock.
     * Any transport failure falls back to the on-device analyzer exactly once.
     */
    private fun startServerStream(
        name: String, phone: String, enrolled: Boolean, contact: VaniContact
    ) {
        val wsUrl = VaniBackendConfig.wsUrl(this)
        android.util.Log.i(TAG, "Starting server stream: $wsUrl")
        VaniRiskBus.publishLink(VaniRiskBus.Link.CONNECTING)
        val client = VaniStreamingClient(wsUrl, callerId = phone).apply {
            onSnapshot = { snapshot ->
                android.util.Log.i(
                    TAG, "Server verdict: tier=${snapshot.tier} risk=${snapshot.risk} " +
                        "interlock=${snapshot.interlockActive} session=${snapshot.sessionId}"
                )
                // One-way latch: BLOCK/interlock is sticky for the rest of the call.
                if (snapshot.interlockActive || snapshot.tier == "BLOCK") latchedBlock = true
                val effective = if (latchedBlock && snapshot.tier != "BLOCK") {
                    snapshot.copy(
                        tier = "BLOCK", level = RiskLevel.DANGER, interlockActive = true,
                        message = "Server verdict: BLOCK — do not proceed with any transaction."
                    )
                } else snapshot
                publishLatched(effective)
                VaniScamShieldController.onRiskScoreUpdated(effective.risk)
                VaniNotificationHelper.showLiveRiskNotification(this@VaniCallGuardService, name, phone, effective, enrolled)
            }
            onLink = { VaniRiskBus.publishLink(it) }
            onExhausted = {
                android.util.Log.w(TAG, "Server stream unreachable — offline fallback")
                startLocalFallback(name, phone, enrolled, contact)
            }
        }
        streamingClient = client
        client.start()
        startPcmFeed(client, name, phone, enrolled, contact)
    }

    /** Captures mic PCM on a worker thread and feeds both the socket and the amplitude meter. */
    @SuppressLint("MissingPermission")
    private fun startPcmFeed(
        client: VaniStreamingClient,
        name: String, phone: String, enrolled: Boolean, contact: VaniContact
    ) {
        if (streaming) return
        streaming = true
        streamThread = Thread({
            var record: AudioRecord? = null
            try {
                val minBuf = AudioRecord.getMinBufferSize(
                    16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
                )
                record = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                    16000, AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, 32000)
                )
                if (record.state != AudioRecord.STATE_INITIALIZED) {
                    record.release()
                    record = null
                } else {
                    streamCapture = record
                    record.startRecording()
                }
            } catch (e: Exception) {
                record?.release()
                record = null
            }
            if (record == null) {
                android.util.Log.w(TAG, "Mic init failed — offline fallback")
                streaming = false
                runOnMain { startLocalFallback(name, phone, enrolled, contact) }
                return@Thread
            }
            val buf = ShortArray(1600) // 100ms @16kHz
            while (streaming) {
                val n = try { record.read(buf, 0, buf.size) } catch (e: Exception) { -1 }
                if (n != null && n > 0) {
                    var peak = 0
                    for (i in 0 until n) {
                        val a = kotlin.math.abs(buf[i].toInt())
                        if (a > peak) peak = a
                    }
                    val amp = (peak / 20000.0f).coerceIn(0f, 1f)
                    runOnMain { VaniRiskBus.publishAmplitude(amp) }
                    client.sendPcm(buf, n)
                }
                try { Thread.sleep(20) } catch (e: InterruptedException) { break }
            }
            runCatching { record.stop() }
            runCatching { record.release() }
        }, "VaniStreamFeed").apply { start() }
    }

    private val mainHandler = Handler(Looper.getMainLooper())

    private fun runOnMain(block: () -> Unit) {
        mainHandler.post(block)
    }

    /** Offline fallback: the on-device heuristic publishes locally-flagged snapshots. */
    @Synchronized
    private fun startLocalFallback(name: String, phone: String, enrolled: Boolean, contact: VaniContact?) {
        if (fellBackToLocal) return
        fellBackToLocal = true
        stopStreaming()
        VaniRiskBus.publishLink(VaniRiskBus.Link.OFFLINE)
        val who = contact ?: VaniContact(
            id = "live_call", name = name, phone = phone,
            relation = "Live incoming call", isVoiceEnrolled = enrolled
        )
        publishLatched(
            VaniRiskBus.Snapshot.status("Backend unreachable — using on-device analysis (not a server verdict)."
            )
        )
        analyzer = VaniLiveVoiceAnalyzer(this).apply {
            onRiskUpdated = { risk, synthetic, speakerMatch, level, message ->
                val snapshot = VaniRiskBus.Snapshot(
                    risk, synthetic, speakerMatch, level, message,
                    serverDriven = false
                )
                if (latchedBlock) {
                    // Even locally, never downgrade a latched BLOCK.
                    publishLatched(
                        snapshot.copy(
                            tier = "BLOCK", level = RiskLevel.DANGER,
                            interlockActive = true
                        )
                    )
                } else {
                    publishLatched(snapshot)
                }
                VaniScamShieldController.onRiskScoreUpdated(risk)
                VaniRiskBus.last?.let { VaniNotificationHelper.showLiveRiskNotification(this@VaniCallGuardService, name, phone, it, enrolled) }
            }
            onAmplitudeUpdated = { VaniRiskBus.publishAmplitude(it) }
            startListening(who)
        }
    }

    private fun stopStreaming() {
        streaming = false
        streamingClient?.release()
        streamingClient = null
        streamThread?.interrupt()
        streamThread = null
        runCatching { streamCapture?.stop() }
        runCatching { streamCapture?.release() }
        streamCapture = null
    }

    /**
     * ARMED mode: the server stays idle while the phone listens on-device for
     * money-talk. No AudioRecord is opened here, so the SpeechRecognizer owns
     * the mic without conflict. On keyword hit the recognizer stops and the
     * server stream wakes up — scores/verdicts then flow as usual.
     */
    private fun startArmedMode(name: String, phone: String, enrolled: Boolean, contact: VaniContact) {
        if (keywordTrigger != null) return
        android.util.Log.i(TAG, "Armed: listening for money-talk keywords, server idle")
        VaniRiskBus.publishLink(VaniRiskBus.Link.ARMED)
        publishLatched(
            VaniRiskBus.Snapshot.status("Listening for money-talk (bank, OTP, UPI, payment…) — server wakes on match.",
                listenState = VaniRiskBus.ListenState.LISTENING
            )
        )
        keywordTrigger = VaniKeywordTrigger(this) { hit ->
            android.util.Log.i(TAG, "Keyword heard: '$hit' — waking server stream")
            keywordTrigger?.stop()
            keywordTrigger = null
            publishLatched(
                VaniRiskBus.Snapshot.status("Heard \"$hit\" — contacting server for live scoring…",
                    listenState = VaniRiskBus.ListenState.LISTENING
                )
            )
            startServerStream(name, phone, enrolled, contact)
        }
        keywordTrigger?.start()
        if (keywordTrigger?.isRunning != true) {
            // Recognizer died between check and start — stream immediately.
            android.util.Log.w(TAG, "Armed mode failed to start — streaming immediately")
            keywordTrigger = null
            startServerStream(name, phone, enrolled, contact)
        }
    }

    /**
     * Grab the last ~2s of call audio, ask the backend model "is this the enrolled
     * target voice (Modi ji)?", and publish the verdict on the same risk bus the UI
     * already renders. This is an IDENTITY check — never a "synthetic/clone" claim.
     */
    private fun triggerSpeakerVerify() {
        // In server-streaming mode the backend already runs ASV per window —
        // the manual button only matters for the offline fallback's ring buffer.
        if (analyzer == null) {
            publishLatched(
                VaniRiskBus.Snapshot.status("Identity check is not available while the server stream is running: this stream format does not report identity."
                )
            )
            return
        }
        val pcm = analyzer?.getRecentPcm(2.0f) ?: ShortArray(0)
        if (pcm.isEmpty()) {
            publishLatched(
                VaniRiskBus.Snapshot.status("Speaker verify: not enough live audio captured yet."
                )
            )
            return
        }
        VaniSpeakerVerifier.verify(this, pcm, 16000) { verdict ->
            // Identity only (is this the enrolled voice?). It never says clone, synthetic or genuine,
            // carries no invented percentages, and a mismatch is a WARNING, not a block.
            val panel = com.vericall.presentation.EvidenceMapper.identityCheck(
                verdict.available, verdict.isTarget, verdict.reason
            )
            publishLatched(VaniRiskBus.Snapshot.status("Identity check: " + panel.headline))
        }
    }

    override fun onDestroy() {
        analyzer?.stopListening()
        analyzer = null
        stopStreaming()
        activePhone = null
        keywordTrigger?.stop()
        keywordTrigger = null
        runCatching { unregisterReceiver(verifyReceiver) }
        verifyReceiverRegistered = false

        foregroundWatcher?.stop()
        foregroundWatcher = null
        VaniCoercionOverlay.hide(this)

        val lastSnapshot = VaniRiskBus.last
        VaniScamShieldController.onCallEnded(this, lastSnapshot)

        lastSnapshot?.let { snapshot ->
            VaniNotificationHelper.showCallSummary(this, callerName, snapshot)
        }
        VaniRiskBus.reset()
        VaniNotificationHelper.cancelLive(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        super.onDestroy()
    }
}

/** Pure decision, unit-tested: is this start a new call? */
object GuardStartGate {
    fun shouldStart(activePhone: String?, phone: String): Boolean =
        activePhone == null || !(activePhone == phone || VaniCallRouter.sameNumber(activePhone, phone))
}
