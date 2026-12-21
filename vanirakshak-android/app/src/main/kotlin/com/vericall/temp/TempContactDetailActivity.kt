package com.vericall.temp

import android.content.Context
import android.content.Intent
import android.media.AudioManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.activity.addCallback
import com.vericall.R
import com.vericall.audio.VaniChallengeGrader
import com.vericall.audio.VaniLiveVoiceAnalyzer
import com.vericall.data.VaniSampleData
import com.vericall.databinding.ActivityTempContactDetailBinding
import com.vericall.model.RiskLevel
import com.vericall.model.VaniContact
import com.vericall.presentation.EvidenceMapper
import com.vericall.presentation.EvidencePanel
import com.vericall.presentation.GuardScreenText
import com.vericall.presentation.Tone
import com.vericall.shield.VaniIncidentLogger
import com.vericall.shield.VaniScamShieldController
import com.vericall.util.VaniBackendConfig
import com.vericall.util.VaniCallRouter
import com.vericall.util.VaniNotificationHelper
import com.vericall.util.VaniRiskBus

class TempContactDetailActivity : AppCompatActivity() {

    private lateinit var binding: ActivityTempContactDetailBinding
    private lateinit var contact: VaniContact
    private var voiceAnalyzer: VaniLiveVoiceAnalyzer? = null
    private var liveLevel: RiskLevel = RiskLevel.WARNING
    private var isLiveCall = false
    private var riskListener: ((VaniRiskBus.Snapshot) -> Unit)? = null
    private var amplitudeListener: ((Float) -> Unit)? = null
    private var latestSnapshot: VaniRiskBus.Snapshot? = null
    private var linkListener: ((VaniRiskBus.Link) -> Unit)? = null
    private var lastPanel: EvidencePanel? = null
    private var callEnded = false
    private var challengeIssuedAtMs: Long = 0L

    private val speakerPollHandler = Handler(Looper.getMainLooper())
    private val speakerPollRunnable = object : Runnable {
        override fun run() {
            checkSpeakerphoneState()
            speakerPollHandler.postDelayed(this, 2000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityTempContactDetailBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Handle edge-to-edge system insets (mandatory for Android 15 & 16)
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { view, insets ->
            val systemBars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        contact = resolveContact()
        isLiveCall = contact.id == "live_call"
        callEnded = false

        bindCallerInfo(contact.name, contact.phone, contact.relation)
        bindNeutralVerdict()
        if (!isLiveCall) binding.tvCallTimer.text = "On-device demo - not streaming"

        // Start real-time acoustic ingestion; UI + notification follow ACTUAL voice
        startLiveVoiceAnalysis()

        binding.btnBack.setOnClickListener { exitScreen() }

        // Back press on a live call must also stop the guard service: for
        // simulated calls no telephony IDLE event will ever arrive, so
        // without this the mic keeps streaming after the user dismisses
        // the screen.
        onBackPressedDispatcher.addCallback(this) { exitScreen() }

        binding.btnTriggerChallenge.setOnClickListener {
            triggerLivenessChallenge()
        }
        binding.btnGradeChallenge.setOnClickListener {
            gradeLivenessChallenge()
        }

        binding.btnBlockCall.setOnClickListener {
            blockAndTerminateCall(contact.name)
        }

        binding.btnInterlock.setOnClickListener {
            toggleFinancialInterlock()
        }

        // Speakerphone nudge
        binding.btnTurnOnSpeaker.setOnClickListener {
            val audioManager = getSystemService(Context.AUDIO_SERVICE) as? AudioManager
            audioManager?.isSpeakerphoneOn = true
            checkSpeakerphoneState()
            Toast.makeText(this, "Speakerphone enabled for voice analysis", Toast.LENGTH_SHORT).show()
        }

        // Review held notifications
        binding.btnViewHeldNotifications.setOnClickListener {
            showHeldNotificationsDialog()
        }

        VaniScamShieldController.onHeldNotificationsChanged = { count ->
            runOnUiThread { updateHeldNotificationsBadge(count) }
        }
        updateHeldNotificationsBadge(VaniIncidentLogger.getActiveHeldNotifications().size)
    }

    /**
     * Called when the notification is tapped while the activity is already alive
     * (FLAG_ACTIVITY_SINGLE_TOP). Re-hydrates the contact from the new intent
     * and resubscribes to the live bus so the UI shows the current risk.
     */
    override fun onNewIntent(intent: Intent?) {
        super.onNewIntent(intent)
        setIntent(intent)
        // Unsubscribe old listeners before resubscribing
        detachBusListeners()
        voiceAnalyzer?.stopListening()
        voiceAnalyzer = null

        contact = resolveContact()
        isLiveCall = contact.id == "live_call"
        callEnded = false
        bindCallerInfo(contact.name, contact.phone, contact.relation)
        bindNeutralVerdict()
        if (!isLiveCall) binding.tvCallTimer.text = "On-device demo - not streaming"
        startLiveVoiceAnalysis()
    }

    /** Enrolled contacts come from sample data; live callers come from the notification extras. */
    private fun resolveContact(): VaniContact {
        val id = intent.getStringExtra(TempContactsActivity.EXTRA_CONTACT_ID)
        if (id != null && id != "live_call") {
            return VaniSampleData.getContactById(id) ?: VaniSampleData.contacts[0]
        }
        val name = intent.getStringExtra(VaniNotificationHelper.EXTRA_CALLER_NAME) ?: "Unknown caller"
        val phone = intent.getStringExtra(VaniNotificationHelper.EXTRA_CALLER_PHONE) ?: ""
        val enrolled = intent.getBooleanExtra(VaniNotificationHelper.EXTRA_CALLER_ENROLLED, false)
            || VaniSampleData.contacts.any { VaniCallRouter.sameNumber(it.phone, phone) && it.isVoiceEnrolled }

        return VaniContact(
            id = "live_call",
            name = name,
            phone = phone,
            relation = if (enrolled) "Voice Enrolled • Live Call" else "Live incoming call",
            isVoiceEnrolled = enrolled
        )
    }

    private fun startLiveVoiceAnalysis() {
        if (isLiveCall) startLiveGuard() else startDemoAnalyzer()
    }

    /**
     * Live call: the guard service owns the microphone, this screen only listens.
     *
     * Always subscribes to VaniRiskBus first - the service may already be
     * running and publishing live scores. VaniRiskBus.addListener() replays the
     * last snapshot immediately, so the UI updates the moment this screen opens.
     *
     * If the bus has data, we skip the service-start attempt entirely.
     * If the bus is empty AND the OS refuses a foreground start, we fall back
     * to the in-process analyzer so the screen still shows real measurements.
     */
    private fun startLiveGuard() {
        // The ringing alert hands over to the live meter the service posts.
        VaniNotificationHelper.cancelAlert(this)

        // Subscribe to the bus immediately - it replays the latest snapshot
        amplitudeListener = { pulseOnAmplitudeValue(it) }
        VaniRiskBus.addAmplitudeListener(amplitudeListener!!)

        riskListener = { snapshot ->
            if (!callEnded) {
                latestSnapshot = snapshot
                val panel = EvidenceMapper.fromSnapshot(snapshot)
                lastPanel = panel
                applyPanel(panel)
                renderServerVerdict(snapshot)
            }
        }
        VaniRiskBus.addListener(riskListener!!)

        // Header chip and badge follow the real link state; ENDED freezes the screen as a final summary.
        linkListener = { link ->
            runOnUiThread {
                binding.tvCallTimer.text = GuardScreenText.chip(link)
                binding.tvLiveStreamBadge.text = GuardScreenText.badge(link)
                if (link == VaniRiskBus.Link.ENDED && !callEnded) showCallEnded()
            }
        }
        VaniRiskBus.addLinkListener(linkListener!!)

        // If the service is already publishing, we are good.
        if (VaniRiskBus.last != null) return

        // Service not running yet - try to start it.
        val caller = VaniCallRouter.Caller(
            name = contact.name,
            phone = contact.phone,
            enrolled = contact.isVoiceEnrolled,
            known = false
        )

        if (!VaniCallRouter.startGuard(this, caller)) {
            // OS refused the foreground start, fall back to in-process analyzer.
            detachBusListeners()
            binding.tvCallTimer.text = "On-device demo - not streaming"
            startDemoAnalyzer()
        }
    }

    /** Call over: stop live labels and updates, keep the last verdict as a labelled final summary. */
    private fun showCallEnded() {
        callEnded = true
        detachBusListeners()
        applyPanel(GuardScreenText.finalSummary(lastPanel))
        binding.tvServerTier.visibility = View.VISIBLE
        binding.tvServerTier.text = "Call ended. The verdict below is the final summary, not live."
        binding.cardSpeakerphonePrompt.visibility = View.GONE
    }

    private fun startDemoAnalyzer() {
        voiceAnalyzer = VaniLiveVoiceAnalyzer(this).apply {
            onAmplitudeUpdated = { pulseOnAmplitudeValue(it) }
            onRiskUpdated = { risk, synthetic, speakerMatch, level, message ->
                // On-device demo heuristic: its numbers and wording are never shown.
                applyPanel(EvidenceMapper.fromSnapshot(VaniRiskBus.Snapshot(risk, synthetic, speakerMatch, level, message, origin = VaniRiskBus.Origin.LOCAL_HEURISTIC)))
            }
            startListening(contact)
        }
    }

    private fun pulseOnAmplitudeValue(amp: Float) {
        val scale = 1.0f + (amp * 0.20f)
        binding.tvCallerAvatar.scaleX = scale
        binding.tvCallerAvatar.scaleY = scale
    }

    /**
     * Paints the evidence panel. The words and glyph carry the meaning; the card
     * tint is a hint only. No percentage, risk meter, "clone" or "authentic" text.
     */
    private fun applyPanel(raw: EvidencePanel) {
        val panel = if (!isLiveCall) raw.copy(note = listOfNotNull(contact.defaultScenario.demoLabel, raw.note).joinToString(" ")) else raw
        liveLevel = when (panel.tone) {
            Tone.ALERT -> RiskLevel.DANGER
            Tone.CAUTION -> RiskLevel.WARNING
            Tone.NEUTRAL -> RiskLevel.WARNING
        }
        binding.tvRiskScoreNumber.text = "${panel.icon} ${panel.stateWord}"
        binding.pbRiskMeter.visibility = View.GONE
        binding.tvMetricAcoustic.text = panel.acousticShort
        binding.tvMetricSpeaker.text = panel.identityShort
        binding.tvVerdictTitle.text = panel.headline
        binding.tvVerdictDesc.text = listOfNotNull(
            panel.latch, "Acoustic evidence: ${panel.acoustic}", "Identity: ${panel.identity}", "Policy: ${panel.policy}", panel.note
        ).joinToString("\n")
        binding.cardRiskContainer.contentDescription = panel.spoken()

        val (alertBg, tone) = toneFor(panel.tone)
        binding.cardRiskContainer.setBackgroundResource(alertBg)
        val color = ContextCompat.getColor(this, tone)
        binding.tvRiskScoreNumber.setTextColor(color)
        binding.tvMetricAcoustic.setTextColor(ContextCompat.getColor(this, R.color.ink))
        binding.tvMetricSpeaker.setTextColor(ContextCompat.getColor(this, R.color.ink))
    }

    private fun toneFor(tone: Tone): Pair<Int, Int> = when (tone) {
        Tone.ALERT -> R.drawable.bg_alert_danger to R.color.error_tone
        Tone.CAUTION -> R.drawable.bg_alert_warning to R.color.warning_deep
        Tone.NEUTRAL -> R.drawable.bg_card to R.color.ink
    }

    private fun bindCallerInfo(name: String, phone: String, relation: String) {
        binding.tvCallerAvatar.text = name.firstOrNull()?.toString() ?: "V"
        binding.tvCallerName.text = name
        binding.tvCallerPhone.text = listOf(phone, relation).filter { it.isNotBlank() }.joinToString(" • ")
    }

    /** Honest starting point: nothing has been analyzed yet. */
    private fun bindNeutralVerdict() {
        applyPanel(EvidenceMapper.collecting)
    }
    /** Server-driven verdict extras: tier badge + receipt hash + server challenge phrase. */
    private fun renderServerVerdict(snapshot: VaniRiskBus.Snapshot) {
        val fromLegacyServer = snapshot.serverDriven && snapshot.origin != VaniRiskBus.Origin.LOCAL_HEURISTIC &&
            snapshot.origin != VaniRiskBus.Origin.STATUS
        if (snapshot.listenState == VaniRiskBus.ListenState.LISTENING) {
            binding.tvServerTier.visibility = View.VISIBLE
            binding.tvServerTier.text = snapshot.message
        } else if (fromLegacyServer && !snapshot.tier.isNullOrEmpty()) {
            binding.tvServerTier.visibility = View.VISIBLE
            val mode = if (snapshot.interlockActive) ", interlock latched" else ""
            binding.tvServerTier.text = "Server action: ${snapshot.tier}$mode (legacy format, no acoustic evidence)"
        } else if (!snapshot.serverDriven && snapshot.origin != VaniRiskBus.Origin.STATUS) {
            binding.tvServerTier.visibility = View.VISIBLE
            binding.tvServerTier.text = "On-device demo heuristic (not a verdict)"
        } else {
            binding.tvServerTier.visibility = View.GONE
        }

        if (!snapshot.receiptHash.isNullOrEmpty()) {
            binding.tvReceiptHash.visibility = View.VISIBLE
            binding.tvReceiptHash.text = "Server audit hash: ${snapshot.receiptHash.take(16)} (not a delivery or storage confirmation)"
        } else {
            binding.tvReceiptHash.visibility = View.GONE
        }
        // Server-issued challenge phrase wins over the local demo list.
        if (!snapshot.challengePhrase.isNullOrEmpty()) {
            binding.cardChallengeBox.visibility = View.VISIBLE
            binding.tvChallengePhrase.text = snapshot.challengePhrase
            val instructions = snapshot.challengeInstructions
            binding.tvChallengeResult.text = if (!instructions.isNullOrEmpty()) {
                instructions
            } else {
                "Ask the caller to repeat the phrase above, then grade the response."
            }
            binding.tvChallengeResult.setTextColor(
                ContextCompat.getColor(this, R.color.warning_deep)
            )
            challengeIssuedAtMs = System.currentTimeMillis()
        }
    }

    private fun triggerLivenessChallenge() {
        // Prefer the live server phrase if the backend already issued one.
        val serverPhrase = latestSnapshot?.challengePhrase?.takeIf { it.isNotEmpty() }
        binding.cardChallengeBox.visibility = View.VISIBLE
        if (serverPhrase != null) {
            binding.tvChallengePhrase.text = serverPhrase
            binding.tvChallengeResult.text =
                latestSnapshot?.challengeInstructions
                    ?: "Ask the caller to repeat the phrase above, then grade the response."
        } else {
            val phrases = listOf(
                "Mango, 8, Nadi, 4, Blue",
                "Surya, 9, Chai, 3, Red",
                "Amber, 5, Sagar, 7, Green",
                "Pavan, 2, Bharat, 6, Yellow"
            )
            binding.tvChallengePhrase.text = phrases.random()
            binding.tvChallengeResult.text =
                "Offline demo phrase. Connect the backend for a server-graded challenge."
        }
        binding.tvChallengeResult.setTextColor(ContextCompat.getColor(this, R.color.warning_deep))
        challengeIssuedAtMs = System.currentTimeMillis()

        binding.btnTriggerChallenge.isEnabled = false
        Handler(Looper.getMainLooper()).postDelayed({
            if (!isFinishing && !isDestroyed) binding.btnTriggerChallenge.isEnabled = true
        }, 1800)
    }

    /**
     * Grades what the user heard against the issued phrase.
     * A pass is advisory only — it never clears an active BLOCK interlock.
     */
    private fun gradeLivenessChallenge() {
        val heard = binding.etChallengeResponse.text.toString().trim()
        if (heard.isEmpty()) {
            Toast.makeText(this, "Enter the digits you heard first.", Toast.LENGTH_SHORT).show()
            return
        }
        val latencyMs = (System.currentTimeMillis() - challengeIssuedAtMs).coerceAtLeast(0L)
        val sid = latestSnapshot?.sessionId
        if (sid.isNullOrEmpty()) {
            // Offline: honest local digit check, advisory only (never server-graded).
            val expected = binding.tvChallengePhrase.text.toString().filter { it.isDigit() }
            val got = heard.filter { it.isDigit() }
            val passed = expected.isNotEmpty() && expected == got
            binding.tvChallengeResult.text = if (passed) {
                "Offline check: digits match (not server-graded)."
            } else {
                "Offline check: digits do not match expected $expected (not server-graded)."
            }
            binding.tvChallengeResult.setTextColor(
                ContextCompat.getColor(this, if (passed) R.color.success_deep else R.color.error_tone)
            )
            return
        }
        binding.tvChallengeResult.text = "Grading with backend…"
        VaniChallengeGrader.grade(VaniBackendConfig.httpBase(this), sid, heard, latencyMs) { result ->
            runOnUiThread {
                if (result == null) {
                    binding.tvChallengeResult.text = "Grading failed — backend unreachable."
                    binding.tvChallengeResult.setTextColor(
                        ContextCompat.getColor(this, R.color.error_tone)
                    )
                    return@runOnUiThread
                }
                val conf = result.confidence?.let { " (confidence ${(it * 100).toInt()}%)" } ?: ""
                binding.tvChallengeResult.text = if (result.passed) {
                    "Server grade: PASS$conf — advisory only, interlock unchanged."
                } else {
                    "Server grade: FAIL — treat the call as untrusted."
                }
                binding.tvChallengeResult.setTextColor(
                    ContextCompat.getColor(
                        this,
                        if (result.passed) R.color.success_deep else R.color.error_tone
                    )
                )
                if (latestSnapshot?.interlockActive == true) {
                    Toast.makeText(
                        this,
                        "Interlock stays BLOCK — grading never overrides it here.",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    /**
     * Leave the guard screen. For a live (simulated) call this also stops
     * the guard service via VaniCallRouter.onEnded; otherwise the service
     * keeps the microphone open and streams after the screen is gone.
     * Plain contact details just finish (no service was started for them).
     */
    private fun exitScreen() {
        if (isLiveCall) VaniCallRouter.onEnded(this)
        finish()
    }

    private fun blockAndTerminateCall(callerName: String) {
        AlertDialog.Builder(this)
            .setTitle("Block call and log incident")
            .setMessage("Block this incoming call from $callerName? The call ends and a local incident record is saved on this device only.")
            .setPositiveButton("Block") { _, _ ->
                voiceAnalyzer?.stopListening()
                VaniCallRouter.onEnded(this)
                VaniNotificationHelper.cancelNotification(this)
                Toast.makeText(this, "Call ended. Any incident record stays on this device only.", Toast.LENGTH_LONG).show()
                finish()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun toggleFinancialInterlock() {
        val currentlyActive = VaniScamShieldController.isUserInterlockEnabled
        if (currentlyActive) {
            VaniScamShieldController.setUserInterlockEnabled(false)
            binding.btnInterlock.text = "Financial interlock"
            binding.btnInterlock.setBackgroundResource(R.drawable.bg_button_secondary)
            binding.btnInterlock.setTextColor(ContextCompat.getColor(this, R.color.ink))
            val serverBlock = latestSnapshot?.let { it.interlockActive || it.tier == "BLOCK" } == true
            Toast.makeText(
                this,
                if (serverBlock) "Your shield switch is off. The server BLOCK for this call stays and cannot be released here."
                else "Shield switch off",
                Toast.LENGTH_LONG
            ).show()
        } else {
            VaniScamShieldController.setUserInterlockEnabled(true)
            binding.btnInterlock.text = "Scam Shield Active (Tap to Disable)"
            binding.btnInterlock.setBackgroundResource(R.drawable.bg_button_primary)
            binding.btnInterlock.setTextColor(ContextCompat.getColor(this, R.color.white))

            AlertDialog.Builder(this)
                .setTitle("Scam-Shield Engaged")
                .setMessage(
                    "Active coercion protection enabled for this call:\n\n" +
                        "• Banking OTP and payment notifications are shielded from the screen.\n" +
                        "• Opening banking/UPI apps triggers a critical coercion warning overlay.\n" +
                        "• Incidents are recorded on this device only."
                )
                .setPositiveButton("Understood", null)
                .show()
        }
    }

    private fun checkSpeakerphoneState() {
        val audioManager = getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        if (isLiveCall && !callEnded && !audioManager.isSpeakerphoneOn) {
            binding.cardSpeakerphonePrompt.visibility = View.VISIBLE
        } else {
            binding.cardSpeakerphonePrompt.visibility = View.GONE
        }
    }

    private fun updateHeldNotificationsBadge(count: Int) {
        if (count > 0) {
            binding.cardHeldNotifications.visibility = View.VISIBLE
            binding.tvHeldNotificationsTitle.text = "$count Banking Notification(s) Shielded"
        } else {
            binding.cardHeldNotifications.visibility = View.GONE
        }
    }

    private fun showHeldNotificationsDialog() {
        val items = VaniIncidentLogger.getActiveHeldNotifications()
        val dialogView = LayoutInflater.from(this).inflate(R.layout.dialog_held_notifications, null)
        val container = dialogView.findViewById<android.widget.LinearLayout>(R.id.layoutHeldItems)

        val dialog = AlertDialog.Builder(this)
            .setView(dialogView)
            .create()

        if (items.isEmpty()) {
            val emptyTv = TextView(this).apply {
                text = "No banking notifications currently held."
                setTextColor(ContextCompat.getColor(this@TempContactDetailActivity, R.color.mute))
                setPadding(0, 16, 0, 16)
            }
            container.addView(emptyTv)
        } else {
            for (item in items) {
                val itemView = TextView(this).apply {
                    text = "${item.packageName}\n${item.text}"
                    textSize = spToFloat(12f)
                    setTextColor(ContextCompat.getColor(this@TempContactDetailActivity, R.color.ink))
                    setBackgroundResource(R.drawable.bg_card)
                    setPadding(24, 18, 24, 18)
                }
                val lp = android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    android.widget.LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { setMargins(0, 0, 0, 16) }
                container.addView(itemView, lp)
            }

            val clearBtn = com.google.android.material.button.MaterialButton(this).apply {
                text = "Dismiss All Shielded Alerts"
                setTextColor(ContextCompat.getColor(this@TempContactDetailActivity, R.color.error_tone))
                setBackgroundColor(android.graphics.Color.TRANSPARENT)
                setOnClickListener {
                    VaniIncidentLogger.clearActiveHeldNotifications()
                    updateHeldNotificationsBadge(0)
                    dialog.dismiss()
                    Toast.makeText(this@TempContactDetailActivity, "Shielded alerts dismissed", Toast.LENGTH_SHORT).show()
                }
            }
            container.addView(clearBtn)
        }

        dialogView.findViewById<View>(R.id.btnCloseHeldDialog).setOnClickListener {
            dialog.dismiss()
        }

        dialog.show()
    }

    private fun spToFloat(sp: Float): Float = sp

    override fun onResume() {
        super.onResume()
        speakerPollHandler.post(speakerPollRunnable)
        updateHeldNotificationsBadge(VaniIncidentLogger.getActiveHeldNotifications().size)
    }

    override fun onPause() {
        super.onPause()
        speakerPollHandler.removeCallbacks(speakerPollRunnable)
    }

    private fun detachBusListeners() {
        riskListener?.let { VaniRiskBus.removeListener(it) }
        amplitudeListener?.let { VaniRiskBus.removeAmplitudeListener(it) }
        linkListener?.let { VaniRiskBus.removeLinkListener(it) }
        linkListener = null
        riskListener = null
        amplitudeListener = null
    }

    override fun onDestroy() {
        speakerPollHandler.removeCallbacks(speakerPollRunnable)
        VaniScamShieldController.onHeldNotificationsChanged = null
        detachBusListeners()
        voiceAnalyzer?.stopListening()
        voiceAnalyzer = null
        super.onDestroy()
    }
}