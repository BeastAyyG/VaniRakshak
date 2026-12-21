package com.vericall.presentation

import com.vericall.audio.ScoringWireAdapter
import com.vericall.audio.ScoringWireAdapter.AcousticStatus
import com.vericall.audio.ScoringWireAdapter.Action
import com.vericall.audio.ScoringWireAdapter.V2Verdict
import com.vericall.util.VaniRiskBus
import com.vericall.voip.AudioOrigin
import com.vericall.voip.Freshness
import com.vericall.voip.InvalidationReason
import com.vericall.voip.StreamStatus
import java.util.Locale

/**
 * What the call screens and notifications say about the evidence.
 *
 * Contract (verdict-v2.r1, docs/PROTOCOL.md section 10): acoustic evidence,
 * identity evidence and the server policy action are three separate things and
 * are rendered as three separate lines. Nothing here derives an acoustic claim
 * from legacy risk_score, p_spoof, tier, identity or policy. acoustic.label is
 * always null in this revision (no approved boundary), so no line ever says
 * "clone", "synthetic", "spliced", "authentic" or "verified" and no acoustic
 * percentage is shown. Meaning is carried by words and an [icon] glyph, never
 * by colour alone ([tone] is only a hint for a background).
 */
enum class Tone { NEUTRAL, CAUTION, ALERT }

data class EvidencePanel(
    val tone: Tone,
    /** Glyph (kept in the text, so a screen reader and a grey-scale screen still get it). */
    val icon: String,
    /** Short state word for a big label: BLOCK, CHALLENGE, NOT ASSESSED, COLLECTING, ... */
    val stateWord: String,
    val headline: String,
    val acoustic: String,
    val identity: String,
    val policy: String,
    /** Interlock/latch sentence; null when nothing is latched and the state is known. */
    val latch: String? = null,
    /** Provenance / simulation caveat shown under the lines. */
    val note: String? = null,
    /** True only for a fresh server ALLOW with acoustic evidence and no latch. */
    val authorizes: Boolean = false,
    val acousticShort: String = "--",
    val identityShort: String = "--"
) {
    /** One string for TalkBack and for a notification body. */
    fun spoken(): String = listOfNotNull(
        "$stateWord. $headline", latch, "Acoustic: $acoustic", "Identity: $identity", "Policy: $policy", note
    ).joinToString(" ")

    /** Compact notification body: no numbers, no percentages. */
    fun shortBody(): String = listOfNotNull(headline, latch).joinToString(" ")
}

object Glyph {
    const val BLOCK = "\u26D4"   // no entry
    const val CAUTION = "\u26A0" // warning sign
    const val INFO = "\u2139"    // information
    const val WAIT = "\u23F3"    // hourglass
    const val UNKNOWN = "\u2753" // question mark
}

object EvidenceMapper {

    private val REASON_TEXT = mapOf(
        "no_window" to "no audio window has been scored yet",
        "silence" to "the window was silent",
        "insufficient_speech" to "not enough speech in the window",
        "poor_audio_quality" to "audio quality too poor to score",
        "detector_nonfinite" to "the detector returned an unusable result",
        "stub_detector" to "the detector is a placeholder, not a trained model",
        "legacy_only_evidence" to "the server sent legacy fields only, which are not acoustic evidence"
    )

    /** Server-supplied text is data: single line, bounded, no control characters. */
    fun clean(s: String?, max: Int = 48): String {
        val t = (s ?: "").filter { !it.isISOControl() }.trim()
        return if (t.length > max) t.take(max) + "..." else t
    }

    private fun reasonText(r: String?): String =
        r?.let { REASON_TEXT[it] ?: ("reason " + clean(it)) } ?: "no reason given"

    // ------------------------------------------------------------------ verdict-v2.r1

    /**
     * [authorized] is the gate's decision (fresh, acoustic available, no latch,
     * epoch, session). It is never recomputed here.
     */
    fun fromVerdict(v: V2Verdict, authorized: Boolean, origin: AudioOrigin? = null): EvidencePanel {
        val raw = v.raw
        val latched = v.policy.latchActive || v.policy.interlockActive
        val identityBlock = raw.optJSONObject("identity")
        val syntheticIdentity = identityBlock?.optString("backend") == "synthetic"
        val acousticSimulated = v.acoustic.status == AcousticStatus.SIMULATED
        val identitySimulated = v.identity.status == "simulated" || syntheticIdentity
        val action = v.policy.action

        val acousticLine: String
        val acousticShort: String
        when (v.acoustic.status) {
            AcousticStatus.AVAILABLE -> {
                val s = v.acoustic.score
                if (s == null || !s.isFinite()) {
                    acousticLine = "unavailable: the score is missing, so it is not used."
                    acousticShort = "Unavailable"
                } else {
                    acousticLine = String.format(Locale.ROOT, "uncalibrated model score %.3f (not a probability). " +
                        "No label is approved for this score, and a low score is not proof of authenticity.", s)
                    acousticShort = String.format(Locale.ROOT, "score %.3f, uncalibrated", s)
                }
            }
            AcousticStatus.UNAVAILABLE -> {
                acousticLine = "unavailable: " + reasonText(v.acoustic.reason) + "."
                acousticShort = if (v.acoustic.reason == "no_window") "Collecting" else "Unavailable"
            }
            AcousticStatus.SIMULATED -> {
                acousticLine = "SIMULATED evidence, not a real measurement (" + reasonText(v.acoustic.reason) + ")."
                acousticShort = "Simulated"
            }
        }

        val sim = v.identity.similarity?.takeIf { it.isFinite() }
            ?.let { String.format(Locale.ROOT, " (similarity %.2f, provisional thresholds)", it) } ?: ""
        val identityLine: String
        val identityShort: String
        when {
            identitySimulated -> {
                identityLine = "SIMULATED identity comparison, not a real one."
                identityShort = "Simulated"
            }
            else -> when (v.identity.status) {
                "matched" -> {
                    identityLine = "similar to the selected target$sim. This is identity only; it says nothing about whether the audio is genuine."
                    identityShort = "Matches target"
                }
                "mismatched" -> {
                    identityLine = "does not match the selected target$sim. A different speaker is not a voice clone."
                    identityShort = "Differs from target"
                }
                "inconclusive" -> {
                    identityLine = "inconclusive$sim."
                    identityShort = "Inconclusive"
                }
                "unenrolled" -> {
                    identityLine = "the selected target has no enrolled voice, so nothing was compared."
                    identityShort = "Not enrolled"
                }
                "no_target" -> {
                    identityLine = "no target was selected, so nothing was compared."
                    identityShort = "No target"
                }
                else -> {
                    identityLine = "unavailable" + (identityBlock?.optString("reason")?.takeIf { it.isNotBlank() }
                        ?.let { ": " + clean(it) } ?: "") + "."
                    identityShort = "Unavailable"
                }
            }
        }

        val reasons = raw.optJSONObject("policy")?.optJSONArray("reasons")?.let { a ->
            (0 until minOf(a.length(), 5)).mapNotNull { (a.opt(it) as? String)?.let(::clean)?.takeIf(String::isNotEmpty) }
        }.orEmpty()
        val windowAction = raw.optJSONObject("policy")?.optString("window_action")?.takeIf { it.isNotBlank() }
        val policyLine = buildString {
            append(
                when {
                    action == Action.BLOCK -> "server action BLOCK. Do not proceed with any transaction."
                    action == Action.CHALLENGE -> "server action CHALLENGE. Verify the caller by another channel before any payment."
                    action == Action.UNASSESSED -> "server action UNASSESSED: no usable evidence, so no reassurance."
                    authorized -> "server action ALLOW for the current window. This does not prove the caller is genuine."
                    else -> "server action ALLOW, but it does not authorize: " + notAuthorizingWhy(v, latched) + "."
                }
            )
            if (windowAction != null && windowAction != action.name) append(" Latest window alone: ").append(clean(windowAction)).append('.')
            if (reasons.isNotEmpty()) append(" Reasons: ").append(reasons.joinToString(", ")).append('.')
        }

        val latchLine = if (latched) latchSentence(true, false, v.policy.latchSinceSeq?.let { "since window $it" }) else null
        val simNote = if (acousticSimulated || identitySimulated) {
            "SIMULATED evidence: nothing here is a real measurement of this call."
        } else null
        val originNote = when (origin) {
            AudioOrigin.TEST_FEEDER -> "Source is a TEST FEEDER, not a person's voice."
            else -> null
        }
        val note = listOfNotNull(simNote, originNote, COOPERATIVE_NOTE).joinToString(" ")

        val (tone, icon, word) = when {
            latched || action == Action.BLOCK -> Triple(Tone.ALERT, Glyph.BLOCK, "BLOCK")
            action == Action.CHALLENGE -> Triple(Tone.CAUTION, Glyph.CAUTION, "CHALLENGE")
            action == Action.UNASSESSED -> Triple(Tone.NEUTRAL, Glyph.INFO, "NOT ASSESSED")
            authorized -> Triple(Tone.NEUTRAL, Glyph.INFO, "ALLOW (no proof)")
            else -> Triple(Tone.CAUTION, Glyph.CAUTION, "NOT AUTHORIZING")
        }
        val headline = when {
            latched -> "Server BLOCK is latched for this call."
            else -> policyLine.substringBefore('.').replaceFirstChar { it.uppercase() } + "."
        }
        return EvidencePanel(
            tone, icon, word, headline, acousticLine, identityLine, policyLine, latchLine, note, authorized,
            acousticShort, identityShort
        )
    }

    private fun notAuthorizingWhy(v: V2Verdict, latched: Boolean): String = when {
        latched -> "an interlock is latched"
        v.acoustic.status != AcousticStatus.AVAILABLE -> "there is no acoustic evidence"
        else -> "the evidence is stale, expired or from another window"
    }

    private const val COOPERATIVE_NOTE =
        "Prototype relay: the audio scored is the peer's microphone data. It is not confirmed to be what this phone plays."

    // ------------------------------------------------------------------ states without a verdict

    private fun blank(
        tone: Tone, icon: String, word: String, headline: String, acoustic: String = "no result", identity: String = "no result",
        policy: String = "no server action", acousticShort: String = "--", identityShort: String = "--"
    ) = EvidencePanel(tone, icon, word, headline, acoustic, identity, policy, null, null, false, acousticShort, identityShort)

    val idle = blank(Tone.NEUTRAL, Glyph.INFO, "NO CALL", "No call is being scored.")

    val collecting = blank(
        Tone.NEUTRAL, Glyph.WAIT, "COLLECTING", "Collecting audio. Nothing is assessed yet, and that is not reassurance.",
        acoustic = "unavailable: collecting audio.", acousticShort = "Collecting", identityShort = "Collecting"
    )

    val legacyOnly = blank(
        Tone.NEUTRAL, Glyph.INFO, "NOT ASSESSED", "This server sent legacy fields only. Acoustic evidence is unavailable and nothing is authorized.",
        acoustic = "unavailable: " + REASON_TEXT["legacy_only_evidence"] + ".", identity = "not reported in the legacy format.",
        policy = "no verdict-v2 policy; nothing authorizes.", acousticShort = "Unavailable", identityShort = "Unavailable"
    )

    fun unavailable(detail: String?) = blank(
        Tone.NEUTRAL, Glyph.INFO, "NOT ASSESSED", "Scoring is unavailable (" + clean(detail) + "). Nothing is assessed.",
        acoustic = "unavailable.", policy = "no current server action; nothing authorizes.",
        acousticShort = "Unavailable", identityShort = "Unavailable"
    )

    val expired = blank(
        Tone.NEUTRAL, Glyph.WAIT, "EXPIRED", "The last result has expired. Nothing is assessed until a new one arrives.",
        acoustic = "expired; the old result is no longer shown.", identity = "expired.", policy = "expired; nothing authorizes.",
        acousticShort = "Expired", identityShort = "Expired"
    )

    val latchUnknown = blank(
        Tone.CAUTION, Glyph.UNKNOWN, "INTERLOCK UNKNOWN", "The server did not state the interlock, so nothing authorizes.",
        policy = "nothing authorizes until the server states the interlock.", acousticShort = "--", identityShort = "--"
    )

    fun invalidated(wireReason: String): EvidencePanel = blank(
        Tone.NEUTRAL, Glyph.WAIT, "COLLECTING",
        "Earlier evidence was withdrawn (" + clean(wireReason) + "). Collecting fresh audio; nothing is assessed meanwhile.",
        acoustic = "unavailable: earlier window withdrawn.", acousticShort = "Collecting", identityShort = "Collecting"
    )

    /** A scorer result was refused by B's gates. Never leaves a reassuring verdict behind. */
    fun rejected(reason: InvalidationReason): EvidencePanel = when (reason) {
        InvalidationReason.EXPIRED -> expired
        InvalidationReason.MALFORMED_VERDICT -> unavailable("unreadable result discarded")
        InvalidationReason.WRONG_SESSION, InvalidationReason.WRONG_PEER, InvalidationReason.SOURCE_MISMATCH ->
            unavailable("result belonged to a different call or peer and was discarded")
        InvalidationReason.STALE_EPOCH, InvalidationReason.EPOCH_AHEAD, InvalidationReason.DUPLICATE_OR_LATE,
        InvalidationReason.WINDOW_OUT_OF_EPOCH, InvalidationReason.STALE_GENERATION ->
            unavailable("a late or out-of-order result was discarded")
        InvalidationReason.RESET_PENDING -> invalidated("reset in progress")
        else -> unavailable("evidence is not current: " + reason.name.lowercase())
    }

    fun latchSentence(latched: Boolean, restored: Boolean, since: String? = null): String =
        if (latched) {
            "Interlock latched: BLOCK stays for the rest of this call" +
                (if (restored) " (restored by the server after a reconnect, before any new audio)" else "") +
                (since?.let { ", $it" } ?: "") + ". It cannot be released from this phone."
        } else "Interlock not latched."

    /** The panel for a latch seen before (or without) any verdict. */
    fun latchedPanel(restored: Boolean, reason: String?, base: EvidencePanel?, sinceSeq: Long? = null): EvidencePanel {
        val why = reason?.let { clean(it) }?.takeIf { it.isNotEmpty() }
        val detail = listOfNotNull(sinceSeq?.let { "since window $it" }, why?.let { "reason $it" }).joinToString(", ").ifEmpty { null }
        val line = latchSentence(true, restored, detail)
        val b = base ?: blank(Tone.ALERT, Glyph.BLOCK, "BLOCK", "x")
        return b.copy(
            tone = Tone.ALERT, icon = Glyph.BLOCK, stateWord = "BLOCK",
            headline = "Server BLOCK is latched for this call.",
            policy = "server action BLOCK. Do not proceed with any transaction.",
            latch = line, authorizes = false
        )
    }

    // ------------------------------------------------------------------ B's stream status

    fun fromStream(s: StreamStatus): EvidencePanel? = when (s.freshness) {
        Freshness.NO_EVIDENCE, Freshness.WARMING -> collecting
        Freshness.INVALIDATED -> invalidated(s.lastReason?.name?.lowercase() ?: "stream interrupted")
        Freshness.FRESH -> null
    }

    // ------------------------------------------------------------------ legacy (pre-v2) snapshots

    /**
     * Snapshots on VaniRiskBus come from the legacy v1 stream or from local code.
     * Their risk, synthetic and speakerMatch numbers are never shown. A legacy
     * tier is shown as the server's action only, and never authorizes.
     */
    fun fromSnapshot(s: VaniRiskBus.Snapshot): EvidencePanel {
        val origin = when (s.origin) {
            VaniRiskBus.Origin.UNSPECIFIED -> if (s.serverDriven) VaniRiskBus.Origin.SERVER_LEGACY else VaniRiskBus.Origin.LOCAL_HEURISTIC
            else -> s.origin
        }
        val isBlock = s.interlockActive || s.tier == "BLOCK"
        return when (origin) {
            VaniRiskBus.Origin.STATUS -> {
                val b = blank(Tone.NEUTRAL, Glyph.INFO, "STATUS", clean(s.message, 160))
                if (isBlock) latchedPanel(false, null, b) else b
            }
            VaniRiskBus.Origin.LOCAL_HEURISTIC -> {
                val b = blank(
                    Tone.NEUTRAL, Glyph.INFO, "NOT ASSESSED",
                    "On-device demo heuristic only. It is not a verdict and is not shown as one.",
                    acoustic = "no trained detector result on this device.", policy = "no server action; nothing authorizes.",
                    acousticShort = "Unavailable", identityShort = "Unavailable"
                )
                if (isBlock) latchedPanel(false, null, b) else b
            }
            else -> {
                val base = legacyOnly
                when {
                    isBlock -> latchedPanel(false, null, base)
                    s.tier == "CHALLENGE" -> base.copy(
                        tone = Tone.CAUTION, icon = Glyph.CAUTION, stateWord = "CHALLENGE",
                        headline = "Server action CHALLENGE. Verify the caller by another channel before any payment.",
                        policy = "server action CHALLENGE (legacy format)."
                    )
                    s.tier == "ALLOW" -> base.copy(
                        headline = "Legacy server said ALLOW, which is not authorization: there is no acoustic evidence.",
                        policy = "legacy ALLOW; does not authorize."
                    )
                    else -> base
                }
            }
        }
    }

    /** A manual identity check ("is this the enrolled voice?"): identity only, never an acoustic or clone claim. */
    fun identityCheck(available: Boolean, isTarget: Boolean, reason: String?): EvidencePanel = when {
        !available -> blank(
            Tone.NEUTRAL, Glyph.INFO, "NOT ASSESSED",
            "Identity check unavailable (" + clean(reason ?: "backend not reachable") + ").",
            identity = "unavailable.", identityShort = "Unavailable"
        )
        isTarget -> blank(
            Tone.NEUTRAL, Glyph.INFO, "IDENTITY CHECK",
            "The sampled voice is similar to the enrolled voice. This is identity only; it does not show the audio is genuine.",
            identity = "similar to the enrolled voice.", identityShort = "Matches target"
        )
        else -> blank(
            Tone.CAUTION, Glyph.CAUTION, "IDENTITY CHECK",
            "The sampled voice does not match the enrolled voice. A different speaker is not a voice clone; verify who is calling.",
            identity = "differs from the enrolled voice.", identityShort = "Differs from target"
        )
    }
}

/**
 * Per-call presentation state. Pure: fed by the VoipCallManager callbacks (and
 * by tests). Rules: the latch is sticky until the call ends; a restored latch
 * renders BLOCK before any verdict; any rejection, reset, expiry, disconnect or
 * malformed event drops the last verdict so nothing reassuring is left on screen.
 */
class EvidenceTracker {
    private var active = false
    private var latched = false
    private var restored = false
    private var unknown = false
    private var latchReason: String? = null
    private var latchSince: Long? = null
    private var base: EvidencePanel = EvidenceMapper.idle
    /** The scorer gave up (retry limit hit): COLLECTING must not come back until a real verdict does. */
    private var scorerGaveUp = false

    val panel: EvidencePanel get() = render()

    fun onCallActive(isActive: Boolean): EvidencePanel {
        if (!isActive) {
            active = false; latched = false; restored = false; unknown = false; latchReason = null; latchSince = null; scorerGaveUp = false
            base = EvidenceMapper.idle
        } else if (!active) {
            active = true
            base = EvidenceMapper.collecting
        }
        return render()
    }

    fun onVerdict(v: V2Verdict, authorized: Boolean, origin: AudioOrigin?): EvidencePanel {
        if (!active) return render()
        // The gate has already folded the latch into [authorized]; mirror it so it cannot be forgotten.
        if (v.policy.latchActive || v.policy.interlockActive) {
            latched = true
            latchSince = latchSince ?: v.policy.latchSinceSeq
            latchReason = latchReason ?: v.raw.optJSONObject("policy")?.optJSONObject("latch")?.optString("reason")?.takeIf { it.isNotBlank() }
        }
        // A well-formed verdict states the latch itself, so it ends "unknown"; [authorized] already reflects it.
        unknown = false
        scorerGaveUp = false
        base = EvidenceMapper.fromVerdict(v, authorized && !latched, origin)
        return render()
    }

    fun onLatch(isLatched: Boolean, wasRestored: Boolean, isUnknown: Boolean, reason: String?): EvidencePanel {
        if (isLatched) { latched = true; restored = restored || wasRestored; latchReason = latchReason ?: reason }
        unknown = isUnknown && !latched
        if (unknown) base = EvidenceMapper.latchUnknown
        return render()
    }

    fun onRejected(reason: InvalidationReason): EvidencePanel {
        base = EvidenceMapper.rejected(reason)
        return render()
    }

    fun onInvalidated(wireReason: String): EvidencePanel {
        if (scorerGaveUp) return render()
        base = EvidenceMapper.invalidated(wireReason)
        return render()
    }

    fun onStream(s: StreamStatus): EvidencePanel {
        if (!scorerGaveUp) EvidenceMapper.fromStream(s)?.let { base = it }
        return render()
    }

    fun onLegacyOnly(): EvidencePanel { base = EvidenceMapper.legacyOnly; return render() }
    fun onUnavailable(detail: String?): EvidencePanel { base = EvidenceMapper.unavailable(detail); return render() }

    /** Retry limit reached: show "Scoring unavailable" and stay there (fail closed, nothing authorizes). */
    fun onScorerGaveUp(detail: String?): EvidencePanel { scorerGaveUp = true; return onUnavailable(detail) }

    private fun render(): EvidencePanel = when {
        !active -> EvidenceMapper.idle
        latched -> EvidenceMapper.latchedPanel(restored, latchReason, base.takeUnless { it === EvidenceMapper.latchUnknown }, latchSince)
        else -> base
    }
}
