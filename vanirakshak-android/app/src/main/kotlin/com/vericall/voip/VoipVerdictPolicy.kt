package com.vericall.voip

/**
 * Banner types still used by VoipCallManager's listener callback.
 *
 * The former VoipVerdictPolicy (p_spoof thresholds 0.4 / 0.7 mapped to "AI-cloned voice" or
 * a reassuring "nothing detected" label, and tier_override "impostor" read as "unenrolled") was removed:
 * p_spoof is the legacy fused posterior, not an acoustic result (verdict-v2.r1), and no
 * acoustic boundary is approved. Presentation now comes from
 * com.vericall.presentation.EvidencePanel, which separates acoustic, identity and policy.
 */
enum class VoipBannerLevel { NEUTRAL, AMBER, RED }

data class VoipBanner(
    val level: VoipBannerLevel,
    val title: String,
    val detail: String
)
