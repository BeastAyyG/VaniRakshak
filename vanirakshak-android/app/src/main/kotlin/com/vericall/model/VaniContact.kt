package com.vericall.model

enum class RiskLevel {
    SAFE,
    WARNING,
    DANGER
}

/**
 * Canned demo scenarios for the sample contacts. They are SIMULATED: no audio is
 * analyzed and no score, probability, receipt or authenticity claim exists. They
 * carry only a label that says what the button simulates; the guard screen and
 * notifications must say "simulated" for them (see notif_demo_* strings).
 */
enum class CallScenario(val demoLabel: String) {
    AI_CLONE_ATTACK("Simulated scenario: a caller the demo pretends is an impersonator. Nothing was analyzed."),
    GENUINE_CALL("Simulated scenario: a caller the demo pretends is the real person. Nothing was analyzed, and this is not a verification."),
    SUSPICIOUS_ANOMALY("Simulated scenario: an unclear call. Nothing was analyzed.")
}
data class VaniContact(
    val id: String,
    val name: String,
    val phone: String,
    val relation: String,
    var isVoiceEnrolled: Boolean,
    var enrollmentSec: Int = 15,
    var sampleEmbeddingCount: Int = 3,
    var defaultScenario: CallScenario = CallScenario.AI_CLONE_ATTACK,
    var lastAlertText: String? = null
)
