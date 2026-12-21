package com.vericall.presentation

import com.vericall.util.VaniRiskBus.Link

/** Words on the guard screen header. Pure, so a test can pin them. */
object GuardScreenText {

    /** The chip under the caller name follows the real stream state. */
    fun chip(link: Link): String = when (link) {
        Link.NONE -> "Starting guard"
        Link.ARMED -> "Listening on this phone - server not streaming yet"
        Link.CONNECTING -> "Connecting to server"
        Link.STREAMING -> "Live - streaming 16 kHz"
        Link.RECONNECTING -> "Server connection lost - reconnecting"
        Link.OFFLINE -> "Server offline - on-device only"
        Link.ENDED -> "Call ended - not streaming"
    }

    fun badge(link: Link): String = if (link == Link.ENDED) "CALL ENDED" else "LIVE CALL"

    /** After the call the last verdict stays visible, labelled as a final summary and never as live. */
    fun finalSummary(last: EvidencePanel?): EvidencePanel {
        val base = last ?: EvidenceMapper.idle.copy(stateWord = "NOT ASSESSED", headline = "No verdict was produced during this call.")
        return base.copy(
            headline = "Final summary of the ended call: " + base.headline,
            note = listOfNotNull("This is not live. The call has ended.", base.note).joinToString(" "),
            authorizes = false
        )
    }
}
