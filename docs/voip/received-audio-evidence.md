# VoIP audio provenance: what is scored (issue #29)

Status: cooperative prototype. Receiver-playback correspondence is NOT verified.

## WebRTC capability finding

Artifact: `com.dafruits:webrtc:123.0.0` AAR, SHA-256
`61D40593C13A2E1BB473A75FF258B967FAF2672635AE4B11772642B66269ECCE`
(`classes.jar` 372 entries, inspected with `jar tf` / `javap -public`).

| Hook | Present in Java API | Use |
|---|---|---|
| `JavaAudioDeviceModule.SamplesReadyCallback` | yes | **Local microphone capture only** (`onWebRtcAudioRecordSamplesReady`). Already used. |
| Remote `AudioTrack` PCM sink (`AudioSink`) | no | `org.webrtc.AudioTrack` has only `setVolume`. |
| Playback tap on `WebRtcAudioTrack` | no | Package-private; exposes `setSpeakerMute` only. No sample callback. |
| `JavaAudioDeviceModule.Builder` | no output callback | Has `setAudioTrackStateCallback`/`ErrorCallback` (state/errors, not samples). |
| `RtpReceiver.setFrameDecryptor(FrameDecryptor)` | native pointer only | `getNativeFrameDecryptor()` returns a `long`; frames are still encoded. Needs JNI/C++. |
| `PeerConnectionFactory.Builder.setAudioProcessingFactory` | native pointer only | `AudioProcessingFactory.createNative()`; render-side post-processing would need JNI/C++. |
| `RTCStatsReport` (`inbound-rtp`) | yes | Counters (samples received, concealed, packets lost, audio level). Correlational, not PCM. |

Conclusion: no Java decoded-receive tap exists in the pinned artifact. A receiver tap needs
native code (custom `AudioProcessing`/ADM) or a different WebRTC build: out of scope, not tested.
Trusted media endpoint (SFU/bot that decodes and scores): not evaluated here; needs separate
review of encryption boundary, consent, latency and cost.

## Paths (sender mic / WebRTC media / receiver playback vs data-channel PCM / scoring)

```
Sender                                   Receiver
mic -> WebRTC capture --(SRTP media)---> decoder -> speaker      [playback; NOT tapped]
        |
        +-> SamplesReadyCallback -> 16k mono -> PcmFrame(origin,gen,seq,sample,t)
              (or test feeder)        --(DataChannel "voip-pcm")--> RemoteStreamTracker
                                                                     | accepted frames only
                                                                     v
                                                       VaniStreamingClient -> scorer
                                                                     v
                                                       verdict -> tracker.acceptVerdict -> banner/event
```

The scored audio is the data-channel copy of the sender's capture. It travels beside the media,
not through the decoder or speaker. Arrival of that PCM proves nothing about what the receiver
hears. The mic-tap copy can also be replaced independently (`testPcmFeeder`); the frame `origin`
records that, as a sender claim.

## Behavior added (B)

- `PcmFrame` header: origin (LIVE_MIC / TEST_FEEDER / reserved VERIFIED_RECEIVED_MEDIA), stream
  generation, seq, start sample, sender monotonic ms. Unframed or malformed payloads never reach the scorer.
- `RemoteStreamTracker` per call: freshness (NO_EVIDENCE/WARMING/FRESH/INVALIDATED), 16000-sample fresh
  window after any invalidation, 1500 ms expiry. Invalidates on mute, gap, loss, overlap, replacement,
  source change, scorer reconnect, delivery failure, call end. Rejects duplicate/late, old generation,
  wrong call/peer, feeder when LIVE_MIC is expected. `playbackClaimAllowed` is always false.
- `VaniStreamingClient`: `sendPcm` returns Boolean and fires `onDeliveryFailure`; `onSessionReset`
  on reconnect/closure; `onEvent` for every v2 event (no `risk_score` needed), `sendControl` for evidence_reset/resync.
- `VoipCallManager`: stamps frames, `setMuted()`, gates every verdict (source freshness, then `VerdictV2Gate`), drops results
  from replaced clients. Listener gains default-bodied `onStreamStatus`, `onVerdictRejected`, `onVerdictV2`, `onEvidenceInvalidated`.

## Wire: verdict-v2.r1 (A, VR-A commit 6f79097)

B now speaks A's canonical contract (`docs/PROTOCOL.md` section 10). Names live in
`ScoringWireAdapter`; no provisional names remain.

- Handshake: `protocol.verdict_schema=2`, `sample_rate=16000`, unique `session_id`,
  `target.mode=none` (no enrolled target is known for a VoIP peer), `target.peer_id=<peer>`.
  `claimed_identity` is never sent. An old server answers with a v1 ack: B then reports
  `legacy_only_evidence` and ignores flat verdicts.
- Verdict: `type=verdict`, `schema_version=2`, `contract_revision=verdict-v2.r1`. Score is
  `acoustic.score` in [0,1] (null unless `acoustic.status=available`). Non-finite, out-of-range,
  unknown enums, a score on an unavailable window, a non-null `acoustic.label` and any missing
  required block are malformed and revoke the previous verdict. B never reads `legacy.*` and
  never derives an acoustic level or label.
- Binding (`VerdictV2Gate`): session via `session_id`, peer via `identity.target.peer_id`,
  evidence generation via `epoch`, strictly increasing `seq`. Expiry maps the server's
  `expires_at_ms` onto the local clock using `issued_at_ms` (offset per verdict), so clock skew
  between devices does not matter. `latch.active` or `interlock_active` is sticky for the session.
  Authorizing needs ALLOW + `authorizes` + `acoustic.available` + no latch + unexpired + current
  epoch + no reset pending + fresh PCM source evidence. `playbackClaimAllowed` stays false.
- Reset: tracker invalidation sends `evidence_reset` (unique `event_id`, current epoch, reason,
  `peer_id`, finite `client_ts_ms`). Mapping: mute->mute, gap/overlap->gap, loss/delivery
  failure->loss, replacement/source change->replacement, reconnect->reconnect (sent on the new
  session after its ack), call end->call_end (sent before the socket closes). The old verdict stops
  authorizing at once. Until `evidence_reset_ack`, every verdict is refused; after it the epoch
  advances and older-epoch verdicts are late. A reset requested while one is unacked is queued.
  `event_rejected` late/out_of_range triggers `resync` and one corrected reset; duplicate adopts
  the epoch; wrong_peer/malformed stay failed closed.

Open seams: A's server does not yet bind the client PCM header (origin/generation/seq/sample);
only B knows which source fed the window. Server-side gap/loss detection is out of A's r1.

## Not verified

Real calls, devices, microphone, receiver playback, relay/TURN behavior, a live round trip against A's v2 server,
JNI tap. Tests are synthetic JVM tests (`RemoteAudioProvenanceTest`, `VerdictV2ContractTest`).

## Reconnect and latch (F5, A commit 1eb9996)

- **Session id = call identity.** `VoipCallManager.scorerSessionId(callId, userId)` gives
  `vc-<callId>-<user>`. `VaniStreamingClient` (v2) reuses it on every reconnect and never
  rotates it; a new call has a new call id and so a new, unlatched session. An ack that echoes a
  different id is refused (fail closed) and never adopted.
- **Ack.** `session_ack.latch` (`active`, `restored`, `reason`, `since_seq`) and `session_ack.policy`
  are parsed. Either source saying latched, or a BLOCK action with no evidence, means latched.
  `VerdictV2Gate.bindSession` sets a restored latch as sticky BLOCK before any verdict or audio and
  the manager shows a RED "BLOCK, restored after reconnect, awaiting fresh audio" banner at once.
  `policy_state` and `evidence_reset_ack` (`latch_restored`, `policy.latch`, `interlock_active`) are parsed too.
- **Sticky.** A reset never clears a latch; a reconnect of the same call keeps a latch seen earlier even
  if the new ack says not latched (for example after a server restart); only a different session id
  starts clean. There is still no release channel (A: no authoritative resolution in r1).
- **Fail closed.** A missing or malformed latch/policy in an ack or control reply makes the latch
  state unknown: nothing authorizes (UNASSESSED) until a well-formed verdict, which always carries
  `policy.latch`, states it.
