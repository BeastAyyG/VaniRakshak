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
  on reconnect/closure; `onTypedEvent` for typed verdicts (no `risk_score` needed).
- `VoipCallManager`: stamps frames, `setMuted()`, gates every verdict (legacy and typed), drops results
  from replaced clients. Listener gains default-bodied `onStreamStatus`, `onVerdictRejected`, `onTypedVerdict`.

## Seam to reconcile with A (provisional, isolated in `ScoringWireAdapter`)

Candidate names, all unapproved: typed marker `type` in {`verdict_v2`,`verdict.v2`} or `schema_version`>=2;
optional echoes `call_id`, `peer`, `stream_generation`, `window_end_sample`, `session_id`; score at
`acoustic.spoof_score` (nullable, non-finite => malformed). Range checks, thresholds, identity and action
fields are A's. The server does not yet echo `stream_generation`/`window_end_sample`; until it does,
binding is by tracker state at receipt time, so a late verdict inside the expiry window can still be shown.
The sender frame header is B-owned and not yet on the server wire; A needs the same `origin`/generation/seq/
sample semantics in the handshake or window envelope to cross-check.

## Not verified

Real calls, devices, microphone, receiver playback, relay/TURN behavior, server round trip with typed events,
JNI tap. Tests are synthetic JVM tests (`RemoteAudioProvenanceTest`).
