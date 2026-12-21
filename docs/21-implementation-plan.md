# VaniRakshak implementation plan

**21 December 2026 · Planning only** · All eight source reviews are complete. Implementation, runtime verification, training, deployment and release remain pending. The first milestone is a warning that accurately describes the evidence available for the current caller. No benchmark win is required to fix that.

Reviewed [main at 7868026](https://github.com/BeastAyyG/VaniRakshak/tree/78680267796d5c13b9a09af1b35e5b0590c59827) and [draft experiment at cfea771](https://github.com/BeastAyyG/VaniRakshak/blob/cfea77132bfd0af847e83a4e0f34a965dc6ede75/docs/20-mamba-head-preregistration.md). Source inspection and historical records support this plan. No current pass counts, device performance or model results are claimed. Check revisions before starting.

## 1. Dispatch and ownership

Use the issue for each agent's checklist and evidence. The coordinating PR tracks dependencies and sign-off. Only the coordinator edits the plan and PR summary. Each role below names a future owner, not an active assignment.

| Role and checklist | Priority | Deliverable | Proposed working branch |
|---|---|---|---|
| [A · #28](https://github.com/BeastAyyG/VaniRakshak/issues/28) | P0 | Separate acoustic evidence, identity and server action | `feat/verdict-v2` |
| [B · #29](https://github.com/BeastAyyG/VaniRakshak/issues/29) | P0 | Establish which call audio reaches the scorer | `feat/received-audio` |
| [C · #30](https://github.com/BeastAyyG/VaniRakshak/issues/30) | P0 | Recover R42 evidence and classify what can be reproduced | `no code branch` |
| [D · #31](https://github.com/BeastAyyG/VaniRakshak/issues/31) | P0 | Remove unsupported Android and dashboard verdicts | `fix/client-evidence` |
| [E · #32](https://github.com/BeastAyyG/VaniRakshak/issues/32) | P1 | Freeze a fair paired evaluation and independent audit | `feat/paired-evaluation` |
| [F · #33](https://github.com/BeastAyyG/VaniRakshak/issues/33) | P1 | Establish a defensible AASIST-L reference | `track/aasist-l` |
| [G · #34](https://github.com/BeastAyyG/VaniRakshak/issues/34) | P2 | Validate one bidirectional Mamba-2 challenger | `track/mamba-2` |
| [H · #35](https://github.com/BeastAyyG/VaniRakshak/issues/35) | P0 | Independently verify the application, research and phone evidence | `test/independent-verification` |

### Start order once authorized

| Stage | Can work in parallel | Required handoff before advancing |
|---|---|---|
| P0 · Evidence and contracts | A drafts the verdict schema. B checks audio provenance. C inventories approved backups. D designs client states. H records a stub baseline. E may draft the experiment rules. | A and B agree on sample, timing and stream semantics. Owner reviews the contract and A01–A10. C returns a recovery classification even if blocked. |
| P1 · Product | A implements the agreed server contract, B implements the approved transport design and D updates consumers against the same fixture version. | H checks compatible combinations and rejects stale, fabricated or misattributed results. A verified playback claim also requires the audio tests below. |
| P1 · Research | E prepares shared evaluation infrastructure. F investigates replay if C has traceable originals. G may review the candidate specification only. | E supplies one approved shared revision. F supplies a defensible control or an explicit blocker. Historical replay and new paired training have different requirements. |
| P2 · Experiments and calls | Once approved, F and G run a matched development pilot before any full comparison. Separately, H may assess a known baseline on phones after product and audio checks. | H independently verifies offline evidence. Candidate phone testing requires an offline pass. A baseline call cannot establish candidate performance. |
| P3 · Release | Coordinator assembles evidence and outstanding risks. | Owner separately approves any integration, deployment or publication. A model win alone never enables a transaction block. |

**Critical paths** · Product A + B → D integration → H. Research C + E → F → paired F/G → H. Missing R42 data blocks historical reproduction. It does not block the product work, deterministic fixtures or a separately approved reconstruction with suitable data.

### Prevent conflicting changes

1. Before an authorized slice, the coordinator records one writer, issue, base SHA, exact file list, dependencies and permitted actions. Use one branch and worktree per writer. Record any dirty or ignored assets first. Stop on overlapping claims or unexpected changes. Never reset or clean another worktree.
2. A owns server/session/fusion, SDK, protocol and canonical fixtures. B owns VoipCallManager.kt, VaniStreamingClient.kt including parsing, WebRTC dependencies and signaling. D owns display, Android risk presentation and notifications, VoipCallActivity.kt, VoipVerdictPolicy.kt, VaniCallGuardService.kt and frontend. B asks D for any UI-side test feeder change. A, B and D agree on the message format before client work starts.
3. C reports privately. E alone owns shared training, scoring, manifests, model registry, export and audit changes. F and G own their respective experimental modules and tests. G isolates its dependency specification. Runtime adapters, root dependencies, CI and new shared files need explicit allocation. H owns independent verification tests and reports only. Each writer owns their own unit tests.
4. Exchange immutable schema, fixture and input revisions. E and the coordinator reconcile [PR #27](https://github.com/BeastAyyG/VaniRakshak/pull/27) once before sharing a base with F and G. Keep [PR #24](https://github.com/BeastAyyG/VaniRakshak/pull/24) separate. Changes never propagate automatically between worktrees. Any contract revision triggers a compatibility review and affected tests.
5. Submit small, single-owner changes only when authorized. Use “Refs #…” in future PRs. Do not auto-close umbrella issues. The coordinator checks dependencies on an isolated integration revision and H reruns affected checks. No direct edits to main, shared plan branch or another owner's branch. No merge implied by an issue checkbox.

## 2. Product corrections

### A and D · Make the evidence legible

[Fusion](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-backend/vanirakshak/risk/fusion.py#L27-L54) combines identity, acoustic and contextual evidence. The [server](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-backend/vanirakshak/server/app.py#L645-L753) reuses the fused value for acoustic anomaly and vocoder fields. The [live dashboard](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/frontend/app/page.tsx#L482-L573) can infer authenticity, splicing or cloning from policy, fill in missing receipt information and assert retention verification. The [Android manual identity path](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-android/app/src/main/kotlin/com/vericall/service/VaniCallGuardService.kt#L354-L398) assigns fixed 4/95 synthetic and 98/8 match percentages. Remove unsupported conclusions across REST, WebSocket, SDK, alerts, timeline, exports, notifications, local fallback and VoIP.

**Proposed verdict_v2** · Agree on field types, ranges, units, nulls, expiry and version negotiation before changes. Keep legacy semantics during transition. Current clients can discard nested-only events. Test both old and new combinations. New clients on legacy evidence show acoustic assessment unavailable. Retire old mappings only after review.

| Evidence | Contract and required behavior |
|---|---|
| Provenance | Pseudonymous call, track and stream generation, sequence, window sample bounds, sample rate, source, monotonic time mapping, expiry and server acknowledgement. Distinguish cooperative PCM, verified received media and test feeder. |
| Reliability | assessment_status, reason, audio_quality, detector mode and model/calibration IDs. Distinguish collecting, insufficient speech, poor quality, stale, unavailable, simulated and assessed. No reassuring default. |
| Acoustics | Nullable spoof_score with higher values more suspicious, server acoustic_level and explicit transform. Use valid acoustic evidence only. No probability interpretation until calibrated. No copied 0.4/0.7 bands or independent vocoder claim without supporting validation. |
| Identity | Explicit target and provenance, nullable speaker_similarity and identity_status. Distinguish matched, mismatched, unenrolled, unavailable and simulated. A blank claim can resolve to a default anchor in the [current server](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-backend/vanirakshak/server/app.py#L138-L152). That cannot identify the peer. |
| Action | Separate fraud_risk, reasons, recommended_action and authoritative interlock state. A disconnect, simulated drill or missing field cannot grant authorization. Separate trusted verification is needed for any future real transaction decision. |

### Shared acceptance fixtures for A, B, D and H

| ID | Required result across applicable clients |
|---|---|
| A01 / A02 | Same valid acoustic input, different identity or context. Acoustic score and label stay constant even when policy changes. |
| A03 | Strong voice match cannot suppress acoustic suspicion. Show both results. |
| A04 | Silence, too little speech, poor audio or unavailable detector gives a reason without an acoustic percentage or reassurance. |
| A05 | Missing claim, loaded fallback anchor, confirmed unenrolled and simulated ASV remain distinct. Manual identity verification never supplies acoustic evidence. |
| A06 | Malformed, nonfinite, out-of-range, duplicate, late and wrong-peer events cannot establish or refresh a verdict. |
| A07 | A null override clears the previous reason. A latched action remains until authoritative resolution. |
| A08 | Test below, at and above each approved boundary and oscillating windows. Clients reproduce server levels, persistence and reset rules. |
| A09 | Identity-only changes cannot create acoustic boundaries or clone reports. No fabricated receipt, retention or payment status. |
| A10 | Mute, gaps, loss, replacement, reconnect and call end invalidate current evidence. Reject late callbacks, require a fresh window and resync action state. |

### B · Establish audio provenance

[VoipCallManager](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-android/app/src/main/kotlin/com/vericall/voip/VoipCallManager.kt#L399-L531) forwards a peer microphone copy via a data channel. A WAV/TTS feeder can alter that copy independently. Receiving samples does not prove scoring or playback. Inspect the pinned WebRTC artifact before choosing a decoded receiver tap. Evaluate a trusted media endpoint only with a review of encryption boundaries, consent, latency and cost. Keep the cooperative prototype label until the new path is verified. Do not claim cellular interception.

Use distinct synthetic direction markers before the media split and compare receiver playback references against scorer input. Test each direction, overlap, intentional feeder mismatch, mute, loss, jitter, reconnect, peer replacement and TURN relay. Record aligned eligible duration, drift, missing/duplicate frames, lag and time unavailable. Wrong-peer or stale decisions always fail.

**Proposals awaiting approval** · Clean-link alignment ≥99%, p95 absolute lag ≤250 ms, drift ≤20 ms/min, flag unexplained gaps over 300 ms and detect input loss within 500 ms. Input-loss timing differs from verdict expiry. Set expiry using measured processing, network and hop timing. Verify the configured 4.04 s stream window and 1 s hop against 4 s model inputs. These are design targets, not measured performance.

## 3. Recovery and paired research

### C and F · Identify the reference

| Artifact | What the record establishes |
|---|---|
| Docs/16 R42 | Earlier run, epoch 8. Its exploratory recalibration near 21.59 belongs to docs/19. |
| Docs/17 R42 training | Recovered file digest checked against the supplied record. Epoch 7, development EER 4.474%, minDCF 0.4486 and embedded EER threshold about 27.7639. No inference reproduced. |
| VoIP deployment | [Tracked launcher](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/ops/launch_backend.cmd#L6-L9) names cm_docs17_R42_Tmc3_deploy.pt. The artifact and full-precision calibration are missing. The [phase 1 snapshot](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/docs/voip/phase1-backend.md#L36-L43) reports synthetic speaker verification. |
| Default configuration | The default demo uses stubs. AASIST without a weight override points to the older cm_aasist.pt. Inspect actual mode, hash, architecture, loading compatibility, threshold, offset and frontend after first inference. |

[Docs/17](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/docs/17-confirmatory-codec-retrain-results.md#L35-L65) reports that augmentation reduced average worst narrowband misses from 58.92% to 19.91%. R43 rejected 12.13% of clean genuine speech against an 11.27% ceiling. [Docs/18](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/docs/18-dose-response-and-third-seed-preregistration.md#L168-L205) adds a third seed, giving 20.84% mean worst miss. The clean rejection rule still failed. None of these historical results constitutes a new comparison.

1. Preserve original bytes, row order, source, timestamps, hashes, labels, frontend and codec versions and launch logs privately. Seek gate_split_608k.tsv, dev.tsv, referenced audio and p2/gate/incumbent.npz. Include train.tsv for training equivalence. Do not substitute unrelated local manifests or treat the D2 hash as R42 proof.
2. Check g3/all, g3/s42 and g4/all separately for subset.npz, summaries and score shards. Each complete pass could contain 100 gate and 20 development shards. Check exact score keys, coverage, positions, masks and provenance. Existing shards can be reused and duplicate positions overwritten. Preserve originals and isolate outputs. The historical training command can delete a checkpoint without a completion marker.
3. Follow the [historical scorer](https://github.com/BeastAyyG/VaniRakshak/blob/cc4699cde6562a6249a77f76ec47b0d77f935d55/scripts/gpu_pipeline.py#L303-L316) with seed 20260928. Sample up to 4,000 genuine and 1,000 per sorted spoof category, map sorted dump positions to TSV row indices and independently select genuine development rows. Reconcile selected 20,000 gate and 4,000 development examples with retained counts by condition. Compare exact decisions and full-precision calibration before comparing published rounding.
4. Targets from the [aggregate report](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/data/docs17_telephony.json#L1-L139) are 21.9308 rounded, 9.45% clean false rejection and 21.62% worst narrowband miss on G.711 A-law/A31. AMR-WB A30 at 23.60% is outside that maximum. Predeclare numerical tolerances on development data. Investigate every discrepancy. Matching three rounded results cannot certify parity.
5. Traceable inputs permit a replay proposal. Scores alone permit an audit of saved outputs. If only replacement data is available, seek approval for a clearly labelled new reference. Otherwise pause model execution. Verify runtime parity separately with identical windows through audio preparation, frontend, hidden states, raw logits, threshold and offset, including strict key checks. The [adapter](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/vanirakshak-backend/vanirakshak/detectors/cm_aasist.py#L174-L191) uses non-strict loading.

### E · Freeze a common comparison before training

- Separate historical regression from untouched confirmation. Group source, speaker, target, near-duplicates and codec derivatives together. Freeze disjoint splits, complete trial and attack roster, required cell counts and independent-group floors, exclusions and uncertainty rules. No locked labels in model selection.
- Pin WavLM revision and digest, precision, mono 16 kHz, 64,000-sample windows, seeded training crops, centered evaluation crops, normalization, original and valid lengths. Apply identical raw codec treatments before extraction. Reject failed inputs instead of labelled silence. The [training loader](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/ml/train_cm.py#L162-L187) can return a zero window on error.
- Use hidden states 0–11 before merging, each with width 768. Initialize separate learned 12-weight softmax merges identically. Do not rely on a single layer-5 file or a stem match. [AASIST-L](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/ml/aasist_model.py#L294-L343) has no length mask. Separate waveform padding from batch padding. Verify frontend and both heads with the same valid-length rules, short-clip exclusions and evaluation invariance to unrelated padding. Preserve historical padding for replay.
- Prefer deterministic paired extraction or a bounded cache. At 199 frames, twelve FP16 states require about 3.5 MiB per window and 623 GiB for one pass over 182,357 windows before overhead. Verify storage and I/O before committing to a cache. Key and verify tensors by source, transform, crop, seed, epoch, condition and frontend digest. Compare stratified samples against fresh extraction.
- Build an isolated experimental model registry and strict exporter. The [trainer](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/ml/train_cm.py#L1031-L1047) hardcodes AASIST-L and the [scorer](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/scripts/gpu_pipeline.py#L714-L803) constructs it directly. Require the correct architecture and frontend for every head. Allow different embedding widths, with exactly two logits in spoof, genuine order.
- Freeze trial IDs, group IDs, label, attack, split, condition, input and feature digests, transform parameters, eligibility and exclusions. Export per head, seed and trial-condition row both logits, raw score, exact threshold and calibration ID, decision, timing and model digest. Store command, environment, split hashes, error counts and run ID alongside. Keep private rows outside Git.

### F and G · One controlled head swap

Keep AASIST-L as the reference. Reuse prior controls only with proven equivalence. Otherwise establish a fresh paired reference. The [candidate for issue #26](https://github.com/BeastAyyG/VaniRakshak/issues/26) uses a 768→64 projection, LayerNorm, independent forward and reverse Mamba-2 passes, restoration of valid frames, 128→64 projection, residual, masking, temporal mean and two logits. Proposed model width 64, state dimension 64, convolution width 4, expansion 2 and head dimension 64. Reverse only valid frames. This bidirectional design needs a completed window.

1. Record OS, device, memory, driver, Python, PyTorch, CUDA or ROCm, exact package commits and actual kernel. Verify full and intended mixed precision, shapes, length limits, padding, valid reversal, gradients, a tiny train-only fit, strict reload and export order. Stop on incompatible kernels. Label any diagnostic substitute separately.
2. After reference, protocol and budget approval, compare a short development-only seed-42 pilot. Pair sample order, transformations, loss, optimizer, step budget, stopping and selection. Measure parameters, throughput, peak memory, cost and cold/warm p50/p95 for preprocessing, WavLM, head and total latency. A pilot cannot select a winner.
3. After pilot review authorize or decline paired runs for 42, 43 and 44. Calibrate each head and seed using the full-precision fifth percentile of genuine development scores pooled across G.711 μ-law, G.711 A-law, AMR-NB 12.2 and AMR-WB 12.65. Freeze the quantile method and threshold. Genuine logit minus spoof logit at or above threshold means genuine. Exclude policy and UI scores from the model benchmark.
4. H checks 30 predictions per eligible source trial across five conditions including clean, three seeds and two heads. Compare to an independent roster. Reject leaked groups, missing attacks, undersized required cells, duplicate or missing positions, nonfinite values and inconsistent decisions. The [draft auditor](https://github.com/BeastAyyG/VaniRakshak/blob/cfea77132bfd0af847e83a4e0f34a965dc6ede75/scripts/vanirakshak_eval_audit.py#L35-L103) trusts exported decisions, cannot detect entirely omitted trials and reports candidate minus control. Recompute the improvement with the opposite sign.

**Proposed decision requiring sign-off** · Report rejected clean genuine over retained clean genuine, and accepted spoofs over retained spoofs for each attack and codec. Show denominators, all tied worst cells, candidate performance at the control's worst cells, macro mean, EER and minDCF. Worst narrowband miss uses both G.711 variants and AMR-NB. Require mean paired control-minus-candidate improvement ≥5 percentage points, each seed’s clean rejection increase ≤2 points and every candidate worst miss <50%.

E proposes paired 95% group bootstrap intervals using 10,000 resamples, keeping heads, seeds and codecs together and recalculating both maxima. Approve the random seed, sparse-cell handling, group floors, uncertainty on guards and positive lower bound requirement before evaluation. Uncertain benefit or unacceptable operational cost retains the reference. No automatic promotion.

## 4. H · Independent acceptance and release decisions

The [tracked Tier 1 suite](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/tests/e2e/test_tier1_feature_coverage.py) has 95 definitions. Some check file presence. The documented higher tiers and combined runner are absent from this revision. Default pytest discovery targets the backend. [Integration checks](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/scripts/integration_check.py#L592-L594) count a skipped live authentication check as successful and use client environment settings for model assertions. All four [demo clips](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/data/demo/ground_truth.json) are labelled as having no real clone. Keep historical numbers separate from fresh evidence.

| Independent check | Required evidence after approval |
|---|---|
| Isolated baseline | Use explicit stub mode and disable external alerts and audio services. Run backend and tests/e2e separately, integration and docs, frontend lint and production build, Android unit tests and debug build, then signaling. Record environment, commands, exit status, counts and every skipped or unavailable check. |
| Server and clients | Inspect actual health, WebSocket JSON handshake, acknowledgement, PCM and verdicts. On a new real socket send binary first, require 1003 with no traceback, then a healthy session. An earlier [follow-up](https://github.com/BeastAyyG/VaniRakshak/blob/78680267796d5c13b9a09af1b35e5b0590c59827/docs/voip/phase4-followup.md#L40-L66) reports this fix. Recheck A01–A10 across all supported combinations. |
| Real detector | Verify actual post-inference mode, loaded weight and frontend hashes, anchor, threshold, offset and synthetic flags. Treat fallback as a failed real-model check. Separate cooperative demo, scored test file and decoded playback evidence. |
| Phone study | Require consent, protected transport, approved retention, known weights, explicit target handling and proven source correspondence. Test a physical device plus emulator with consented genuine, genuine impostor, authorized spoofs and Hindi samples. Report files, codec simulations and real calls separately. |
| Outcomes | Freeze speaker and call counts, networks, warning deadline, error ceilings, minimum coverage and resource limits first. Report genuine calls with any false warning, spoof calls without a timely warning including unavailable results, no-decisions, coverage, episodes, changes per minute and detected-call delay with misses alongside. Use call denominators, clock uncertainty, capture, network, inference and display timings. |
| Release | Owner reviews residual defects, authentication, secrets, data handling, alerts, challenge and transaction evidence, actual hosted content and rollback. Do not infer a financial action or cellular interception. Treat carrier screening and background ringing separately. No release from test counts alone. |

## 5. Decision record and handoff

For each slice record **verified, partial, blocked or untested**, revision, scope, changed files, reproducible checks, expected versus observed results, skips and exclusions, cost, unresolved risk and the next owner. Keep evidence private by default. When authorized, post only redacted summaries and review links in the owning issue.

Before execution, record the owner’s decision for each applicable item in the coordinating PR. Leave the other tracks independent.

- **Product** · Approve the schema, explicit profile selection, compatibility window, warning rules and independent verification policy.
- **Media** · Approve the capture path, consent and transport boundaries, timing targets and test conditions.
- **Recovery** · Choose replay, saved-score audit, approved reconstruction or hold based on C’s inventory.
- **Research** · Sign the paired input contract, decision rule, group and sample floors, device and cost ceilings. Approve pilot and full runs separately.
- **Release** · Require H’s independent evidence and an explicit owner decision. A checked task records reviewed evidence only.
