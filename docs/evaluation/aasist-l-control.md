# AASIST-L control and replay adapter (draft, unapproved)

Issue [#33](https://github.com/BeastAyyG/VaniRakshak/issues/33) · Branch `track/aasist-l` · Base `78680267796d5c13b9a09af1b35e5b0590c59827` · Consumes E's harness, issue #32, PR #40, commit `400ffb74c4c499fc1c16cf25fd9271a939e2a9f5` (previously `d7bb83a`).

## Status and limits

- **Pre-training only.** No training, optimizer step, real model inference, real checkpoint/data/audio load, WavLM download, GPU use, production-default change or historical-parity claim was made. Every test uses random tensors and tiny randomly initialised heads.
- **E's protocol is proposed and unapproved.** Floors, budgets, the decision gate and bootstrap settings are E's proposals. Nothing here is evidence about a trained model.
- **C's classification is RECONSTRUCTION REQUIRED** (issue #30). Historical replay is blocked. A fresh paired control on approved data is the only route left, and it cannot claim parity with docs/17 or docs/18.

## Code (F ownership)

| File | Role |
|---|---|
| `ml/aasist_l_control/_shared.py` | Finds E's `ml.paired_eval` through `VR_PAIRED_EVAL_ROOT` (both trees have a regular `ml` package, so `PYTHONPATH` alone would shadow one). Imports only; copies and edits nothing. |
| `ml/aasist_l_control/adapter.py` | Registers the `aasist_l` factory with E's registry. Strict `export` / `load`. `legacy_checkpoint_to_payload` converts an in-memory `train_cm` checkpoint dict to an uncalibrated payload. `AasistLRunner` handles per-sample valid lengths. |
| `ml/aasist_l_control/replay.py` | `run_control`: scores E's roster, calibrates per seed on development genuine rows of the four non-clean conditions only, emits E's prediction rows. `recompute_decisions`, `audit_control` (wraps E's `audit_run`). |
| `ml/aasist_l_control/parity.py` | `compare_stages` (inputs, features, logits, thresholds, offsets, decisions, each reported), `runtime_llr`, `runtime_style_window`. |
| `tests/aasist_l_control/` | 47 synthetic tests. Without E's harness only one test is collected, and it skips with the reason. |

### Contract implemented

- Head: `AASISTLHead(in_dim=768, merge_layers=12)`, 89,076 parameters, input a list of 12 float32 hidden states (indices 0 to 11, width 768), output `(B, 2)` ordered (spoof, genuine). Score is `logit[1] - logit[0]` in float64; genuine iff `score >= threshold`, ties genuine.
- Fail-closed loading (tested): missing keys, extra keys, wrong width (1024), wrong layer count (6-layer merge), single-layer head, wrong `hidden_state_indices`, wrong architecture, wrong head id, wrong frontend, wrong logit order or count, digest mismatch, tampered state dict, other protocol digest, unknown or missing payload fields, seed outside 42/43/44, non-finite calibration.
- Historical `eer_threshold` and `operating_threshold` are never copied into a calibration (the protocol forbids borrowing thresholds).
- **Valid length.** AASIST-L cannot mask frames: `forward` views the first `4 * (T // 4)` frames as four spectral nodes and BatchNorm sees every frame, so zero-padded input changes the logits (tested). E's registry therefore refuses partially padded input. `AasistLRunner` trims each sample to its valid frames (rule: `audio_guard.frame_mask`) and runs same-length groups. In eval mode this is exact: results equal the unpadded run, do not depend on padding content, and do not depend on batch composition (tested, atol 1e-5).
- **Minimum length.** The head needs at least 4 frames (about 1,360 samples). E's mask rule keeps at least 1. The runner refuses shorter rows rather than guessing. E added `too_short_for_head` at `400ffb7`: a roster row below 1,360 valid samples must be ineligible with that reason, and E's schema rejects it otherwise. The scorer also refuses such a row (`adapter.require_head_minimum`).

## Preprocessing semantics (protocol versus deployed scorer)

| Step | E protocol | Deployed scorer (`detectors/cm_aasist.py:236-247`) | Consequence |
|---|---|---|---|
| Crop | centre crop to 64,000 | centre crop to 64,000 | same |
| Pad | right zero-pad, frame mask | right zero-pad, no mask, all 199 frames scored | differs for audio under 4 s |
| Normalise | zero mean, unit variance over valid samples, before padding | over the whole window, after padding | identical for audio of 4 s or more (tested); differs under 4 s (tested) |
| Checkpoint load | strict | `strict=False`, `AASISTLHead(in_dim=...)` (`:174-191`) | a mismatched checkpoint can load silently at runtime |
| Threshold | per head and seed, full precision, dev only | `operating_threshold` from the checkpoint, minus `natural_offset` | parity needs both compared (`parity.compare_stages`) |

Feature caches made by `ml/extract_cm_features.py` (normalised after padding) must not be mixed with protocol caches. Calling this out is E's finding; F confirms it for AASIST-L.

## Artifact and provenance crosswalk

Evidence is C's read-only inventory (issue #30). "Verified" means C hashed or read it; nothing was loaded or executed. F did not open the recovered R42 file.

| | Training R42 | Deploy R42 | Default runtime model |
|---|---|---|---|
| Identity | docs/17 arm R, seed 42, `cm_docs17_R_s42.pt`, 404,071 bytes | `cm_docs17_R42_Tmc3_deploy.pt`, named in `ops/launch_backend.cmd:6-9` | `data/cm_aasist.pt` when `VR_CM_AASIST_WEIGHTS` is unset (`cm_aasist.py:79-84`), 402,507 bytes in this checkout |
| SHA-256 | `085ffb54df35f53a2df2b605528ca1947a0bc03214114cb296dd303c34d1a08d`, matches the supplied digest | **absent**, no digest exists | not hashed by F |
| Status | verified, bytes present | **not found**; nothing shows it equals the training file | size differs from the R42 file, so it is a different artifact; relation to R42 is unestablished |
| Embedded metadata (opcode inspection only) | WavLM base-plus, 16 kHz, 4 s, seed 42, codec p=0.2, best epoch 7, dev EER 4.474%, minDCF 0.4486, `eer_threshold` 27.7638889, `layer_index=5` with `merge_layers=12` (merge takes precedence at historical `ml/train_cm.py:498-516`) | unknown | unknown |
| Operating threshold | not stored in the checkpoint; the reported `T_mc3` is 21.9308 (`docs17_telephony.json`, 2-decimal) | full-precision `T_mc3` unrecoverable | `eer_threshold` or `operating_threshold` of the file |
| Scoring inputs | none found | none | none |

Evidence classes, kept separate:

| Class | What it needs | Available now |
|---|---|---|
| **Saved-score audit** | per-trial scores or logits (`p2/gate/incumbent.npz`, `p1/dev/incumbent.npz`, `g3/*`, `g4/*` shards), manifests, thresholds | **No.** Only 2-decimal aggregates (clean FRR 9.45%, worst narrowband miss 21.62%). Exact denominators and the full-precision threshold cannot be recovered. |
| **Audio replay** | the training R42 file plus gate and dev manifests with original bytes and order plus the referenced audio plus codec/frontend versions | **No.** Manifests, audio and run logs are absent. |
| **Runtime parity** | deploy file, calibration record and the same inputs scored by both paths, compared stage by stage | **No.** Deploy file and calibration record are absent. |
| **Fresh paired control** | approved data, E sign-off, compute | **Not yet.** Code and synthetic tests are ready; real execution is blocked on approvals. |

The embedded threshold (27.7639) differs from the reported one (21.9308), so the checkpoint alone does not reproduce the reported operating point.

### Exact reconstruction blocker

No per-trial score file, no gate/dev/train manifest (`gate_split_608k.tsv`, `dev.tsv`, `train.tsv`), no referenced audio, no deploy checkpoint and no calibration record exist on approved local sources. The original volume (former `A:` and `C:\vr-out`) is not mounted. A lead only: the D2 report records `gate_manifest_sha256 0696d10b8721a077662cc277ebd185e2e04df34ff6309a24a5f4a17e2a9b5f7e`, which can identify the gate file if it turns up. The 4,000 dev genuine selection has no recorded hash.

### Smallest data request (C's list, for the storage owner)

1. Saved-score audit (minimum): `gate_split_608k.tsv`, `dev.tsv`, `train.tsv` with original bytes; `p2/gate/incumbent.npz`, `p1/dev/incumbent.npz`; `g3/s42`, `g3/all`, `g4/all` (`subset.npz`, `heads_telephony.json`, 100 gate and 20 dev shards each); `backend_serve.log`.
2. Runtime parity: add `cm_docs17_R42_Tmc3_deploy.pt` (about 0.4 MB) and any calibration record.
3. Replay: add the referenced audio, or at least a hash listing (path, size, SHA-256) first. Ship audio only after replay is approved.

If none of this can be found, only a fresh control on newly approved data remains, with no historical parity claim.

## Verified synthetically (and only synthetically)

Shape and contract: 12 hidden states each reach the logits; their order matters; two-logit order; finite forward and backward in train mode with gradients on every parameter and every hidden state; strict save and reload with bit-identical logits and digest; deterministic exports; valid-length trimming and padding invariance; replay calibration on dev rows only (changing lock features cannot move a threshold); per-seed thresholds; full-precision score and decision recomputation including a 2-decimal rounded threshold flipping a decision; E's `audit_run` accepting the control rows and catching a tampered decision or threshold; deterministic replay; fail-closed replay on seed, digest, shape, dtype, NaN, grid and missing-dev errors.

## Not verified

Real-checkpoint behaviour, WavLM features, codec chain, real-audio normalisation, latency and memory (rows record `peak_memory_mb = 0.0` unless the caller supplies it), the historical operating point, any R42 number, any deploy parity. The stand-in candidate rows used in the audit test (control rows relabelled) only prove the plumbing, not a head comparison.

## Commands

Prerequisite: a checkout of E's commit and `VR_PAIRED_EVAL_ROOT` pointing at it (PowerShell):

```powershell
git -C <E-checkout> checkout 400ffb74c4c499fc1c16cf25fd9271a939e2a9f5
$env:VR_PAIRED_EVAL_ROOT = "<E-checkout>"
python -m pytest tests/aasist_l_control -q -p no:cacheprovider          # F, 47 synthetic tests
python -m pytest vanirakshak-backend/tests/test_cm_aasist.py vanirakshak-backend/tests/test_ml_train_defaults.py vanirakshak-backend/tests/test_cm_finetuned_guard.py -q
```

### Future replay or fresh control (NOT RUNNABLE today)

Preconditions, all required: (1) owner sign-off of E's protocol (`Protocol.load(require_locked=True)` must pass; WavLM revision and weights digest pinned); (2) approved data and a frozen roster with feature digests; (3) separate compute approval and cost cap; (4) H review of this adapter. Then, per seed 42, 43, 44, on the approved machine:

1. Train a fresh AASIST-L (`ml/train_cm.py`, 12-layer attentive merge) under E's paired augmentation keying. Not run here.
2. Convert the checkpoint in memory: `payload = adapter.legacy_checkpoint_to_payload(torch.load(path, weights_only=False), seed, protocol)` or export the module with `adapter.export(...)`. Unpickling a checkpoint is a code-execution risk; only do it for files the owner produced.
3. Extract features with E's `features.extract_condition` (codec first, then frozen WavLM, hidden states 0 to 11, cached as float16).
4. `run = replay.run_control({42: p42, 43: p43, 44: p44}, roster_rows, provider, protocol)`, then `replay.audit_control(protocol, roster_rows, run, g_dev, g_lock)` with G's rows, and H recomputes independently from the rows.
5. A historical replay additionally needs the C data above and may only claim parity if `parity.compare_stages` passes every stage on the same inputs.

## Handoff

- **E:** done at `400ffb7` (`too_short_for_head`); confirm that thresholds recorded as `calibration_id` strings stay opaque; decide how a control-only audit should report the absent head (today `missing_head` is correct but noisy); note that `scripts/gpu_pipeline.py` still uses its own threshold and codec paths.
- **G:** use `register_head_factory("mamba2_bidir", ...)` as E documents. Do not reuse AASIST-L's padded-input workaround: Mamba-2 masks, AASIST-L trims. Thresholds are per head and seed.
- **H:** review `adapter.py` strictness, the dev-only calibration, and the preprocessing table above. Recompute decisions from rows with your own code. The 47 tests are shape and contract checks, not model evidence.
