# Paired evaluation protocol v1 (locked)

Issue [#32](https://github.com/BeastAyyG/VaniRakshak/issues/32) · Planning base `78680267796d5c13b9a09af1b35e5b0590c59827` · Machine-readable form: [`paired-protocol-v1.json`](paired-protocol-v1.json) · Code: `ml/paired_eval/`

## Status and limits

- **Locked, owner has not reviewed it.** Rules are locked by the coordinator under the owner's delegation. `approval.owner_signoff` reads `{"by": "coordinator under owner delegation", "date": "2026-12-21", "owner_review": "pending"}`. The owner has not reviewed or signed this protocol. `Protocol.load(require_locked=True)` succeeds, and refuses any copy with a field reverted to `proposed`.
- **Rules are locked, numbers that need data are not.** Per-head, per-seed thresholds and the deployed acoustic boundary stay `null` until a calibration run on real dev scores exists. Nothing here fixes a threshold value.
- **Floors can change only through v1.1.** The cell floors (50 spoof, 20 groups, 500 clean genuine) may be revised if the R42 recovery item finds the original data. That revision is a new, versioned v1.1. v1 is never edited in place.
- **WavLM pinned (2026-12-21), not yet verified locally.** Repo `microsoft/wavlm-base-plus`, revision `4c66d4806a428f2e922ccfa1a962776e232d487b`, `pytorch_model.bin` SHA-256 (Git LFS oid) `3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51`. Read from the public Hugging Face API: <https://huggingface.co/api/models/microsoft/wavlm-base-plus> (revision) and <https://huggingface.co/api/models/microsoft/wavlm-base-plus/tree/main> (file listing and LFS oid). No weights were downloaded. `frontend.verification_before_use.required` stays true: before any extraction, hash the downloaded file and refuse to run unless it equals the pinned digest. Feature cache keys carry both values.
- **Layer merge is a technical choice, not owner approval.** See "Layer merge" below.
- **Short clips:** AASIST-L needs at least 4 WavLM frames (F's finding), so clips under 1,360 valid samples must be excluded as `too_short_for_head`.
- **No historical validation.** C classified R42 as RECONSTRUCTION REQUIRED (issue #30): the manifests, per-trial scores and deploy checkpoint were not found. This protocol supports a reconstruction on fresh approved data. Nothing here reproduces or confirms the docs/17–18 operating point (21.9308, clean FRR 9.45%, worst narrowband miss 21.62%).
- **Nothing was trained or run on real data.** No model inference, checkpoint or data deserialization, GPU execution, WavLM download or paid compute. All tests use small synthetic fixtures.
- Floors (50 spoof trials, 20 groups per cell, 500 clean genuine), the decision gate (mean paired worst-narrowband improvement >= 5 pp, no seed's clean-FRR increase > 2 pp, every candidate worst miss < 50%, bootstrap lower bound > 0) and bootstrap settings follow master plan section 3. Budgets (50 ms p95, 512 MB, cost 0) are the coordinator's chosen values; reasons are in `budgets.budget_rationale`.

## Pinned contract

| Item | Rule |
|---|---|
| Frontend | `microsoft/wavlm-base-plus`, frozen. Revision `4c66d480…487b` and `pytorch_model.bin` SHA-256 `3bb273a6…fe51` pinned; local verification required before use. |
| Features | Hidden states 0–11 (embedding output plus layers 1–11), width 768, 199 frames per 4 s window, cached as float16. |
| Audio | Mono, 16 kHz, 64,000-sample windows. Other sample rates are rejected, not resampled silently. |
| Crop / pad / mask | Centre crop (eval) or seeded random crop (train). Right zero-pad. Frame mask from valid samples; `frame_mask()` always keeps at least one frame so it is never empty, but that does not make a short clip scorable. |
| Minimum clip length | Frames = floor((valid_samples − 400) / 320) + 1. Heads need ≥ 4 frames, so ≥ 1,360 valid samples. Shorter trials must be declared ineligible with `exclusion_reason = too_short_for_head`; an eligible short trial, or that reason on a long enough trial, fails roster validation. |
| Layer merge | One learned softmax over hidden states 0–11 (`merge.weights`, shape (12,)), zero-initialised so it starts as the uniform mean. Same merge for both heads (see below). |
| Normalisation | Zero mean, unit variance over the valid samples, before padding. Differs from `extract_cm_features.py`, which normalises after padding. Do not mix caches. |
| Codec order | Codec is applied to the waveform before feature extraction. All five conditions of a trial share one source window. |
| Conditions | `clean`, `g711u`, `g711a`, `amrnb_12k2`, `amrwb_12k65`. Dev calibration uses the four non-clean ones. Worst-narrowband uses `g711u`, `g711a`, `amrnb_12k2`. `amrwb_12k65` is reporting only. |
| Augmentation pairing | RNG keyed on (seed, epoch, trial_id); identical across heads for a seed. No random augmentation at evaluation. |
| Grouping | `group_id` (source family incl. codec derivatives), `speaker_group_id`, `target_group_id`. None may straddle `train`/`dev`/`lock`. `group_id` is the independence unit. |
| Heads, seeds | `aasist_l`, `mamba2_bidir`; seeds 42, 43, 44, paired by index. |
| Logits | Exactly two, order (spoof, genuine). |
| Score and decision | `score = logit[1] − logit[0]` in float64. Genuine iff `score >= threshold` at full precision. Ties are genuine. |
| Calibration | Per head and seed: 5th percentile (numpy, linear) of pooled genuine **dev** scores over the four non-clean conditions. Threshold stored as full-precision float64 with a `calibration_id`. Thresholds are never borrowed across heads, seeds or recipes. |
| Clean FRR | Genuine clean trials decided spoof / genuine clean trials. |
| Miss | Spoof trials decided genuine / spoof trials per (head, seed, condition, attack). |
| Worst narrowband miss | Max miss over eligible cells with condition in the narrowband set. |
| Eligible roster | Frozen roster file lists every (trial, condition). Exclusions are declared before scoring with a reason from the protocol list. Cells below the floors are reported as ineligible and left out of the maximum. |
| Uncertainty | Paired group bootstrap, 10,000 resamples, resampling unit `group_id`, seed 20260928, sparse-cell policy `error`: a sparse cell blocks the conclusion. Locked. |
| Budgets | Head-only p95 latency and peak memory, locked (audit warnings only). Paid compute: `cost_limit_usd = 0`. |

## Layer merge (technical decision)

Both heads read the same 12 cached hidden states (0–11) through one learned softmax, zero-initialised so the first forward pass is exactly the uniform mean. This matches `AASISTLHead(merge_layers=12)` (`merge.weights`) and gives G's candidate the same input access as the control, so the comparison changes only the sequence head. Initialisation, optimiser, learning rate, weight decay, epoch budget and seeds are identical for both. This is an engineering choice made to keep the comparison paired. It is not owner approval, and the owner may still change it before sign-off. Heads export the protocol's `layer_merge` object in their payload; `load_head` rejects a different merge and a `merge.weights` that is not shape (12,).

## Acoustic calibration

The deployed acoustic boundary is fitted only on a separate calibration split, with per-codec reliability checks on held-out data. `acoustic_calibration.deployed_boundary` stays `null` until that run exists. Paired-eval dev thresholds are for comparison only.

## Still open

Owner review of this protocol (`owner_review: pending`). Real thresholds and the acoustic boundary (null until real dev scores exist). The weights digest must still be verified against a real download before use.

## Schemas

Defined and validated in `ml/paired_eval/schemas.py` (`TRIAL_FIELDS`, `PREDICTION_FIELDS`). One JSON object per line. `NaN`, `Infinity`, duplicate keys, unknown fields and missing fields are rejected.

**Trial (roster) row**, one per (trial, condition): `trial_id`, `group_id`, `speaker_group_id`, `target_group_id`, `label` (`bonafide`|`spoof`), `attack_id` (null for bonafide), `split`, `condition`, `window_start`, `window_end`, `valid_samples`, `input_digest`, `feature_digest`, `eligible`, `exclusion_reason`.

**Prediction row**: `trial_id`, `condition`, `split` (`dev`|`lock`), `head_id`, `seed`, `label`, `attack_id`, `group_id`, `logit_spoof`, `logit_genuine`, `score`, `threshold`, `calibration_id`, `decision`, `feature_digest`, `input_digest`, `model_digest`, `latency_ms`, `peak_memory_mb`.

**Head payload** (`registry.HEAD_PAYLOAD_FIELDS`): `head_id`, `architecture`, `frontend`, `embedding_dim`, `hidden_state_indices`, `num_logits`, `logit_order`, `seed`, `state_dict`, `model_digest`, `protocol_digest`, `calibration`.

## API

```python
from ml.paired_eval.protocol import Protocol
from ml.paired_eval import registry, features, audio_guard, scoring
from ml.paired_eval.schemas import read_jsonl, validate_roster
from ml.paired_eval.audit import audit_run

p = Protocol.load()                                     # Protocol.load(require_locked=True) for a locked run

# Heads
registry.register_head_factory("mamba2_bidir", factory, module_class="<ClassName>")   # G's seam
payload = registry.export_head(module, "aasist_l", seed, p, {"threshold": t, "calibration_id": cid})
loaded  = registry.load_head(payload, p, expected_head_id="aasist_l")                # strict
logits  = registry.forward_logits(loaded.module, features12, frame_mask=None)        # (B, 2) finite

# Scoring rules shared by exporter and auditor
scoring.score_from_logits(ls, lg); scoring.decide(score, thr); scoring.calibrate_threshold(dev_scores)

# Features
feats = features.extract_condition(window, condition, p, extractor, codec_fn, cache)  # codec first
features.assert_cache_matches_fresh(cached, fresh, p)

# Independent audit (does not trust exported decisions or thresholds)
report = audit_run(p, roster_rows, dev_predictions, lock_predictions)
report.ok, report.failures, report.metrics, report.bootstrap, report.gate
```

`audit_run` fails closed. When `ok` is false, `metrics` is `None`. Failure codes: `roster_invalid`, `schema_invalid`, `duplicate_prediction`, `missing_prediction`, `unexpected_prediction`, `missing_head`, `missing_seed`, `missing_condition`, `missing_attack`, `incomplete_cell`, `label_mismatch`, `metadata_mismatch`, `score_mismatch`, `wrong_polarity`, `threshold_mismatch`, `threshold_unverifiable`, `calibration_inconsistent`, `decision_mismatch`, `bad_tie`, `feature_digest_mismatch`, `model_digest_inconsistent`, `no_eligible_narrowband_cell`, `clean_floor_not_met`.

The expected dev grid is every eligible dev genuine trial × four non-clean conditions × heads × seeds. The expected lock grid is every eligible lock trial × five conditions × heads × seeds. The cell table and floors come from the roster, never from predictions.

## Shared failure modes fixed

| Failure | Fix | Where |
|---|---|---|
| Failed audio load became a zero window that kept its label | Training loader aborts, or with `max_load_failures=N` drops the item and counts it. Dev loader and `evaluate_checkpoint_on_audio` abort. Loader thread errors now reach the consumer instead of hanging it. | `ml/train_cm.py`, `ml/evaluate_cm.py` |
| Stale, single-layer or wrong-model feature cache reused by file stem | Legacy extractor reuses a tensor only if its sidecar matches model, layer, crop mode and full source path. New cache is keyed by SHA-256 of the whole contract and re-verifies on read. | `ml/extract_cm_features.py`, `ml/paired_eval/features.py` |
| Scorer built `AASISTLHead(in_dim=…)` and loaded with `strict=False`, dropping merge weights; audio scorer read one layer for a 12-layer-merge checkpoint | `build_aasist_from_legacy` builds the declared head and loads strictly. Audio scorer feeds the merge list via `select_wavlm_features`. Unknown or missing `frontend` is an error instead of a guessed 1024 width. | `ml/evaluate_cm.py`, `ml/paired_eval/registry.py` |

## Integration seams left open

- **G's Mamba-2 head:** G calls `register_head_factory("mamba2_bidir", factory, module_class=...)`. Until then `build_head` raises `HeadNotRegisteredError`; nothing falls back to AASIST-L. A masking head sets `accepts_frame_mask = True`. AASIST-L ignores the mask, so partially padded input is refused unless the caller passes `allow_unmasked_padding=True`.
- **F's trainer** is not edited. F should export through `export_head` and calibrate on the dev split only.
- **`scripts/gpu_pipeline.py`** (historical scorer) is unchanged. It already loads strictly and records an `unreadable` mask, but it skips unloadable checkpoints with a note and uses its own codec and threshold paths. It does not consume this protocol. Routing it through the registry is a separate change to be made with F.
- **`ml/train_cm.py` training** still builds its head directly and has no CLI flag for `max_load_failures`; the default is strict (0), so one corrupt training file now stops the run.
- **Real feature extraction:** `extract_condition` takes an injected extractor and codec function. The WavLM wrapper and the codec chain (ffmpeg G.711 / AMR) are not wired in here and remain untested against real audio.
- **Cache format:** `features.FeatureCache` is not yet used by `train_cm.FeatureDataset` or the legacy extractor's output layout.
- **Latency and memory** fields are recorded and compared with the proposed budgets as warnings only.

## Handoff to F, G and H

Consume the commit named in issue #32 (not a moving branch). F and G run only after sign-off and separate compute approval. H should call `audit_run` on exported rows and compare against its own recomputation, and must not import the training code paths.
