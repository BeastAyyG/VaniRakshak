# Mamba-2 bidirectional head candidate (issue #34)

Status: **unvalidated plumbing**. The real Mamba-2 kernel has not been run. No training, optimizer step, real data or checkpoint was used. No claim of accuracy, speed or superiority is made. Refs [#34](https://github.com/BeastAyyG/VaniRakshak/issues/34); spec source: draft PR #27 docs/20 (`research/issue-26-mamba-prereg`, unsigned); harness: E's `ml/paired_eval` at `d7bb83a` (proposed, unapproved; C blocks historical replay).

## Files
- `ml/mamba2_bidir.py`: head, config metadata, explicit `register()`, read-only `environment_report()`.
- `ml/requirements-mamba2.txt`: isolated dependency spec (placeholders, not installable).
- `tests/mamba2/test_mamba2_bidir.py`: plumbing tests.

## Architecture as implemented
12 hidden states (B,T,768) -> learned softmax layer merge (zero init = uniform mean) -> Linear 768->64 -> LayerNorm -> forward Mamba-2 and independent backward Mamba-2 over valid frames only (valid frames compacted, reversed, order restored) -> concat 128 -> Linear 128->64 -> residual (LayerNorm output) -> zero padded frames -> masked temporal mean -> Linear 64->2, logits `[spoof, genuine]`. `accepts_frame_mask = True`. Starting config d_state 64, d_conv 4, expand 2, headdim 64 (draft; unconfirmed on a kernel).

Construction without `mamba_ssm` raises `ImportError`; via E's registry, an unregistered head raises `HeadNotRegisteredError`. No substitute SSM exists. A fake block is injectable only through `block_factory` and lives in the tests as `_TestOnlyCausalFakeBlock`.

## Blockers
| ID | Blocker | Owner |
|---|---|---|
| B1 | Draft names the upstream repo but pins no immutable revision (nor causal-conv1d/triton/torch builds). Not invented here. | Sign-off of docs/20 (E/coordinator) |
| B2 | Merge operation over the 12 layers is unspecified. Used attentive merge matching the AASIST-L control as an **assumption**. | E/F |
| B3 | No CUDA PyTorch (installed torch 2.14.0+cpu), no `mamba_ssm`, `causal_conv1d`, `triton`. Mamba-2 fused kernels are CUDA-only. | Compute approval |
| B4 | Real-kernel padding invariance, gradients, tiny train-only fit, throughput, memory, latency untested. Draft notes padding may change results in branch-specific kernels. | G after B1-B3 |
| B5 | E's registry is not on `main`; registry tests skip on this branch and were run against `d7bb83a`. | E |
| B6 | F control, E signed protocol, authorized data, compute budget. | E/F/coordinator |

## Recorded environment (read-only, 2026-12-21)
Windows, Python 3.12.10, GPU NVIDIA GeForce RTX 5060 Laptop (8151 MiB), driver 621.01 (CUDA UMD 13.5), torch 2.14.0+cpu (CUDA build none, `cuda.is_available()` False), torchaudio 2.11.0, transformers 5.16.1, numpy 2.5.4. `mamba_ssm`, `causal_conv1d`, `triton` not installed. Mixed-precision and kernel support: unknown/untested.

## Environment checklist for a future pilot (each item recorded in the run manifest)
1. Pinned immutable upstream commits (B1) and a CUDA torch build supporting the GPU architecture (Blackwell needs a matching build); fused kernels import and run on the target.
2. Driver/CUDA/WSL or native Linux, framework, kernel and precision (fp32 first, then intended mixed precision) versions.
3. Forward/backward and save/reload in fp32, then peak VRAM.
4. Confirm the exact config is accepted by the kernel; no silent fallback to a reference implementation (`uses_real_kernel` must be True; log kernel path).
5. Real-kernel tests: shape, valid reversal, padding invariance (compare against unpadded and per-clip runs), finite gradients, tiny train-only overfit, export/reload parity.

## Stop conditions
Stop and report if: upstream revision unpinned; kernel import fails or falls back; padding invariance fails on the real kernel (use length buckets or per-clip inference per the draft, then re-sign); non-finite logits or gradients; any data leaves the approved train split; E's protocol or F's control are unsigned; compute is unapproved.

## Future pilot procedure (not authorized)
After E's signed protocol, F's credible control and separate compute approval: one development-only seed-42 pilot on E's cached features, using E's export/loader, reporting head size, memory, throughput and end-to-end latency with attributable costs. Export raw predictions to H. Then request the six runs. No test-set tuning. A negative or inconclusive result is reported as such.

## Tests run
`python -m pytest tests/mamba2 -q`: 10 passed, 2 skipped (registry tests need E's harness). Against E's harness files (`d7bb83a`, copied in scratch, not committed): `tests/mamba2` plus `tests/paired_eval/test_registry.py` 38 passed. All use the fake block; the real kernel did not run.
