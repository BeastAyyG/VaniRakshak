# Mamba-2 real-kernel evidence (issue #34, PR #41)

Pinned kernels, built from source, `uses_real_kernel True`, no reference/fake block:
- causal-conv1d `cd81f0413cad2fc1e6f17e785ac39f59aae690cd` (v1.7.0)
- mamba-ssm `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec` (v2.3.2.post1)
- Test tree: PR #41 head `cacf6d0` plus `ml/paired_eval`, `tests/paired_eval`, `docs/evaluation` taken from PR #40 head `e9e3fff`.

| GPU | cc | torch | pytest `tests/mamba2` | precision |
|---|---|---|---|---|
| Kaggle Tesla T4 (private kernel) | 7.5 | 2.11.0+cu130 | 19 passed, 1 skipped, 0 errors | fp32 + fp16 only |
| JarvisLabs A30 (instance destroyed) | 8.0 | 2.9.0+cu126 | 20 passed, 0 skipped | fp32, fp16, bf16 |

The one T4 skip is bf16 (`needs sm_80+`), skipped on purpose, not emulated.
Bench (199 frames, fwd+bwd): T4 about 16-18 ms, A30 about 12 ms; peak memory 191-291 MiB.
A30 install used `--no-deps --force-reinstall` (plain pip replaced torch and broke the extension ABI) and torch 2.9.0 because mamba-ssm needs triton >= 3.5 and the VM nvcc is 12.6. Kernel commits were not changed.
A30 cost: about 28 minutes, roughly INR 18 (estimate). Not tested: sm_120 (RTX 5060), real data, training.
Files: `*-bench.json`, `*-versions.log`, `*-pytest-summary.txt`, `a30-gpu.txt`, `kaggle-run.py` (run script, no credentials).
