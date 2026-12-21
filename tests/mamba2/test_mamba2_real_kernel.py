"""Real-kernel tests for the Mamba-2 head (issue #34). No fake block anywhere.

Skipped unless CUDA and the pinned ``mamba_ssm`` are present (isolated kernel env only).
Synthetic random tensors only: no real data, no checkpoints.
"""

import io

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mamba_ssm")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

from ml import mamba2_bidir as M  # noqa: E402

DEV = "cuda"


def _feats(b, t, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(b, t, 768, generator=g).to(DEV) for _ in range(12)]


@pytest.fixture(scope="module")
def head():
    h = M.Mamba2BidirHead().to(DEV).eval()
    assert h.uses_real_kernel is True
    print("uses_real_kernel", h.uses_real_kernel, type(h.fwd).__module__)
    return h


def test_real_blocks_are_upstream_mamba2(head):
    assert type(head.fwd).__module__.startswith("mamba_ssm.modules.mamba2")
    assert type(head.bwd).__module__.startswith("mamba_ssm.modules.mamba2")


def test_forward_shapes_finite(head):
    with torch.no_grad():
        pooled, logits = head(_feats(2, 199))
    assert pooled.shape == (2, 64) and logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_padding_invariance(head):
    feats = _feats(1, 120)
    padded = [torch.cat([f, torch.randn(1, 79, 768, device=DEV) * 5], 1) for f in feats]
    mask = torch.zeros(1, 199, dtype=torch.bool, device=DEV)
    mask[:, :120] = True
    with torch.no_grad():
        _, a = head(feats)
        _, b = head(padded, mask)
    assert torch.allclose(a, b, atol=1e-3, rtol=1e-3), (a, b)


def test_valid_frame_reversal_and_unequal_batch(head):
    f1, f2 = _feats(1, 150, 1), _feats(1, 90, 2)
    padded2 = [torch.cat([x, torch.zeros(1, 60, 768, device=DEV)], 1) for x in f2]
    batch = [torch.cat([a, b], 0) for a, b in zip(f1, padded2)]
    mask = torch.zeros(2, 150, dtype=torch.bool, device=DEV)
    mask[0, :] = True
    mask[1, :90] = True
    with torch.no_grad():
        _, lb = head(batch, mask)
        _, l1 = head(f1)
        _, l2 = head(f2)
    assert torch.allclose(lb[0], l1[0], atol=1e-3, rtol=1e-3)
    assert torch.allclose(lb[1], l2[0], atol=1e-3, rtol=1e-3)


def test_finite_gradients():
    h = M.Mamba2BidirHead().to(DEV).train()
    _, logits = h(_feats(2, 199))
    logits.sum().backward()
    bad = [n for n, p in h.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad


def test_strict_save_reload_roundtrip():
    h = M.Mamba2BidirHead().to(DEV).eval()
    buf = io.BytesIO()
    torch.save(h.state_dict(), buf)
    buf.seek(0)
    h2 = M.Mamba2BidirHead().to(DEV).eval()
    h2.load_state_dict(torch.load(buf, map_location=DEV), strict=True)
    x = _feats(2, 199, 3)
    with torch.no_grad():
        assert torch.equal(h(x)[1], h2(x)[1])
    sd = h.state_dict()
    sd["bogus"] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        h2.load_state_dict(sd, strict=True)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_forward_backward(dtype):
    dt = getattr(torch, dtype)
    if dt is torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bf16 needs sm_80+; this GPU is older (not emulated on purpose)")
    h = M.Mamba2BidirHead().to(DEV).train()
    with torch.autocast("cuda", dtype=dt):
        _, logits = h(_feats(2, 199))
    logits.float().sum().backward()
    assert torch.isfinite(logits).all()
    bad = [n for n, p in h.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
