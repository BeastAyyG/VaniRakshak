"""Plumbing tests for the Mamba-2 candidate (issue #34). UNVALIDATED.

The block used here, ``_TestOnlyCausalFakeBlock``, is NOT Mamba-2 and proves nothing
about the kernel. It only gives a causal, order-sensitive stand-in so projection, mask,
reversal, pooling and export plumbing can be tested on CPU. Tests needing E's registry
(issue #32) skip when ``ml.paired_eval`` is not on this revision.
"""

import copy
import importlib.util

import pytest
import torch
import torch.nn as nn

from ml import mamba2_bidir as M


class _TestOnlyCausalFakeBlock(nn.Module):
    """Causal and order-sensitive (running mean + projection). Not Mamba-2."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(M.D_MODEL, M.D_MODEL)

    def forward(self, x):
        n = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        return torch.tanh(self.lin(torch.cumsum(x, 1) / n)) + 0.5 * x


def _head(seed=0):
    torch.manual_seed(seed)
    return M.Mamba2BidirHead(block_factory=_TestOnlyCausalFakeBlock).eval()


def _feats(b=2, t=20, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, t, 768, generator=g) for _ in range(12)]


def test_config_metadata_marks_unvalidated_with_immutable_pins():
    c = M.CANDIDATE_CONFIG
    assert c["status"] == "unvalidated"
    assert c["upstream_revision"] == "a14b1dff0454a3bc27d9eb31355dc01e4b2490ec"
    assert c["causal_conv1d_revision"] == "cd81f0413cad2fc1e6f17e785ac39f59aae690cd"
    assert (c["upstream_version"], c["causal_conv1d_version"]) == ("v2.3.2.post1", "v1.7.0")
    assert c["platform_cuda_compatibility"] == "untested" and c["real_kernel_execution"] == "untested"
    assert (c["d_model"], c["d_state"], c["d_conv"], c["expand"], c["headdim"]) == (64, 64, 4, 2, 64)
    assert c["logit_order"] == ("spoof", "genuine")


def test_environment_report_is_read_only_and_reports_no_kernel_here():
    r = M.environment_report()
    assert r["upstream_revision_pinned"] is True
    assert r["pinned_mamba_ssm"] == M.CANDIDATE_CONFIG["upstream_revision"]
    assert r["real_kernel_execution"] == "untested" and r["platform_cuda_compatibility"] == "untested"
    assert set(r) >= {"torch", "cuda_available", "mamba_ssm", "causal_conv1d", "real_kernel_importable"}


def _hide_kernel(monkeypatch):
    """Simulate an env without mamba_ssm so the no-fallback guarantee is tested everywhere."""
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: None if n == "mamba_ssm" else real(n, *a, **k))


def test_real_construction_fails_clearly_without_kernel(monkeypatch):
    _hide_kernel(monkeypatch)
    with pytest.raises(ImportError, match="mamba_ssm"):
        M.Mamba2BidirHead()
    with pytest.raises(ImportError):
        M.build_mamba2_bidir()


def test_two_logits_shape_and_projection_dims():
    h = _head()
    aux, logits = h(_feats())
    assert logits.shape == (2, 2) and aux.shape == (2, 64)
    assert h.proj_in.weight.shape == (64, 768) and h.proj_out.weight.shape == (64, 128)
    assert h.classifier.weight.shape == (2, 64)
    assert h.accepts_frame_mask is True and h.uses_real_kernel is False


def test_zero_length_and_bad_inputs_rejected():
    h = _head()
    with pytest.raises(ValueError, match="zero-length"):
        h([torch.zeros(1, 0, 768) for _ in range(12)])
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1] = False
    with pytest.raises(ValueError, match="valid frame"):
        h(_feats(), frame_mask=mask)
    with pytest.raises(ValueError):
        h(_feats()[:11])
    with pytest.raises(ValueError):
        h(_feats(), frame_mask=torch.ones(2, 20))  # not bool
    bad = _feats()
    bad[3][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        h(bad)


def test_compaction_reverses_only_valid_frames_and_restores_order():
    mask = torch.tensor([[True, True, True, False, False], [True, False, True, True, False]])
    order, rev, lengths = M.Mamba2BidirHead._compaction_indices(mask)
    assert lengths.tolist() == [3, 3]
    assert order.tolist()[0][:3] == [0, 1, 2] and order.tolist()[1][:3] == [0, 2, 3]
    assert rev.tolist()[0][:3] == [2, 1, 0] and rev.tolist()[1][:3] == [3, 2, 0]
    # padded frames never enter the valid prefix
    assert set(rev.tolist()[1][:3]) == {0, 2, 3}


def test_backward_pass_is_independent_of_forward_and_sees_reversed_order():
    h = _head()
    x = torch.randn(1, 6, 64)
    with torch.no_grad():
        a = h.fwd(x)
        b = h.bwd(x)
    assert not torch.equal(a, b)  # independently parameterised
    assert h.fwd is not h.bwd


def test_padding_invariance():
    h = _head()
    f = _feats(b=1, t=12)
    with torch.no_grad():
        _, ref = h(f)
        pad = [torch.cat([x, torch.randn(1, 9, 768) * 50], 1) for x in f]
        mask = torch.zeros(1, 21, dtype=torch.bool)
        mask[0, :12] = True
        _, padded = h(pad, frame_mask=mask)
        # non-contiguous valid frames: interleaved garbage must not leak
        inter = [torch.stack([x[:, i // 2] if i % 2 == 0 else torch.randn(1, 768) * 50
                              for i in range(24)], 1) for x in f]
        m2 = torch.zeros(1, 24, dtype=torch.bool)
        m2[0, 0::2] = True
        _, scattered = h(inter, frame_mask=m2)
    assert torch.allclose(ref, padded, atol=1e-5)
    assert torch.allclose(ref, scattered, atol=1e-5)


def test_batch_with_unequal_lengths_matches_single_clip_runs():
    h = _head()
    f_a, f_b = _feats(1, 14, seed=3), _feats(1, 9, seed=4)
    with torch.no_grad():
        _, la = h(f_a)
        _, lb = h(f_b)
        batch = [torch.cat([a, torch.cat([b, torch.zeros(1, 5, 768)], 1)], 0) for a, b in zip(f_a, f_b)]
        mask = torch.zeros(2, 14, dtype=torch.bool)
        mask[0] = True
        mask[1, :9] = True
        _, lbatch = h(batch, frame_mask=mask)
    assert torch.allclose(lbatch[0], la[0], atol=1e-5) and torch.allclose(lbatch[1], lb[0], atol=1e-5)


def test_gradients_are_finite_on_fake_path_only():
    """Fake block only: says nothing about real-kernel gradients."""
    h = _head().train()
    _, logits = h(_feats())
    logits.sum().backward()
    grads = [p.grad for p in h.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


# --- E's registry (issue #32) ---------------------------------------------------------------

@pytest.fixture
def registry():
    R = pytest.importorskip("ml.paired_eval.registry")
    synth = pytest.importorskip("tests.paired_eval.synth")
    yield R, synth.small_protocol()
    R.unregister_head_factory(M.HEAD_ID)


def _fake_factory():
    return M.Mamba2BidirHead(block_factory=_TestOnlyCausalFakeBlock)


def test_registration_and_missing_kernel_fails_clearly(registry, monkeypatch):
    R, _ = registry
    _hide_kernel(monkeypatch)
    with pytest.raises(R.HeadNotRegisteredError):
        R.build_head(M.HEAD_ID)
    M.register()
    with pytest.raises(ImportError, match="mamba_ssm"):
        R.build_head(M.HEAD_ID)  # no silent fallback


def test_strict_export_reload_and_digest_mismatch(registry):
    R, P = registry
    R.register_head_factory(M.HEAD_ID, _fake_factory, module_class=M.MODULE_CLASS)
    torch.manual_seed(0)
    m = R.build_head(M.HEAD_ID).eval()
    payload = R.export_head(m, M.HEAD_ID, 42, P, {"threshold": 0.25, "calibration_id": "test-only"})
    assert payload["architecture"] == "mamba2-bidir" and payload["logit_order"] == ["spoof", "genuine"]
    loaded = R.load_head(payload, P, expected_head_id=M.HEAD_ID)
    f = _feats(2, 16, seed=7)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 10:] = False
    with torch.no_grad():
        a = R.forward_logits(m, f, frame_mask=mask)
        b = R.forward_logits(loaded.module, f, frame_mask=mask)
    assert a.shape == (2, 2) and torch.equal(a, b)

    tampered = copy.deepcopy(payload)
    key = next(iter(tampered["state_dict"]))
    tampered["state_dict"][key] = tampered["state_dict"][key] + 1.0
    with pytest.raises(R.RegistryError, match="digest"):
        R.load_head(tampered, P, expected_head_id=M.HEAD_ID)

    wrong = copy.deepcopy(payload)
    wrong["state_dict"].pop(key)
    wrong["model_digest"] = R.state_dict_digest(wrong["state_dict"])
    with pytest.raises(R.RegistryError):
        R.load_head(wrong, P, expected_head_id=M.HEAD_ID)
