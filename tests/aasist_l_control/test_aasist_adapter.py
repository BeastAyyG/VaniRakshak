"""Strict exporter/loader, fail-closed checkpoints and head contract. SYNTHETIC shape/contract tests:
a pass here says nothing about a real trained AASIST-L."""

import copy

import numpy as np
import pytest
import torch

from ml.aasist_l_control import adapter
from ml.aasist_l_control.adapter import AasistLAdapterError, AasistLRunner
from ml.paired_eval import registry as R
from ml.paired_eval import scoring
from ml.aasist_model import AASISTLHead

from .synth import hidden, small_protocol, tiny_head

P = small_protocol()
CAL = {"threshold": 0.123456789012345, "calibration_id": "cal-1"}


@pytest.fixture(autouse=True)
def _registered():
    adapter.register()
    yield


@pytest.fixture(scope="module")
def payload():
    adapter.register()
    return adapter.export(tiny_head(0), 42, P, CAL)


def test_registers_factory_with_E_registry_without_touching_it():
    adapter.register()
    m = R.build_head("aasist_l")
    assert type(m).__name__ == "AASISTLHead" and m.in_dim == 768 and m.merge_layers == 12
    assert R._FACTORIES["aasist_l"] is adapter.aasist_l_factory


def test_export_load_roundtrip_exact(payload):
    loaded = adapter.load(payload, P, require_calibration=True)
    assert loaded.threshold == CAL["threshold"] and loaded.seed == 42
    f = hidden(2, 30)
    ref = tiny_head(0)
    with torch.no_grad():
        a = AasistLRunner(loaded).logits(f)
        b = R.forward_logits(ref, f)
    assert torch.equal(a, b)


def test_payload_fields_and_contract(payload):
    assert set(payload) == set(R.HEAD_PAYLOAD_FIELDS)
    assert payload["architecture"] == "aasist-l" and payload["frontend"] == "microsoft/wavlm-base-plus"
    assert payload["hidden_state_indices"] == list(range(12))
    assert payload["logit_order"] == ["spoof", "genuine"] and payload["num_logits"] == 2
    assert "merge.weights" in payload["state_dict"] and payload["state_dict"]["merge.weights"].shape == (12,)


def test_exports_are_deterministic():
    a = adapter.export(tiny_head(3), 43, P)
    b = adapter.export(tiny_head(3), 43, P)
    assert a["model_digest"] == b["model_digest"]
    assert a["model_digest"] != adapter.export(tiny_head(4), 43, P)["model_digest"]
    assert a["protocol_digest"] == P.digest


def _mut(payload, **kw):
    p = copy.copy(payload)
    p.update(kw)
    return p


def _with_sd(payload, sd):
    return _mut(payload, state_dict=sd, model_digest=R.state_dict_digest(sd))


def test_missing_key_fails_closed(payload):
    sd = dict(payload["state_dict"])
    sd.pop("merge.weights")
    with pytest.raises(R.RegistryError, match="does not fit"):
        adapter.load(_with_sd(payload, sd), P)


def test_extra_key_fails_closed(payload):
    sd = dict(payload["state_dict"])
    sd["extra.weight"] = torch.zeros(3)
    with pytest.raises(R.RegistryError, match="does not fit"):
        adapter.load(_with_sd(payload, sd), P)


def test_wrong_width_state_dict_fails_closed(payload):
    sd = dict(payload["state_dict"])
    sd["proj.weight"] = torch.zeros(64, 1024)  # WavLM-large width
    with pytest.raises(R.RegistryError, match="does not fit"):
        adapter.load(_with_sd(payload, sd), P)


def test_wrong_layer_count_state_dict_fails_closed(payload):
    sd = dict(payload["state_dict"])
    sd["merge.weights"] = torch.zeros(6)  # 6-layer merge
    with pytest.raises(R.RegistryError, match="does not fit"):
        adapter.load(_with_sd(payload, sd), P)


def test_single_layer_head_state_dict_fails_closed():
    single = AASISTLHead(in_dim=768, merge_layers=None)
    sd = {k: v.clone() for k, v in single.state_dict().items()}
    base = adapter.export(tiny_head(0), 42, P)
    with pytest.raises(R.RegistryError, match="does not fit"):
        adapter.load(_with_sd(base, sd), P)


def test_wrong_hidden_state_indices_fail_closed(payload):
    for idx in (list(range(1, 12)), [5], list(range(13)), list(reversed(range(12)))):
        with pytest.raises(R.RegistryError, match="hidden_state_indices"):
            adapter.load(_mut(payload, hidden_state_indices=idx), P)


def test_wrong_architecture_head_and_frontend_fail_closed(payload):
    with pytest.raises(R.RegistryError, match="architecture"):
        adapter.load(_mut(payload, architecture="mamba2-bidir"), P)
    with pytest.raises(R.RegistryError, match="mamba2_bidir"):
        adapter.load(_mut(payload, head_id="mamba2_bidir"), P)
    with pytest.raises(R.RegistryError, match="frontend"):
        adapter.load(_mut(payload, frontend="microsoft/wavlm-large"), P)
    with pytest.raises(R.RegistryError, match="embedding_dim"):
        adapter.load(_mut(payload, embedding_dim=1024), P)


def test_logit_order_and_count_fail_closed(payload):
    with pytest.raises(R.RegistryError, match="two logits"):
        adapter.load(_mut(payload, logit_order=["genuine", "spoof"]), P)
    with pytest.raises(R.RegistryError, match="two logits"):
        adapter.load(_mut(payload, num_logits=3), P)


def test_digest_mismatch_and_tamper_fail_closed(payload):
    with pytest.raises(R.RegistryError, match="model_digest"):
        adapter.load(_mut(payload, model_digest="0" * 64), P)
    sd = {k: v.clone() for k, v in payload["state_dict"].items()}
    sd["out_layer.bias"] = sd["out_layer.bias"] + 1.0  # bytes changed, digest not updated
    with pytest.raises(R.RegistryError, match="model_digest"):
        adapter.load(_mut(payload, state_dict=sd), P)
    with pytest.raises(R.RegistryError, match="protocol digest"):
        adapter.load(_mut(payload, protocol_digest="1" * 64), P)


def test_unknown_missing_fields_and_seed_fail_closed(payload):
    with pytest.raises(R.RegistryError, match="payload fields invalid"):
        adapter.load(_mut(payload, surprise=1), P)
    p = dict(payload)
    p.pop("seed")
    with pytest.raises(R.RegistryError, match="payload fields invalid"):
        adapter.load(p, P)
    with pytest.raises(R.RegistryError, match="seed"):
        adapter.load(_mut(payload, seed=7), P)
    with pytest.raises(R.RegistryError):
        adapter.export(tiny_head(0), 7, P)


def test_missing_calibration_refused_when_required(payload):
    uncal = adapter.export(tiny_head(0), 42, P)
    assert adapter.load(uncal, P).threshold is None
    with pytest.raises(R.RegistryError, match="no calibration"):
        adapter.load(uncal, P, require_calibration=True)
    with pytest.raises(R.RegistryError, match="finite"):
        adapter.load(_mut(payload, calibration={"threshold": float("nan"), "calibration_id": "x"}), P)


def test_exporter_rejects_wrong_architecture_modules():
    with pytest.raises(AasistLAdapterError, match="merge_layers"):
        adapter.export(AASISTLHead(in_dim=768, merge_layers=None).eval(), 42, P)
    with pytest.raises(AasistLAdapterError, match="merge_layers"):
        adapter.export(AASISTLHead(in_dim=768, merge_layers=6).eval(), 42, P)
    with pytest.raises(AasistLAdapterError, match="in_dim"):
        adapter.export(AASISTLHead(in_dim=1024, merge_layers=12).eval(), 42, P)
    with pytest.raises(AasistLAdapterError, match="expected AASISTLHead"):
        adapter.export(torch.nn.Linear(2, 2), 42, P)


def test_legacy_checkpoint_conversion_strict_and_never_borrows_thresholds():
    head = tiny_head(1)
    ck = {"architecture": "aasist-l", "frontend": "microsoft/wavlm-base-plus", "merge_layers": 12,
          "state_dict": head.state_dict(), "eer_threshold": 27.7638889, "operating_threshold": 21.9308,
          "layer_index": 5}
    pl = adapter.legacy_checkpoint_to_payload(ck, 42, P)
    assert pl["calibration"] is None  # historical thresholds are provenance only
    assert adapter.load(pl, P).threshold is None
    for bad in ({"frontend": "microsoft/wavlm-large"}, {"merge_layers": None}, {"merge_layers": 6},
                {"architecture": "mamba"}, {"frontend": None}):
        with pytest.raises((AasistLAdapterError, R.RegistryError)):
            adapter.legacy_checkpoint_to_payload({**ck, **bad}, 42, P)
    sd = dict(head.state_dict())
    sd.pop("merge.weights")
    with pytest.raises(R.RegistryError):
        adapter.legacy_checkpoint_to_payload({**ck, "state_dict": sd}, 42, P)


def test_E_registry_refuses_to_run_padded_input_through_raw_head():
    h = tiny_head(0)
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[1, 20:] = False
    with pytest.raises(R.RegistryError, match="cannot mask padded frames"):
        R.forward_logits(h, hidden(2, 30), frame_mask=mask)
    R.forward_logits(h, hidden(2, 30), frame_mask=torch.ones(2, 30, dtype=torch.bool))  # full mask is fine


def test_registry_rejects_wrong_feature_count_and_nonfinite():
    h = tiny_head(0)
    with pytest.raises(R.RegistryError, match="12"):
        R.forward_logits(h, hidden(1, 20)[:11])
    bad = hidden(1, 20)
    bad[3][0, 0, 0] = float("nan")
    with pytest.raises(R.RegistryError, match="non-finite"):
        R.forward_logits(h, bad)


# ---- head behaviour -------------------------------------------------------------------------

def test_all_twelve_hidden_states_reach_the_logits():
    h = tiny_head(0)
    base = hidden(1, 30)
    with torch.no_grad():
        ref = h(base)[1]
        for i in range(12):
            f = [x.clone() for x in base]
            f[i] = f[i] + 3.0 * torch.randn_like(f[i])
            assert not torch.allclose(h(f)[1], ref, atol=1e-7), f"hidden state {i} does not influence logits"


def test_hidden_state_order_matters_when_merge_is_non_uniform():
    h = tiny_head(0)
    with torch.no_grad():
        h.merge.weights.copy_(torch.linspace(-2, 2, 12))
        f = hidden(1, 30)
        a = h(f)[1]
        b = h(f[::-1])[1]
    assert not torch.allclose(a, b, atol=1e-6)


def test_wrong_hidden_state_count_rejected_by_head_and_runner():
    h = tiny_head(0)
    with pytest.raises(ValueError, match="expected 12"):
        h(hidden(1, 20)[:11])
    with pytest.raises(ValueError, match="expected 12"):
        h(hidden(1, 20) + hidden(1, 20)[:1])
    with pytest.raises(ValueError, match="list"):
        h(hidden(1, 20)[0])  # single tensor into a merge head
    runner = AasistLRunner(adapter.load(adapter.export(h, 42, P), P))
    with pytest.raises(AasistLAdapterError, match="list of 12"):
        runner.logits(hidden(1, 20)[:11])


def test_two_logit_order_is_spoof_then_genuine():
    h = tiny_head(0)
    f = hidden(2, 30)
    with torch.no_grad():
        base = h(f)[1]
        assert base.shape == (2, 2)
        h.out_layer.bias.add_(torch.tensor([-5.0, 5.0]))
        shifted = h(f)[1]
    assert torch.allclose(shifted - base, torch.tensor([[-5.0, 5.0]] * 2), atol=1e-5)
    # +5 on index 1 raises the genuine score; scoring rule is logit[1] - logit[0].
    s0 = scoring.score_from_logits(float(base[0, 0]), float(base[0, 1]))
    s1 = scoring.score_from_logits(float(shifted[0, 0]), float(shifted[0, 1]))
    assert s1 == pytest.approx(s0 + 10.0, abs=1e-4)


def test_finite_forward_and_backward_in_train_mode():
    torch.manual_seed(0)
    h = adapter.aasist_l_factory().train()
    f = [x.requires_grad_(True) for x in hidden(3, 40)]
    logits = h(f)[1]
    assert logits.shape == (3, 2) and torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 1]))
    loss.backward()
    grads = [p.grad for p in h.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert h.merge.weights.grad is not None and float(h.merge.weights.grad.abs().sum()) > 0
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in f)  # every hidden state gets gradient


def test_save_reload_parity_bitwise(tmp_path):
    h = tiny_head(5)
    pl = adapter.export(h, 44, P, CAL)
    path = tmp_path / "head.pt"
    torch.save(pl, path)
    reloaded = torch.load(path, weights_only=True)
    a = adapter.load(reloaded, P, require_calibration=True)
    assert a.model_digest == pl["model_digest"] and a.threshold == CAL["threshold"]
    f = hidden(3, 30, seed=9)
    with torch.no_grad():
        assert torch.equal(AasistLRunner(a).logits(f), R.forward_logits(h, f))
    # Re-export of the reloaded module reproduces the digest.
    assert adapter.export(a.module, 44, P, CAL)["model_digest"] == pl["model_digest"]


# ---- valid-length handling and padding invariance ---------------------------------------------

def test_raw_head_is_not_padding_invariant_which_is_why_the_runner_trims():
    h = tiny_head(0)
    f = hidden(1, 40)
    padded = [torch.cat([x[:, :24], torch.zeros(1, 16, 768)], dim=1) for x in f]
    with torch.no_grad():
        a = h([x[:, :24] for x in f])[1]
        b = h(padded)[1]
    assert not torch.allclose(a, b, atol=1e-4)


def test_runner_valid_length_and_padding_invariance():
    runner = AasistLRunner(adapter.load(adapter.export(tiny_head(0), 42, P), P))
    f = hidden(3, 40, seed=2)
    valid = [40, 24, 13]
    out = runner.logits(f, valid)
    for i, n in enumerate(valid):
        solo = runner.logits([x[i:i + 1, :n] for x in f])  # unpadded, batch of one
        assert torch.allclose(out[i:i + 1], solo, atol=1e-5), f"sample {i} differs from its unpadded run"
    # Changing the padding content (frames beyond valid length) changes nothing.
    g = [x.clone() for x in f]
    for x in g:
        x[1, 24:] = 123.0
        x[2, 13:] = -77.0
    out2 = runner.logits(g, valid)
    assert torch.equal(out, out2)
    # Batch composition does not matter.
    swapped = runner.logits([x[[2, 0, 1]] for x in f], [13, 40, 24])
    assert torch.allclose(swapped, out[[2, 0, 1]], atol=1e-5)


def test_runner_refuses_bad_lengths_and_inputs():
    runner = AasistLRunner(adapter.load(adapter.export(tiny_head(0), 42, P), P))
    f = hidden(1, 30)
    for bad in ([0], [3], [31]):
        with pytest.raises(AasistLAdapterError, match="valid frames"):
            runner.logits(f, bad)
    with pytest.raises(AasistLAdapterError, match="one entry per sample"):
        runner.logits(f, [10, 10])
    with pytest.raises(AasistLAdapterError, match="float32"):
        runner.logits([x.half() for x in f])
    with pytest.raises(AasistLAdapterError, match="width"):
        runner.logits([torch.zeros(1, 30, 1024) for _ in range(12)])
    runner.module.train()
    with pytest.raises(AasistLAdapterError, match="eval"):
        runner.logits(f)
    runner.module.eval()
    nanf = hidden(1, 30)
    nanf[0][0, 0, 0] = float("inf")
    with pytest.raises((R.RegistryError, AasistLAdapterError)):
        runner.logits(nanf)


def test_valid_frames_follow_the_protocol_mask_rule():
    from ml.paired_eval import audio_guard
    assert adapter.valid_frames_from_samples(64000) == 199
    for n in (1360, 2000, 16000, 32000, 63999):
        assert adapter.valid_frames_from_samples(n) == int(audio_guard.frame_mask(n).sum())
    assert adapter.valid_frames_from_samples(1360) == adapter.MIN_VALID_FRAMES
    assert adapter.valid_frames_from_samples(400) == 1  # protocol keeps >= 1 frame; runner then refuses it
    runner = AasistLRunner(adapter.load(adapter.export(tiny_head(0), 42, P), P))
    with pytest.raises(AasistLAdapterError, match="valid frames"):
        runner.logits(hidden(1, 30), [adapter.valid_frames_from_samples(400)])
    with pytest.raises(AasistLAdapterError, match="contiguous"):
        adapter.valid_frames_from_mask([True, False, True])
    with pytest.raises(AasistLAdapterError):
        adapter.valid_frames_from_mask([False, False])
    with pytest.raises(AasistLAdapterError):
        adapter.valid_frames_from_mask([])


def test_full_protocol_window_199_frames_runs():
    runner = AasistLRunner(adapter.load(adapter.export(tiny_head(0), 42, P), P))
    out = runner.logits(hidden(2, 199), [199, 120])
    assert out.shape == (2, 2) and torch.isfinite(out).all()
