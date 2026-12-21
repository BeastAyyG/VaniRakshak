import copy

import pytest
import torch
import torch.nn as nn

from ml.paired_eval import registry as R
from ml.paired_eval.scoring import calibrate_threshold, decide, score_from_logits
from tests.paired_eval.synth import small_protocol

P = small_protocol()


class StubMamba2(nn.Module):
    """Stand-in for G's module: same interface, tiny, two logits."""
    accepts_frame_mask = True

    def __init__(self, n_out=2):
        super().__init__()
        self.proj = nn.Linear(768, 8)
        self.out = nn.Linear(8, n_out)

    def forward(self, feats, frame_mask=None):
        x = torch.stack(feats).mean(0)
        h = self.proj(x)
        if frame_mask is not None:
            m = frame_mask.unsqueeze(-1).float()
            h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            h = h.mean(1)
        return h, self.out(h)


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    R.unregister_head_factory("mamba2_bidir")


@pytest.fixture(scope="module")
def aasist_payload():
    torch.manual_seed(0)
    m = R.build_head("aasist_l")
    return R.export_head(m, "aasist_l", 42, P, {"threshold": 0.123456789012345, "calibration_id": "cal-1"})


def test_aasist_export_load_roundtrip_is_exact(aasist_payload):
    loaded = R.load_head(aasist_payload, P, expected_head_id="aasist_l")
    assert loaded.threshold == 0.123456789012345 and loaded.calibration_id == "cal-1"
    assert loaded.module.in_dim == 768 and loaded.module.merge_layers == 12
    feats = [torch.randn(2, 30, 768) for _ in range(12)]
    ref = R.build_head("aasist_l")
    ref.load_state_dict(aasist_payload["state_dict"])
    ref.eval()
    with torch.no_grad():
        a = R.forward_logits(loaded.module, feats)
        b = R.forward_logits(ref, feats)
    assert a.shape == (2, 2) and torch.equal(a, b)


def test_unknown_head_rejected():
    with pytest.raises(R.UnknownHeadError):
        R.get_spec("gru")
    with pytest.raises(R.UnknownHeadError):
        R.build_head("aasist")


def test_no_silent_fallback_when_mamba_not_registered():
    with pytest.raises(R.HeadNotRegisteredError, match="No other head is substituted"):
        R.build_head("mamba2_bidir")


def test_mamba_seam_registration_and_roundtrip():
    R.register_head_factory("mamba2_bidir", StubMamba2, module_class="StubMamba2")
    m = R.build_head("mamba2_bidir")
    payload = R.export_head(m, "mamba2_bidir", 43, P, {"threshold": -1.5, "calibration_id": "c"})
    loaded = R.load_head(payload, P, "mamba2_bidir")
    assert type(loaded.module).__name__ == "StubMamba2" and loaded.seed == 43
    feats = [torch.randn(2, 20, 768) for _ in range(12)]
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1, 10:] = False
    assert R.forward_logits(loaded.module, feats, frame_mask=mask).shape == (2, 2)


def test_register_requires_class_name_and_known_id_and_no_double_registration():
    with pytest.raises(R.RegistryError):
        R.register_head_factory("mamba2_bidir", StubMamba2)
    with pytest.raises(R.UnknownHeadError):
        R.register_head_factory("other", StubMamba2, module_class="X")
    R.register_head_factory("mamba2_bidir", StubMamba2, module_class="StubMamba2")
    with pytest.raises(R.RegistryError, match="already"):
        R.register_head_factory("mamba2_bidir", StubMamba2, module_class="StubMamba2")


def test_mislabeled_head_rejected(aasist_payload):
    # an AASIST module registered as mamba is refused by class name
    R.register_head_factory("mamba2_bidir", lambda: R.build_head("aasist_l"), module_class="StubMamba2")
    with pytest.raises(R.RegistryError, match="expected StubMamba2"):
        R.build_head("mamba2_bidir")
    R.unregister_head_factory("mamba2_bidir")
    # exporting an AASIST module as mamba
    R.register_head_factory("mamba2_bidir", StubMamba2, module_class="StubMamba2")
    with pytest.raises(R.RegistryError, match="exported as"):
        R.export_head(R.build_head("aasist_l"), "mamba2_bidir", 42, P)
    # payload relabelled: the architecture field no longer matches
    bad = dict(aasist_payload, head_id="mamba2_bidir")
    with pytest.raises(R.RegistryError, match="architecture"):
        R.load_head(bad, P)
    # relabelled consistently: the state dict cannot load into the Mamba module
    bad = dict(aasist_payload, head_id="mamba2_bidir", architecture="mamba2-bidir")
    with pytest.raises(R.RegistryError):
        R.load_head(bad, P)
    # wrong expected head
    with pytest.raises(R.RegistryError, match="requested"):
        R.load_head(aasist_payload, P, expected_head_id="mamba2_bidir")


@pytest.mark.parametrize("edit,msg", [
    (lambda p: p.__setitem__("embedding_dim", 1024), "embedding_dim"),
    (lambda p: p.__setitem__("frontend", "microsoft/wavlm-large"), "frontend"),
    (lambda p: p.__setitem__("hidden_state_indices", [5]), "hidden_state_indices"),
    (lambda p: p.__setitem__("hidden_state_indices", list(range(1, 13))), "hidden_state_indices"),
    (lambda p: p.__setitem__("num_logits", 3), "two logits"),
    (lambda p: p.__setitem__("logit_order", ["genuine", "spoof"]), "two logits"),
    (lambda p: p.__setitem__("seed", 7), "seed"),
    (lambda p: p.__setitem__("protocol_digest", "0" * 64), "protocol digest"),
    (lambda p: p.__setitem__("calibration", None), "no calibration"),
    (lambda p: p.__setitem__("calibration", {"threshold": float("nan"), "calibration_id": "x"}), "calibration"),
    (lambda p: p.__setitem__("extra", 1), "unknown"),
    (lambda p: p.pop("state_dict"), "missing"),
    (lambda p: p.__setitem__("model_digest", "1" * 64), "model_digest"),
])
def test_payload_rejections(aasist_payload, edit, msg):
    p = dict(aasist_payload)
    edit(p)
    with pytest.raises(R.RegistryError, match=msg):
        R.load_head(p, P)


def test_state_dict_missing_or_extra_keys_rejected(aasist_payload):
    sd = dict(aasist_payload["state_dict"])
    dropped = dict(sd)
    dropped.pop("merge.weights")
    p = dict(aasist_payload, state_dict=dropped, model_digest=R.state_dict_digest(dropped))
    with pytest.raises(R.RegistryError, match="does not fit"):
        R.load_head(p, P)
    extra = dict(sd, bogus=torch.zeros(1))
    p = dict(aasist_payload, state_dict=extra, model_digest=R.state_dict_digest(extra))
    with pytest.raises(R.RegistryError, match="does not fit"):
        R.load_head(p, P)
    wrong_shape = dict(sd)
    wrong_shape["proj.weight"] = torch.zeros(64, 1024)
    p = dict(aasist_payload, state_dict=wrong_shape, model_digest=R.state_dict_digest(wrong_shape))
    with pytest.raises(R.RegistryError, match="does not fit"):
        R.load_head(p, P)


def test_wrong_logit_count_and_nonfinite_rejected():
    R.register_head_factory("mamba2_bidir", lambda: StubMamba2(n_out=3), module_class="StubMamba2")
    with pytest.raises(R.RegistryError, match="shape"):
        R.export_head(R.build_head("mamba2_bidir"), "mamba2_bidir", 42, P)

    class Nan(StubMamba2):
        def forward(self, feats, frame_mask=None):
            h, o = super().forward(feats, frame_mask)
            return h, o * float("nan")

    R.register_head_factory("mamba2_bidir", Nan, module_class="Nan", replace=True)
    with pytest.raises(R.RegistryError, match="non-finite"):
        R.export_head(Nan(), "mamba2_bidir", 42, P)


def test_forward_logits_interface_guards():
    m = R.build_head("aasist_l").eval()
    feats = [torch.randn(2, 30, 768) for _ in range(12)]
    with pytest.raises(R.RegistryError, match="12"):
        R.forward_logits(m, feats[:5])
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[0, 20:] = False
    with pytest.raises(R.RegistryError, match="cannot mask"):
        R.forward_logits(m, feats, frame_mask=mask)
    assert R.forward_logits(m, feats, frame_mask=mask, allow_unmasked_padding=True).shape == (2, 2)


def test_digest_is_deterministic_and_sensitive():
    a = {"w": torch.arange(4.0)}
    assert R.state_dict_digest(a) == R.state_dict_digest({"w": torch.arange(4.0)})
    assert R.state_dict_digest(a) != R.state_dict_digest({"w": torch.arange(4.0) + 1e-6})


# ---- legacy train_cm checkpoints --------------------------------------------------------

def _legacy(merge, **extra):
    from ml.aasist_model import AASISTLHead
    torch.manual_seed(1)
    h = AASISTLHead(in_dim=768, merge_layers=merge)
    ck = {"architecture": "aasist-l", "frontend": "microsoft/wavlm-base-plus", "state_dict": h.state_dict(),
          "merge_layers": merge}
    ck.update(extra)
    return ck


def test_legacy_loader_builds_the_declared_head_strictly():
    assert R.build_aasist_from_legacy(_legacy(12)).merge is not None
    assert R.build_aasist_from_legacy(_legacy(None)).merge is None


def test_legacy_loader_rejects_what_strict_false_used_to_accept():
    merged = _legacy(12)
    # loading a merged checkpoint into a plain head used to drop merge.weights silently
    mismatch = dict(merged, merge_layers=None)
    with pytest.raises(R.RegistryError, match="does not fit"):
        R.build_aasist_from_legacy(mismatch)
    with pytest.raises(R.RegistryError, match="frontend"):
        R.build_aasist_from_legacy(dict(merged, frontend=None))
    with pytest.raises(R.RegistryError, match="not aasist-l"):
        R.build_aasist_from_legacy(dict(merged, architecture="mamba2-bidir"))
    with pytest.raises(R.RegistryError, match="state_dict"):
        R.build_aasist_from_legacy({k: v for k, v in merged.items() if k != "state_dict"})


def test_score_decision_polarity_and_ties():
    assert score_from_logits(1.0, 3.5) == 2.5  # genuine minus spoof
    assert decide(2.5, 2.5) == "genuine"  # tie is genuine
    assert decide(2.4999999999999996, 2.5) == "spoof"  # full precision, no rounding
    assert calibrate_threshold(range(101)) == 5.0
    with pytest.raises(ValueError):
        score_from_logits(float("nan"), 1.0)
    with pytest.raises(ValueError):
        calibrate_threshold([1.0, float("inf")])


# ---- layer merge serialisation ---------------------------------------------------------------

def test_payload_carries_the_protocol_layer_merge_and_zero_init_head_is_uniform(aasist_payload):
    assert aasist_payload["layer_merge"] == P.layer_merge
    w = aasist_payload["state_dict"]["merge.weights"]
    assert tuple(w.shape) == (12,) and torch.count_nonzero(w) == 0  # fresh head: exact uniform mean
    assert torch.allclose(torch.softmax(w, 0), torch.full((12,), 1 / 12))
    assert R.load_head(aasist_payload, P).module.merge.weights.shape == (12,)


def test_payload_with_a_different_merge_is_rejected(aasist_payload):
    for edit in (lambda m: m.__setitem__("init", "random"), lambda m: m.__setitem__("kind", "last_layer"),
                 lambda m: m.__setitem__("hidden_state_indices", [5])):
        lm = copy.deepcopy(aasist_payload["layer_merge"])
        edit(lm)
        with pytest.raises(R.RegistryError, match="layer_merge"):
            R.load_head(dict(aasist_payload, layer_merge=lm), P)
    p = dict(aasist_payload)
    p.pop("layer_merge")
    with pytest.raises(R.RegistryError, match="missing"):
        R.load_head(p, P)


def test_mamba_head_must_carry_the_same_merge_and_a_12_weight_vector():
    class WithMerge(StubMamba2):
        def __init__(self, n=12):
            super().__init__()
            self.merge = nn.Module()
            self.merge.weights = nn.Parameter(torch.zeros(n))

        def forward(self, feats, frame_mask=None):
            w = torch.softmax(self.merge.weights, 0).view(-1, 1, 1, 1)
            return super().forward([sum(w[i % len(w)] * f for i, f in enumerate(feats))] * 12, frame_mask)

    R.register_head_factory("mamba2_bidir", WithMerge, module_class="WithMerge")
    payload = R.export_head(R.build_head("mamba2_bidir"), "mamba2_bidir", 42, P, {"threshold": 0.0, "calibration_id": "c"})
    assert payload["layer_merge"] == P.layer_merge
    assert R.load_head(payload, P).module.merge.weights.shape == (12,)
    R.register_head_factory("mamba2_bidir", lambda: WithMerge(5), module_class="WithMerge", replace=True)
    bad = R.export_head(R.build_head("mamba2_bidir"), "mamba2_bidir", 42, P)
    with pytest.raises(R.RegistryError, match=r"merge.weights has shape"):
        R.load_head(bad, P, require_calibration=False)
