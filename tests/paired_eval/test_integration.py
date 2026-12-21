"""Shared-code-path integration: loaders, scorer and legacy cache. Synthetic audio only."""

import types

import numpy as np
import pytest
import soundfile as sf
import torch

from ml.paired_eval.audio_guard import AudioLoadError
from ml.paired_eval.registry import RegistryError

SR = 16000


def write_wav(path, seed, seconds=1.0):
    x = np.random.default_rng(seed).normal(0, 0.1, int(SR * seconds)).astype(np.float32)
    sf.write(str(path), x, SR)
    return str(path)


class DS:
    def __init__(self, samples):
        self.samples = samples


def identity_aug(w, rng=None):
    return w


# ---- train_cm loaders ----------------------------------------------------------------

def _loader(samples, **kw):
    from ml.train_cm import FastAudioAugmentLoader
    return FastAudioAugmentLoader(DS(samples), identity_aug, batch_size=4, shuffle=False, drop_last=False,
                                  n_threads=2, queue_size=2, **kw)


def test_training_loader_fails_closed_on_unreadable_audio(tmp_path):
    good = [(write_wav(tmp_path / f"a{i}.wav", i), 1, "-") for i in range(3)]
    samples = good + [(str(tmp_path / "missing.wav"), 0, "A01")]
    with pytest.raises(AudioLoadError, match="missing.wav"):
        list(_loader(samples))  # must raise, not hang and not yield a zero window


def test_training_loader_budget_drops_the_item_instead_of_zero_labelling_it(tmp_path):
    good = [(write_wav(tmp_path / f"a{i}.wav", i), 1, "-") for i in range(3)]
    samples = good + [(str(tmp_path / "missing.wav"), 0, "A01")]
    ld = _loader(samples, max_load_failures=1)
    batches = list(ld)
    assert sum(len(b[1]) for b in batches) == 3
    assert all(int(l) == 1 for b in batches for l in b[1])  # the spoof-labelled failure is gone
    assert not any(float(b[0][i].abs().max()) == 0.0 for b in batches for i in range(len(b[1])))
    assert len(ld.load_tracker.failures) == 1


def test_training_loader_budget_is_enforced(tmp_path):
    samples = [(str(tmp_path / f"m{i}.wav"), 0, "A01") for i in range(3)]
    with pytest.raises(AudioLoadError):
        list(_loader(samples, max_load_failures=1))


def test_dev_loader_fails_closed(tmp_path):
    from ml.train_cm import FastAudioDevLoader
    samples = [(write_wav(tmp_path / "ok.wav", 1), 1, "-"), (str(tmp_path / "gone.wav"), 0, "A01")]
    ld = FastAudioDevLoader(DS(samples), batch_size=2, n_threads=2, queue_size=2)
    with pytest.raises(AudioLoadError, match="gone.wav"):
        list(ld)
    ok = FastAudioDevLoader(DS(samples[:1]), batch_size=2, n_threads=1, queue_size=2)
    assert len(list(ok)) == 1


# ---- legacy extractor cache -------------------------------------------------------------

class FakeFE:
    def __call__(self, waveforms, sampling_rate, return_tensors, padding):
        return types.SimpleNamespace(input_values=torch.tensor(np.stack(waveforms)))


class FakeWavLM(torch.nn.Module):
    def forward(self, x, output_hidden_states=True):
        b = x.shape[0]
        return types.SimpleNamespace(hidden_states=[torch.full((b, 5, 768), float(i)) for i in range(13)])


def test_legacy_extractor_does_not_reuse_stale_layer_or_other_model(tmp_path, monkeypatch):
    import ml.extract_cm_features as X
    monkeypatch.setattr(X.AutoFeatureExtractor, "from_pretrained", lambda *a, **k: FakeFE())
    monkeypatch.setattr(X.WavLMModel, "from_pretrained", lambda *a, **k: FakeWavLM())
    wav = write_wav(tmp_path / "utt_0001.wav", 1, seconds=5.0)
    manifest = tmp_path / "m.tsv"
    manifest.write_text(f"path\tlabel\tattack\n{wav}\tbonafide\t-\n", "utf-8")
    out = tmp_path / "out"

    def run(layer, model_id="microsoft/wavlm-base-plus"):
        X.extract_manifest_features(manifest, out, model_id=model_id, layer_index=layer, device="cpu",
                                    eval_mode=True)
        return np.load(next((out / "tensors").rglob("utt_0001.npy")))

    assert float(run(5)[0, 0]) == 5.0
    assert float(run(5)[0, 0]) == 5.0  # same contract: reused
    assert float(run(3)[0, 0]) == 3.0  # different layer: regenerated, not reused
    assert float(run(3, model_id="microsoft/wavlm-large")[0, 0]) == 3.0
    sidecar = next((out / "tensors").rglob("utt_0001.npy.meta.json")).read_text()
    assert "wavlm-large" in sidecar


def test_legacy_cache_without_sidecar_is_regenerated(tmp_path, monkeypatch):
    import ml.extract_cm_features as X
    monkeypatch.setattr(X.AutoFeatureExtractor, "from_pretrained", lambda *a, **k: FakeFE())
    monkeypatch.setattr(X.WavLMModel, "from_pretrained", lambda *a, **k: FakeWavLM())
    wav = write_wav(tmp_path / "utt_0002.wav", 2, seconds=5.0)
    manifest = tmp_path / "m.tsv"
    manifest.write_text(f"path\tlabel\tattack\n{wav}\tbonafide\t-\n", "utf-8")
    out = tmp_path / "out"
    stale = out / "tensors" / "utt_" / "utt_0002.npy"
    stale.parent.mkdir(parents=True)
    np.save(stale, np.full((5, 768), 99, np.float16))  # what the old stem-only cache would have trusted
    X.extract_manifest_features(manifest, out, layer_index=5, device="cpu", eval_mode=True)
    assert float(np.load(stale)[0, 0]) == 5.0


# ---- evaluate_cm scorer ---------------------------------------------------------------------

def _ckpt(merge):
    from ml.aasist_model import AASISTLHead
    torch.manual_seed(0)
    h = AASISTLHead(in_dim=768, merge_layers=merge)
    return {"architecture": "aasist-l", "frontend": "microsoft/wavlm-base-plus", "state_dict": h.state_dict(),
            "merge_layers": merge, "layer_index": 5}


def test_scorer_rejects_a_merge_checkpoint_on_single_layer_features(tmp_path, monkeypatch):
    import ml.evaluate_cm as E
    monkeypatch.setattr(E.torch, "load", lambda *a, **k: _ckpt(12))
    with pytest.raises(ValueError, match="merges 12"):
        E.evaluate_checkpoint_on_features(tmp_path / "c.pt", tmp_path / "f.tsv", device="cpu")


def test_scorer_rejects_checkpoint_that_does_not_fit_its_declared_head(tmp_path, monkeypatch):
    import ml.evaluate_cm as E
    bad = _ckpt(12)
    bad["merge_layers"] = None  # the old strict=False path would have dropped merge.weights silently
    monkeypatch.setattr(E.torch, "load", lambda *a, **k: bad)
    with pytest.raises(RegistryError):
        E.evaluate_checkpoint_on_features(tmp_path / "c.pt", tmp_path / "f.tsv", device="cpu")
    with pytest.raises(RegistryError):
        E.evaluate_checkpoint_on_audio(tmp_path / "c.pt", tmp_path / "a.tsv", device="cpu")


def _patch_audio_eval(E, monkeypatch, ckpt, seen):
    import transformers

    class Rec(FakeWavLM):
        def forward(self, x, output_hidden_states=True):
            b = x.shape[0]
            g = torch.Generator().manual_seed(0)
            return types.SimpleNamespace(hidden_states=[torch.randn(b, 30, 768, generator=g) for _ in range(13)])

    monkeypatch.setattr(E.torch, "load", lambda *a, **k: ckpt)
    monkeypatch.setattr(transformers.WavLMModel, "from_pretrained", lambda *a, **k: Rec())

    import ml.train_cm as T
    real = T.select_wavlm_features

    def spy(out, li, merge=None):
        r = real(out, li, merge)
        seen.append(type(r).__name__ + (str(len(r)) if isinstance(r, list) else ""))
        return r

    monkeypatch.setattr(T, "select_wavlm_features", spy)


def test_audio_scorer_uses_the_checkpoints_merge_layers_and_fails_on_bad_audio(tmp_path, monkeypatch):
    import ml.evaluate_cm as E
    seen = []
    _patch_audio_eval(E, monkeypatch, _ckpt(12), seen)
    rows = [(write_wav(tmp_path / f"s{i}.wav", i), "bonafide" if i % 2 else "spoof", "-" if i % 2 else "A01")
            for i in range(6)]
    man = tmp_path / "a.tsv"
    man.write_text("path\tlabel\tattack\n" + "".join(f"{p}\t{l}\t{a}\n" for p, l, a in rows), "utf-8")
    res = E.evaluate_checkpoint_on_audio(tmp_path / "c.pt", man, batch_size=3, device="cpu", workers=2)
    assert "EER" in res and seen and set(seen) == {"list12"}  # twelve hidden states reached the merged head

    man.write_text(man.read_text() + f"{tmp_path / 'nope.wav'}\tspoof\tA01\n", "utf-8")
    with pytest.raises(AudioLoadError, match="nope.wav"):
        E.evaluate_checkpoint_on_audio(tmp_path / "c.pt", man, batch_size=3, device="cpu", workers=2)
