import json

import numpy as np
import pytest

from ml.paired_eval import audio_guard as A
from ml.paired_eval import features as F
from tests.paired_eval.synth import small_protocol

PIN_REV = "4c66d4806a428f2e922ccfa1a962776e232d487b"
P = small_protocol()
T = P.raw["frontend"]["frames_per_window"]


def fake_extractor(calls):
    def ex(x):
        calls.append(np.array(x, copy=True))
        rng = np.random.default_rng(int(abs(float(x[:100].sum())) * 1000) % (2**32))
        return rng.normal(0, 1, (12, T, 768)).astype(np.float32)
    return ex


def fake_codec(x, condition):
    return x if condition == "clean" else np.round(x * 8) / 8  # lossy stand-in


def win(seed=0):
    return np.random.default_rng(seed).normal(0, 1, 64000).astype(np.float32)


# ---- audio guard ------------------------------------------------------------

def test_failed_load_is_an_error_never_a_zero_window():
    def boom(_):
        raise OSError("corrupt flac")
    with pytest.raises(A.AudioLoadError, match="corrupt flac"):
        A.load_audio_strict("x.flac", reader=boom)
    empty, sr = A.load_audio_strict("x.flac", reader=lambda p: (np.array([]), 16000))
    with pytest.raises(A.AudioLoadError, match="empty"):
        A.prepare_window(empty, sr)


def test_prepare_window_rules():
    x = np.arange(100000, dtype=np.float32)
    w = A.prepare_window(x, mode="eval")
    assert (w.start, w.end, w.valid_samples) == (18000, 82000, 64000)  # centre crop
    assert abs(float(w.samples.mean())) < 1e-4 and abs(float(w.samples.std()) - 1) < 1e-3
    short = A.prepare_window(np.random.default_rng(0).normal(size=16000).astype(np.float32))
    assert short.valid_samples == 16000 and not short.samples[16000:].any()  # right pad with zeros
    assert abs(float(short.samples[:16000].std()) - 1) < 1e-3  # normalised over valid samples only
    fm = short.frame_mask
    assert fm.shape == (199,) and fm[0] and not fm[-1] and fm.sum() == (16000 - 400) // 320 + 1
    assert A.frame_mask(64000).all()
    r1 = A.prepare_window(x, mode="train", rng=np.random.default_rng(3))
    r2 = A.prepare_window(x, mode="train", rng=np.random.default_rng(3))
    assert r1.start == r2.start
    with pytest.raises(A.AudioLoadError):
        A.prepare_window(x, mode="train")


@pytest.mark.parametrize("bad,kw", [
    (np.array([]), {}), (np.array([1.0, np.nan]), {}), (np.zeros((2, 10)), {}),
    (np.ones(10), {"sample_rate": 8000}), (np.ones(10), {"mode": "random"})])
def test_prepare_window_rejects_bad_input(bad, kw):
    big = np.ones(70000) if kw.get("mode") == "random" else bad
    with pytest.raises(A.AudioLoadError):
        A.prepare_window(big, **kw)


def test_silence_stays_silence_only_when_the_source_is_silent():
    w = A.prepare_window(np.zeros(5000, dtype=np.float32))
    assert w.valid_samples == 5000 and not w.samples.any()  # genuine silence is recorded as such


def test_failure_tracker_budget():
    t = A.LoadFailureTracker(max_failures=0)
    t.ok()
    with pytest.raises(A.AudioLoadError, match="1 of 2"):
        t.failed("a", OSError("x"))
    t = A.LoadFailureTracker(max_failures=0, max_fraction=0.01)
    for _ in range(199):
        t.ok()
    t.failed("a", OSError("x"))  # 0.5% <= 1%
    assert len(t.failures) == 1
    with pytest.raises(A.AudioLoadError):
        for _ in range(5):
            t.failed("c", OSError("z"))


# ---- cache ------------------------------------------------------------------

def test_cache_equals_fresh_extraction_within_declared_tolerance(tmp_path):
    cache = F.FeatureCache(tmp_path, P)
    calls = []
    w = win(1)
    fresh = fake_extractor(calls)(fake_codec(w, "g711u"))
    first = F.extract_condition(w, "g711u", P, fake_extractor(calls), fake_codec, cache)
    n_calls = len(calls)
    again = F.extract_condition(w, "g711u", P, fake_extractor(calls), fake_codec, cache)
    assert len(calls) == n_calls  # second call is served from the cache
    assert np.array_equal(first, again) and again.dtype == np.float16
    err = F.assert_cache_matches_fresh(again, fresh, P)
    assert err <= P.raw["audio"]["cache_tolerance"]["atol"] + 0.01
    with pytest.raises(F.CacheError):
        F.assert_cache_matches_fresh(again, fresh + 0.5, P)


def test_codec_is_applied_before_extraction_and_digest_is_pre_codec(tmp_path):
    calls = []
    w = win(2)
    F.extract_condition(w, "clean", P, fake_extractor(calls), fake_codec)
    F.extract_condition(w, "amrnb_12k2", P, fake_extractor(calls), fake_codec)
    assert np.array_equal(calls[0], w) and not np.array_equal(calls[1], w)
    assert np.array_equal(calls[1], fake_codec(w, "amrnb_12k2"))
    c1, c2 = (F.contract(P, c, A.input_digest(w)) for c in ("clean", "amrnb_12k2"))
    assert c1["input_digest"] == c2["input_digest"] and F.cache_key(c1) != F.cache_key(c2)


def _entry(tmp_path, cond="clean"):
    cache = F.FeatureCache(tmp_path, P)
    c = F.contract(P, cond, A.input_digest(win(3)))
    t = np.random.default_rng(0).normal(0, 1, (12, T, 768)).astype(np.float16)
    key = cache.put(c, t)
    return cache, c, t, key


def test_stale_wrong_layer_wrong_digest_wrong_frontend_entries_rejected(tmp_path):
    cache, c, t, key = _entry(tmp_path)
    assert np.array_equal(cache.get(c), t)

    # tensor bytes changed after writing
    bad = t.copy()
    bad[0, 0, 0] += 1
    np.save(tmp_path / f"{key}.npy", bad, allow_pickle=False)
    with pytest.raises(F.StaleCacheError, match="digest"):
        cache.get(c)

    # single-layer tensor on disk where 12 are required
    np.save(tmp_path / f"{key}.npy", t[5], allow_pickle=False)
    with pytest.raises(F.StaleCacheError, match="single-layer"):
        cache.get(c)

    # wrong dtype and wrong width on disk
    np.save(tmp_path / f"{key}.npy", t.astype(np.float32), allow_pickle=False)
    with pytest.raises(F.StaleCacheError, match="dtype"):
        cache.get(c)
    np.save(tmp_path / f"{key}.npy", np.zeros((12, T, 1024), np.float16), allow_pickle=False)
    with pytest.raises(F.StaleCacheError, match="shape"):
        cache.get(c)


def test_entry_recorded_under_other_contract_is_rejected(tmp_path):
    cache, c, t, key = _entry(tmp_path)
    meta = json.loads((tmp_path / f"{key}.json").read_text())
    for field, value in [("hidden_state_indices", [5]), ("frontend_repo", "microsoft/wavlm-large"),
                         ("frontend_revision", "deadbeef"), ("cache_dtype", "float32"),
                         ("input_digest", "0" * 64), ("normalization", "other")]:
        m = json.loads(json.dumps(meta))
        m["contract"][field] = value
        (tmp_path / f"{key}.json").write_text(json.dumps(m))
        with pytest.raises(F.StaleCacheError, match=field):
            cache.get(c)
    (tmp_path / f"{key}.json").write_text("{not json")
    with pytest.raises(F.StaleCacheError):
        cache.get(c)


def test_stale_entry_is_not_silently_regenerated(tmp_path):
    cache = F.FeatureCache(tmp_path, P)
    calls = []
    w = win(4)
    F.extract_condition(w, "clean", P, fake_extractor(calls), fake_codec, cache)
    key = F.cache_key(F.contract(P, "clean", A.input_digest(w)))
    np.save(tmp_path / f"{key}.npy", np.zeros((12, T, 768), np.float16), allow_pickle=False)
    with pytest.raises(F.StaleCacheError):
        F.extract_condition(w, "clean", P, fake_extractor(calls), fake_codec, cache)


def test_cache_rejects_bad_tensors_and_unpinned_frontend_when_required(tmp_path):
    cache = F.FeatureCache(tmp_path, P)
    c = F.contract(P, "clean", "a" * 64)
    with pytest.raises(F.StaleCacheError):
        cache.put(c, np.zeros((1, T, 768), np.float16))
    with pytest.raises(F.CacheError, match="non-finite"):
        cache.put(c, np.full((12, T, 768), np.nan, np.float32))
    assert F.contract(P, "clean", "a" * 64, require_pinned=True)["frontend_revision"] == PIN_REV
    import copy
    from ml.paired_eval.protocol import Protocol, load_protocol
    raw = copy.deepcopy(load_protocol())
    raw["frontend"]["revision"]["value"] = None
    with pytest.raises(F.CacheError, match="not pinned"):
        F.contract(Protocol.from_dict(raw), "clean", "a" * 64, require_pinned=True)
    with pytest.raises(F.CacheError, match="shape"):
        F.extract_condition(win(), "clean", P, lambda x: np.zeros((1, T, 768)), fake_codec)
    with pytest.raises(F.CacheError, match="non-finite"):
        F.extract_condition(win(), "clean", P, lambda x: np.full((12, T, 768), np.inf), fake_codec)
    with pytest.raises(F.CacheMiss):
        cache.get(F.contract(P, "g711a", "b" * 64))


def test_cache_is_bounded_with_oldest_first_eviction(tmp_path):
    cache = F.FeatureCache(tmp_path, P, max_entries=3)
    t = np.zeros((12, T, 768), np.float16)
    cs = [F.contract(P, "clean", f"{i:064x}") for i in range(5)]
    for c in cs:
        cache.put(c, t)
    assert len(list(tmp_path.glob("*.npy"))) == 3 and len(list(tmp_path.glob("*.json"))) == 3
    with pytest.raises(F.CacheMiss):
        cache.get(cs[0])
    assert cache.get(cs[4]).shape == (12, T, 768)
    with pytest.raises(ValueError):
        F.FeatureCache(tmp_path, P, max_entries=0)


def test_legacy_single_layer_cache_needs_a_matching_sidecar(tmp_path):
    npy = tmp_path / "utt1.npy"
    np.save(npy, np.zeros((T, 768), np.float16))
    exp = F.legacy_cache_expected("microsoft/wavlm-base-plus", 5, True, "/data/a/utt1.flac")
    assert not F.legacy_cache_reusable(npy, exp)  # old stem-only cache: no sidecar, not reusable
    F.legacy_cache_write_sidecar(npy, exp)
    assert F.legacy_cache_reusable(npy, exp)
    for other in (F.legacy_cache_expected("microsoft/wavlm-base-plus", 12, True, "/data/a/utt1.flac"),
                  F.legacy_cache_expected("microsoft/wavlm-large", 5, True, "/data/a/utt1.flac"),
                  F.legacy_cache_expected("microsoft/wavlm-base-plus", 5, False, "/data/a/utt1.flac"),
                  F.legacy_cache_expected("microsoft/wavlm-base-plus", 5, True, "/data/b/utt1.flac")):
        assert not F.legacy_cache_reusable(npy, other)
    npy.write_bytes(b"")
    assert not F.legacy_cache_reusable(npy, exp)
