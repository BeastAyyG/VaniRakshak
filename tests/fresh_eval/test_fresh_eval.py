"""Tests for the fresh-eval builder and validator. Synthetic audio only; no network, no model."""

import csv
import hashlib
import io
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ml.fresh_eval import build, codecs, remote_zip, spec, validate


def _flac(seed, n=16000):
    x = (np.random.default_rng(seed).standard_normal(n) * 3000).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), x


def make_set(tmp_path, n_genuine=3, n_spoof=2, mutate=None):
    """Tiny valid set. Floors are lowered by the tests that need them."""
    rows, k = [], 0
    for pool, attacks in (("confirm", ["A07"]), ("calibration", ["A02"])):
        for label, count in (("genuine", n_genuine), ("spoof", n_spoof)):
            for i in range(count):
                k += 1
                data, pcm = _flac(k)
                attack = attacks[0] if label == "spoof" else ""
                rel = f"audio/{pool}/{label}/utt{k}.flac"
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / rel).write_bytes(data)
                rows.append({
                    "path": rel, "sha256": hashlib.sha256(data).hexdigest(),
                    "pcm_sha256": build.pcm_sha256(pcm), "pool": pool, "source": f"asvspoof2019-la-{spec.POOL_SPLITS[pool]}",
                    "corpus": "VCTK", "licence": "ODC-By-1.0", "speaker_id": f"LA_{pool[:3]}{i % 2}",
                    "utterance_id": f"utt{k}", "label": label, "attack_id": attack,
                    "attack_family": spec.ATTACKS[attack][1] if attack else "", "n_samples": len(pcm),
                    "sample_rate": 16000, "duration_s": "1.000",
                })
    if mutate:
        mutate(rows, tmp_path)
    return rows


def good_record(tmp_path):
    p = tmp_path / "codec-provenance.json"
    p.write_text('{"ffmpeg_version_line":"x","ffmpeg_sha256":"y","amr_encoders":["libopencore_amrnb","libvo_amrwbenc"],'
                 '"real_codecs_sha256":"a","pinned_real_codecs_sha256":"a","pinned_build_script_sha256":"b"}')
    return p


def codes(rows, tmp_path, **kw):
    return {c for c, _ in validate.check(rows, tmp_path, ffmpeg_record=good_record(tmp_path), **kw)}


@pytest.fixture(autouse=True)
def small_floors(monkeypatch):
    monkeypatch.setattr(spec, "MIN_CONFIRM_GENUINE", 3)
    monkeypatch.setattr(spec, "MIN_SPOOF_PER_FAMILY", 2)


ASV5_EMPTY = (set(), set(), set())


def test_valid_set_passes(tmp_path):
    assert codes(make_set(tmp_path), tmp_path, asv5=ASV5_EMPTY, full=True) == set()


def test_asv5_exact_audio_copy_is_caught(tmp_path):
    rows = make_set(tmp_path)
    asv5 = ({rows[0]["pcm_sha256"]}, set(), set())
    assert "ASV5_AUDIO_OVERLAP" in codes(rows, tmp_path, asv5=asv5)


def test_missing_asv5_index_is_an_issue_not_a_pass(tmp_path):
    assert "ASV5_INDEX_MISSING" in codes(make_set(tmp_path), tmp_path, asv5=None)


def test_speaker_shared_between_pools(tmp_path):
    def m(rows, _):
        for r in rows:
            r["speaker_id"] = "LA_same"
    assert "POOL_SPEAKER_OVERLAP" in codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)


def test_source_shared_between_pools(tmp_path):
    def m(rows, _):
        for r in rows:
            r["source"] = "one-source"
    assert "POOL_SOURCE_OVERLAP" in codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)


def test_banned_corpus_and_licence(tmp_path):
    def m(rows, _):
        rows[0]["corpus"] = "LibriSpeech"
        rows[1]["licence"] = "CC-BY-NC-4.0"
    found = codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)
    assert {"BANNED_OR_MISSING_CORPUS", "LICENCE_NOT_ALLOWED"} <= found


def test_excluded_attack_is_rejected(tmp_path):
    def m(rows, _):
        for r in rows:
            if r["label"] == "spoof" and r["pool"] == "confirm":
                r["attack_id"], r["attack_family"] = "A12", "wavenet"
    assert "ATTACK_NOT_ALLOWED" in codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)


def test_attack_in_wrong_pool(tmp_path):
    def m(rows, _):
        for r in rows:
            if r["label"] == "spoof" and r["pool"] == "confirm":
                r["attack_id"], r["attack_family"] = "A02", spec.ATTACKS["A02"][1]
    assert "ATTACK_IN_WRONG_POOL" in codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)


def test_tampered_file_and_missing_file(tmp_path):
    rows = make_set(tmp_path)
    (tmp_path / rows[0]["path"]).write_bytes(b"x" + (tmp_path / rows[0]["path"]).read_bytes())
    (tmp_path / rows[1]["path"]).unlink()
    found = codes(rows, tmp_path, asv5=ASV5_EMPTY, full=True)
    assert {"SHA_MISMATCH", "FILE_MISSING"} <= found


def test_broken_audio_is_caught(tmp_path):
    rows = make_set(tmp_path)
    junk = b"not audio at all"
    (tmp_path / rows[0]["path"]).write_bytes(junk)
    rows[0]["sha256"] = hashlib.sha256(junk).hexdigest()
    assert "DECODE_FAIL" in codes(rows, tmp_path, asv5=ASV5_EMPTY, full=True)


def test_too_short_and_duplicates(tmp_path):
    def m(rows, _):
        rows[0]["n_samples"] = 100
        rows[2]["pcm_sha256"] = rows[3]["pcm_sha256"]
    found = codes(make_set(tmp_path, mutate=m), tmp_path, asv5=ASV5_EMPTY)
    assert {"TOO_SHORT", "DUP_PCM_SHA"} <= found


def test_confirm_floors(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "MIN_CONFIRM_GENUINE", 10)
    monkeypatch.setattr(spec, "MIN_SPOOF_PER_FAMILY", 10)
    found = codes(make_set(tmp_path), tmp_path, asv5=ASV5_EMPTY)
    assert {"CONFIRM_TOO_FEW_GENUINE", "CONFIRM_TOO_FEW_SPOOF"} <= found


def test_codec_provenance_required(tmp_path):
    issues = validate.check(make_set(tmp_path), tmp_path, ASV5_EMPTY, ffmpeg_record=None)
    assert "CODEC_PROVENANCE_MISSING" in {c for c, _ in issues}


def test_spec_is_self_consistent():
    for attack, (pool, family, parts) in spec.ATTACKS.items():
        assert not spec.ASV5_FAMILIES & ({family} | set(parts)), attack
        assert attack not in spec.EXCLUDED_ATTACKS
    pools = {v[0] for v in spec.ATTACKS.values()}
    assert pools == {"confirm", "calibration"}
    assert spec.BANNED_CORPORA.isdisjoint({spec.SOURCE["corpus_of_origin"].lower()})


def test_parse_protocol_rejects_bad_lines():
    ok = "LA_0001 LA_E_1 - - bonafide\nLA_0002 LA_E_2 - A07 spoof\n"
    assert len(build.parse_protocol(ok)) == 2
    for bad in ("LA_0001 LA_E_1 - A07 bonafide", "LA_0001 LA_E_1 - - spoof", "too few"):
        with pytest.raises(ValueError):
            build.parse_protocol(bad)


def test_selection_is_deterministic_and_stratified():
    rows = [(f"LA_{i % 7:04d}", f"LA_E_{i}", "-", "bonafide") for i in range(50)]
    rows += [("LA_0001", f"LA_E_s{a}{i}", a, "spoof") for a in ("A07", "A12") for i in range(40)]
    first = build.select(rows, "confirm")
    assert first == build.select(list(reversed(rows)), "confirm")
    spoof = [r for r in first if r[3] == "spoof"]
    assert {r[2] for r in spoof} <= {a for a, v in spec.ATTACKS.items() if v[0] == "confirm"}
    assert "A12" not in {r[2] for r in spoof}


def test_tree_hash_changes_with_content_and_name(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.flac").write_bytes(b"1")
    h1 = build.tree_sha256(tmp_path)
    (tmp_path / "a" / "x.flac").write_bytes(b"2")
    h2 = build.tree_sha256(tmp_path)
    (tmp_path / "a" / "x.flac").rename(tmp_path / "a" / "y.flac")
    assert len({h1, h2, build.tree_sha256(tmp_path)}) == 3


def test_g711_condition_keeps_length_and_is_finite():
    pcm = (np.random.default_rng(0).standard_normal(8001) * 2000).astype(np.int16)
    out = dict(codecs.conditions(pcm, None, names=("clean", "g711u", "g711a")))
    assert set(out) == {"clean", "g711u", "g711a"}
    assert all(len(v) == len(pcm) and np.isfinite(v).all() for v in out.values())
    assert not np.array_equal(out["clean"], out["g711u"])


def test_amr_conditions_when_ffmpeg_has_encoders():
    exe = codecs.find_ffmpeg()
    if not exe:
        pytest.skip("no ffmpeg with AMR encoders")
    pcm = (np.random.default_rng(1).standard_normal(16001) * 2000).astype(np.int16)
    out = dict(codecs.conditions(pcm, exe))
    assert set(out) == set(spec.CONDITIONS)
    assert all(len(v) == len(pcm) and np.isfinite(v).all() for v in out.values())


def _zip_bytes(stored):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/one.bin", b"hello world" * 50)
    return buf.getvalue()


@pytest.mark.parametrize("stored", [True, False])
def test_read_member_via_ranges(monkeypatch, stored):
    blob = _zip_bytes(stored)

    def fake(url, first, last, tries=6):
        return blob[first:last + 1] if last < len(blob) else blob[first:]

    monkeypatch.setattr(remote_zip, "fetch_range", fake)
    info = zipfile.ZipFile(io.BytesIO(blob)).getinfo("a/one.bin")
    assert remote_zip.read_member("u", info) == b"hello world" * 50
    info.CRC ^= 1
    with pytest.raises(ValueError):
        remote_zip.read_member("u", info)
