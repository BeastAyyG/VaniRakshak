"""Each validator rule is shown failing on a bad fixture; the good fixture passes."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from ml.dataset_rebuild import schema
from ml.dataset_rebuild.build_manifest import build, lock_speakers, sha256_file
from ml.dataset_rebuild.validate import check_files, check_rows, validate

N = 16000


def row(i, split, label, attack=None, speaker=None, n=N, sha=None, **kw):
    sp = speaker or f"{split}_spk{i % 40}"
    r = {
        "path": f"{split}/{i}.flac", "sha256": sha or hashlib.sha256(str(i).encode()).hexdigest(),
        "source": "x", "licence": "ODC-By-1.0", "speaker_id": sp, "speaker_group_id": sp,
        "target_group_id": "" if label == "bonafide" else sp,
        "group_id": f"g{i}", "trial_id": f"t{i}", "label": label,
        "attack_type": "bonafide" if label == "bonafide" else (attack or f"A{i % 3:02d}"),
        "duration_s": n / 16000, "n_samples": n, "sample_rate": 16000, "split": split,
        "eligible": "1", "exclusion_reason": "",
    }
    r.update({k: str(v) for k, v in kw.items()})
    for k in ("n_samples", "sample_rate"):
        r[k] = str(r[k])
    return r


@pytest.fixture
def good():
    rows, i = [], 0
    for split, nb, ns in (("train", 100, 400), ("dev", 100, 400), ("lock", 600, 600)):
        for _ in range(nb):
            rows.append(row(i, split, "bonafide")); i += 1
        for _ in range(ns):
            rows.append(row(i, split, "spoof")); i += 1
    return rows


def codes(issues):
    return {x.code for x in issues}


def test_good_manifest_passes(good):
    assert check_rows(good) == []


def mutate(good, fn):
    rows = copy.deepcopy(good)
    fn(rows)
    return check_rows(rows)


def test_speaker_overlap(good):
    assert "SPEAKER_OVERLAP" in codes(mutate(good, lambda r: r[0].update(speaker_id="x", speaker_group_id=r[-1]["speaker_group_id"])))


def test_speaker_id_only_overlap(good):
    # speaker_group_id stays distinct; only speaker_id crosses splits
    other = next(r for r in good if r["split"] == "lock")["speaker_id"]
    assert "SPEAKER_OVERLAP" in codes(mutate(good, lambda r: r[0].update(speaker_id=other)))


def test_speaker_group_id_only_overlap(good):
    other = next(r for r in good if r["split"] == "lock")["speaker_group_id"]
    assert "SPEAKER_OVERLAP" in codes(mutate(good, lambda r: r[0].update(speaker_group_id=other)))


def test_target_overlap(good):
    spoof_lock = next(r for r in good if r["split"] == "lock" and r["label"] == "spoof")
    def f(rows):
        next(r for r in rows if r["split"] == "train" and r["label"] == "spoof").update(target_group_id=spoof_lock["target_group_id"])
    assert "TARGET_OVERLAP" in codes(mutate(good, f))


def test_group_overlap(good):
    assert "GROUP_OVERLAP" in codes(mutate(good, lambda r: r[0].update(group_id=r[-1]["group_id"])))


def test_duplicate_audio_across_splits(good):
    assert "DUPLICATE_AUDIO_ACROSS_SPLITS" in codes(mutate(good, lambda r: r[0].update(sha256=r[-1]["sha256"])))


def test_label_conflict(good):
    def f(r):
        a = next(x for x in r if x["label"] == "bonafide"); b = next(x for x in r if x["label"] == "spoof" and x["split"] == a["split"])
        b["sha256"] = a["sha256"]
    assert "LABEL_CONFLICT" in codes(mutate(good, f))


def test_too_short_but_eligible(good):
    assert "TOO_SHORT_ELIGIBLE" in codes(mutate(good, lambda r: r[0].update(n_samples="1359")))


def test_too_short_boundary_is_ok(good):
    assert _with(good, 0, n_samples="1360") == []


def test_wrong_too_short_exclusion(good):
    assert "WRONG_TOO_SHORT_EXCLUSION" in codes(mutate(good, lambda r: r[0].update(eligible="0", exclusion_reason="too_short_for_head")))


def test_correct_too_short_exclusion_passes(good):
    assert _with(good, 0, n_samples="100", eligible="0", exclusion_reason="too_short_for_head") == []


def test_wrong_sample_rate(good):
    assert "WRONG_SAMPLE_RATE" in codes(mutate(good, lambda r: r[0].update(sample_rate="8000")))


def test_label_imbalance(good):
    def f(rows):
        for r in rows:
            if r["split"] == "train":
                r["label"], r["attack_type"], r["target_group_id"] = "spoof", "A01", r["speaker_id"]
    assert "LABEL_IMBALANCE" in codes(mutate(good, f))


def test_lock_floor(good):
    rows = [r for r in good if not (r["split"] == "lock" and r["label"] == "bonafide")][:]
    assert "LOCK_FLOOR" in codes(check_rows(rows + [row(9000 + k, "lock", "bonafide") for k in range(10)]))


def test_exclusion_inconsistent(good):
    assert "EXCLUSION_INCONSISTENT" in codes(mutate(good, lambda r: r[0].update(exclusion_reason="silent")))


def test_duplicate_trial_and_path(good):
    c = codes(mutate(good, lambda r: r[1].update(trial_id=r[0]["trial_id"], path=r[0]["path"])))
    assert {"DUPLICATE_TRIAL_ID", "DUPLICATE_PATH"} <= c


def test_absolute_path_rejected(good):
    assert "PATH_NOT_RELATIVE" in codes(mutate(good, lambda r: r[0].update(path="C:/private/x.flac")))


def test_bad_value(good):
    assert "BAD_VALUE" in codes(mutate(good, lambda r: r[0].update(split="test")))


def _with(rows, i, **kw):
    rows = copy.deepcopy(rows)
    rows[i].update(kw)
    return check_rows(rows)


# ---- file-level rules ----

def make_clip(root: Path, name: str, n=N, sr=16000, noise=True):
    p = root / name
    rng = np.random.default_rng(abs(hash(name)) % 1000)
    x = (rng.standard_normal(n) * 0.1 if noise else np.zeros(n)).astype("float32")
    sf.write(str(p), x, sr, format="FLAC")
    return p


def frow(root, name, **kw):
    p = root / name
    info = sf.info(str(p))
    r = row(1, "train", "bonafide", n=info.frames, sha=sha256_file(p), path=name)
    r["sample_rate"] = str(info.samplerate)
    r.update({k: str(v) for k, v in kw.items()})
    return r


def test_files_good(tmp_path):
    make_clip(tmp_path, "a.flac")
    assert check_files([frow(tmp_path, "a.flac")], tmp_path) == []


def test_missing_file(tmp_path):
    make_clip(tmp_path, "a.flac")
    r = frow(tmp_path, "a.flac"); (tmp_path / "a.flac").unlink()
    assert codes(check_files([r], tmp_path)) == {"MISSING_FILE"}


def test_corrupt_file(tmp_path):
    p = make_clip(tmp_path, "a.flac"); r = frow(tmp_path, "a.flac")
    p.write_bytes(b"not audio at all")
    assert "CORRUPT_FILE" in codes(check_files([r], tmp_path))


def test_hash_mismatch(tmp_path):
    make_clip(tmp_path, "a.flac")
    r = frow(tmp_path, "a.flac", sha256="0" * 64)
    assert "HASH_MISMATCH" in codes(check_files([r], tmp_path))


def test_file_wrong_sample_rate(tmp_path):
    make_clip(tmp_path, "a.flac", sr=8000)
    assert "WRONG_SAMPLE_RATE" in codes(check_files([frow(tmp_path, "a.flac", sample_rate=16000)], tmp_path))


def test_file_too_short_eligible(tmp_path):
    make_clip(tmp_path, "a.flac", n=1000)
    assert "TOO_SHORT_ELIGIBLE" in codes(check_files([frow(tmp_path, "a.flac")], tmp_path))


def test_silent_eligible(tmp_path):
    make_clip(tmp_path, "a.flac", noise=False)
    assert "SILENT_ELIGIBLE" in codes(check_files([frow(tmp_path, "a.flac")], tmp_path))


def test_declared_unreadable_is_allowed(tmp_path):
    p = make_clip(tmp_path, "a.flac"); r = frow(tmp_path, "a.flac", eligible=0, exclusion_reason="unreadable_audio", n_samples=0)
    p.write_bytes(b"junk")
    assert check_files([r], tmp_path) == []


# ---- builder ----

def test_builder_end_to_end(tmp_path):
    (tmp_path / "protocols").mkdir(); (tmp_path / "extract/flac_T").mkdir(parents=True); (tmp_path / "extract/flac_D").mkdir(parents=True)
    t, d = [], []
    for i in range(4):
        make_clip(tmp_path / "extract/flac_T", f"T_{i}.flac", n=N if i else 800)
        t.append(f"T_{i%2} T_{i} F - - - - bonafide bonafide -" if i % 2 else f"T_{i%2} T_{i} F - - - AC1 A01 spoof -")
    for i in range(6):
        make_clip(tmp_path / "extract/flac_D", f"D_{i}.flac")
        d.append(f"D_{i} D_{i} F - - - AC1 A09 spoof -")
    (tmp_path / "protocols/ASVspoof5.train.tsv").write_text("\n".join(t) + "\nT_9 T_missing F - - - AC1 A01 spoof -\n")
    (tmp_path / "protocols/ASVspoof5.dev.track_1.tsv").write_text("\n".join(d))
    rows, extra = build(tmp_path)
    assert extra["not_downloaded"] == {"train": 1}
    short = next(r for r in rows if r["trial_id"] == "T_0")
    assert short["exclusion_reason"] == "too_short_for_head" and short["eligible"] == 0
    assert {r["split"] for r in rows if r["trial_id"].startswith("D_")} == {"dev", "lock"}
    assert not ({r["speaker_id"] for r in rows if r["split"] == "dev"} & {r["speaker_id"] for r in rows if r["split"] == "lock"})


def test_lock_speakers_deterministic():
    a = lock_speakers([f"s{i}" for i in range(10)])
    assert a == lock_speakers([f"s{i}" for i in reversed(range(10))]) and len(a) == 5


def test_constants_match_protocol_v1():
    p = Path(__file__).resolve().parents[3] / "VR-E/docs/evaluation/paired-protocol-v1.json"
    if not p.exists():
        pytest.skip("paired protocol file not in this checkout")
    j = json.loads(p.read_text())
    assert j["audio"]["min_valid_samples_for_head"] == schema.MIN_VALID_SAMPLES_FOR_HEAD
    assert j["audio"]["sample_rate_hz"] == schema.SAMPLE_RATE
    assert j["roster"]["attack_floor_min_spoof_n"]["value"] == schema.LOCK_ATTACK_MIN_SPOOF
    assert j["roster"]["attack_floor_min_groups"]["value"] == schema.LOCK_ATTACK_MIN_GROUPS
    assert j["roster"]["clean_bonafide_floor_min_n"]["value"] == schema.LOCK_CLEAN_BONAFIDE_MIN

