"""Validator for the fresh evaluation set. Reads the private manifest and audio, prints one line per issue.

    python -m ml.fresh_eval.validate --root PRIVATE_DIR [--asv5-index FILE] [--full] [--json]

Without --full, audio is checked by file hash only. With --full every clip is decoded.
Exit code 0 means no issues.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import spec


def read_manifest(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if tuple(reader.fieldnames or ()) != spec.MANIFEST_COLUMNS:
            raise ValueError("manifest columns differ from the schema")
        return list(reader)


def read_asv5_index(path: Path):
    pcm, files, speakers = set(), set(), set()
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pcm.add(r["pcm_sha256"])
            files.add(r["file_sha256"])
            speakers.add(r["speaker_id"])
    return pcm, files, speakers


def check(rows, root: Path, asv5=None, full=False, ffmpeg_record: Path | None = None):
    """Return a list of (code, message). Empty list means the set passes."""
    issues = []
    add = lambda code, msg: issues.append((code, msg))

    seen_path, seen_sha, seen_pcm, seen_utt = set(), defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        rel = r["path"]
        if rel in seen_path:
            add("DUP_PATH", rel)
        seen_path.add(rel)
        seen_sha[r["sha256"]].append(rel)
        seen_pcm[r["pcm_sha256"]].append(rel)
        seen_utt[r["utterance_id"]].append(rel)
        f = (root / rel).resolve()
        if not f.is_relative_to(root.resolve()):
            add("PATH_ESCAPES_ROOT", rel)
            continue
        if not f.is_file():
            add("FILE_MISSING", rel)
            continue
        data = f.read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            add("SHA_MISMATCH", rel)
        if full:
            try:
                pcm, rate = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
            except Exception as exc:  # noqa: BLE001 - reported as an issue
                add("DECODE_FAIL", f"{rel}: {exc}")
                continue
            if rate != spec.SAMPLE_RATE or pcm.shape[1] != 1:
                add("FORMAT", rel)
                continue
            mono = np.ascontiguousarray(pcm[:, 0], dtype="<i2")
            if hashlib.sha256(mono.tobytes()).hexdigest() != r["pcm_sha256"]:
                add("PCM_SHA_MISMATCH", rel)
            if len(mono) != int(r["n_samples"]):
                add("LENGTH_MISMATCH", rel)
            if not mono.any():
                add("SILENT_CLIP", rel)
        if int(r["n_samples"]) < spec.MIN_SAMPLES:
            add("TOO_SHORT", rel)
    for name, table in (("DUP_FILE_SHA", seen_sha), ("DUP_PCM_SHA", seen_pcm), ("DUP_UTTERANCE", seen_utt)):
        for key, paths in table.items():
            if len(paths) > 1:
                add(name, f"{len(paths)} clips share one value ({paths[0]} ...)")

    # Pools: disjoint by speaker, by source partition and by attack system.
    pools = defaultdict(lambda: {"speaker": set(), "source": set(), "attack": set()})
    for r in rows:
        p = pools[r["pool"]]
        p["speaker"].add(r["speaker_id"])
        p["source"].add(r["source"])
        if r["attack_id"]:
            p["attack"].add(r["attack_id"])
    if set(pools) != {"calibration", "confirm"}:
        add("POOLS", f"expected calibration and confirm, got {sorted(pools)}")
    if len(pools) >= 2:
        a, b = (pools[k] for k in sorted(pools)[:2])
        for what in ("speaker", "source", "attack"):
            both = a[what] & b[what]
            if both:
                add(f"POOL_{what.upper()}_OVERLAP", f"{len(both)} shared")

    # Labels, attacks, corpus, licence, family.
    for r in rows:
        rel = r["path"]
        if r["label"] not in ("genuine", "spoof"):
            add("BAD_LABEL", rel)
        if (r["label"] == "genuine") != (r["attack_id"] == ""):
            add("LABEL_ATTACK_MISMATCH", rel)
        if r["attack_id"]:
            known = spec.ATTACKS.get(r["attack_id"])
            if known is None:
                add("ATTACK_NOT_ALLOWED", f"{rel}: {r['attack_id']}")
                continue
            if known[0] != r["pool"]:
                add("ATTACK_IN_WRONG_POOL", rel)
            if known[1] != r["attack_family"]:
                add("FAMILY_MISMATCH", rel)
            if spec.ASV5_FAMILIES & ({known[1]} | set(known[2])):
                add("ATTACK_FAMILY_IN_ASV5", f"{rel}: {r['attack_id']}")
        if r["corpus"].lower() in spec.BANNED_CORPORA or not r["corpus"]:
            add("BANNED_OR_MISSING_CORPUS", rel)
        if r["licence"] not in spec.ALLOWED_LICENCES:
            add("LICENCE_NOT_ALLOWED", f"{rel}: {r['licence']!r}")
        if not r["speaker_id"]:
            add("MISSING_SPEAKER", rel)

    # Size floor for the sealed pool.
    confirm = [r for r in rows if r["pool"] == "confirm"]
    genuine = sum(r["label"] == "genuine" for r in confirm)
    if genuine < spec.MIN_CONFIRM_GENUINE:
        add("CONFIRM_TOO_FEW_GENUINE", f"{genuine} < {spec.MIN_CONFIRM_GENUINE}")
    per = Counter(r["attack_family"] for r in confirm if r["label"] == "spoof")
    for fam, n in per.items():
        if n < spec.MIN_SPOOF_PER_FAMILY:
            add("CONFIRM_TOO_FEW_SPOOF", f"{fam}: {n} < {spec.MIN_SPOOF_PER_FAMILY}")
    if not per:
        add("CONFIRM_NO_SPOOF", "no spoof clips in the confirm pool")

    # Overlap with ASVspoof 5.
    if asv5 is None:
        add("ASV5_INDEX_MISSING", "no ASVspoof 5 index given; overlap not checked")
    else:
        pcm, files, speakers = asv5
        for r in rows:
            if r["pcm_sha256"] in pcm:
                add("ASV5_AUDIO_OVERLAP", r["path"])
            if r["sha256"] in files:
                add("ASV5_FILE_OVERLAP", r["path"])
            if r["speaker_id"] in speakers:
                add("ASV5_SPEAKER_ID_OVERLAP", r["path"])

    # Codec provenance record.
    if ffmpeg_record is None or not ffmpeg_record.is_file():
        add("CODEC_PROVENANCE_MISSING", "codec-provenance.json not found")
    else:
        rec = json.loads(ffmpeg_record.read_text(encoding="utf-8"))
        for key in ("ffmpeg_version_line", "ffmpeg_sha256", "amr_encoders", "real_codecs_sha256", "pinned_build_script_sha256"):
            if not rec.get(key):
                add("CODEC_PROVENANCE_INCOMPLETE", key)
        if sorted(rec.get("amr_encoders", [])) != ["libopencore_amrnb", "libvo_amrwbenc"]:
            add("CODEC_PROVENANCE_ENCODERS", str(rec.get("amr_encoders")))
        if rec.get("real_codecs_sha256") != rec.get("pinned_real_codecs_sha256"):
            add("CODEC_SCRIPT_DIFFERS_FROM_PINNED", "ml/real_codecs.py hash differs from the full-1222 run")
    return issues


def counts(rows):
    table = Counter((r["pool"], r["label"], r["attack_family"] or "-") for r in rows)
    return sorted(table.items())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--asv5-index", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    rows = read_manifest(args.root / "manifest.tsv")
    asv5 = read_asv5_index(args.asv5_index) if args.asv5_index else None
    issues = check(rows, args.root, asv5, args.full, args.root / "codec-provenance.json")
    if args.json:
        print(json.dumps({"rows": len(rows), "issues": issues, "counts": counts(rows)}, indent=2))
    else:
        for code, msg in issues[:200]:
            print(f"{code}: {msg}")
        if len(issues) > 200:
            print(f"... {len(issues) - 200} more")
        print(f"rows={len(rows)} issues={len(issues)} -> {'PASS' if not issues else 'FAIL'}")
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
