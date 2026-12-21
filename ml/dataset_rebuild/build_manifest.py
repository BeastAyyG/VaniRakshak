"""Build the dataset manifest from ASVspoof 5 protocol files and downloaded audio.

Only clips that exist on disk become rows. Protocol rows without a file are
"not downloaded" and are counted in the summary, never guessed.

Splits: ASVspoof 5 train speakers -> train. ASVspoof 5 dev speakers are split by
speaker (hash order, half and half) into dev and lock (the paired-protocol gate
split). No speaker, target or utterance crosses a split.

Usage:
  python -m ml.dataset_rebuild.build_manifest --raw RAW_DIR --out manifest.tsv --summary summary.json
RAW_DIR holds protocols/ and extract/flac_T, extract/flac_D.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .schema import (COLUMNS, LICENCE, MIN_VALID_SAMPLES_FOR_HEAD, SAMPLE_RATE,
                     SILENT_STD)

SOURCES = {
    "train": ("asvspoof5-train", "protocols/ASVspoof5.train.tsv", "extract/flac_T"),
    "dev": ("asvspoof5-dev", "protocols/ASVspoof5.dev.track_1.tsv", "extract/flac_D"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_protocol(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        c = line.split()
        if len(c) < 9:
            continue
        key = c[8]
        rows.append({"speaker": c[0], "file": c[1], "attack": c[7], "key": key})
    return rows


def lock_speakers(dev_speakers, seed: str = "vr-dataset-v1") -> set[str]:
    """Half of the dev speakers (by hash order) go to the lock split."""
    order = sorted(set(dev_speakers), key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    return set(order[len(order) // 2:])


def audio_facts(p: Path) -> dict:
    """Readable -> samples, rate, silent flag. Unreadable -> reason."""
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:
        return {"ok": False}
    if data.ndim > 1:
        data = data.mean(axis=1)
    n = int(data.shape[0])
    silent = n == 0 or float(np.std(data)) <= SILENT_STD
    return {"ok": True, "n": n, "sr": int(sr), "silent": silent}


def build(raw: Path) -> tuple[list[dict], dict]:
    proto = {s: read_protocol(raw / pr) for s, (_, pr, _) in SOURCES.items()}
    lock = lock_speakers(r["speaker"] for r in proto["dev"])
    rows, not_downloaded = [], Counter()
    for src_split, (source, _, folder) in SOURCES.items():
        for r in proto[src_split]:
            f = raw / folder / f"{r['file']}.flac"
            if not f.exists():
                not_downloaded[src_split] += 1
                continue
            split = "train" if src_split == "train" else ("lock" if r["speaker"] in lock else "dev")
            a = audio_facts(f)
            reason = ""
            if not a["ok"]:
                reason = "unreadable_audio"
            elif a["silent"]:
                reason = "silent"
            elif a["n"] < MIN_VALID_SAMPLES_FOR_HEAD:
                reason = "too_short_for_head"
            n = a.get("n", 0)
            bona = r["key"] == "bonafide"
            rows.append({
                "path": f"{folder}/{r['file']}.flac",
                "sha256": sha256_file(f),
                "source": source, "licence": LICENCE,
                "speaker_id": r["speaker"], "speaker_group_id": r["speaker"],
                "target_group_id": "" if bona else r["speaker"],
                "group_id": r["file"], "trial_id": r["file"],
                "label": "bonafide" if bona else "spoof",
                "attack_type": "bonafide" if bona else r["attack"],
                "duration_s": round(n / a["sr"], 4) if a.get("sr") else 0,
                "n_samples": n, "sample_rate": a.get("sr", 0),
                "split": split, "eligible": int(not reason), "exclusion_reason": reason,
            })
    # Duplicate content inside one split: keep the first, exclude the rest.
    seen = {}
    for row in rows:
        k = (row["split"], row["sha256"])
        if k in seen and row["eligible"]:
            row["eligible"], row["exclusion_reason"] = 0, "duplicate_content"
        seen.setdefault(k, row["trial_id"])
    return rows, {"not_downloaded": dict(not_downloaded)}


def summarize(rows: list[dict], extra: dict) -> dict:
    def count(keyf):
        return dict(sorted(Counter(keyf(r) for r in rows).items()))
    return {
        "total_rows": len(rows),
        "by_split_label": count(lambda r: f"{r['split']}/{r['label']}"),
        "by_source": count(lambda r: r["source"]),
        "by_split_attack": count(lambda r: f"{r['split']}/{r['attack_type']}"),
        "eligible": count(lambda r: f"{r['split']}/{'eligible' if r['eligible'] else 'excluded:' + r['exclusion_reason']}"),
        "speakers_per_split": {s: len({r["speaker_id"] for r in rows if r["split"] == s}) for s in ("train", "dev", "lock")},
        "hours": round(sum(r["duration_s"] for r in rows) / 3600, 2),
        "sample_rate": SAMPLE_RATE, "licence": LICENCE, **extra,
    }


def write_tsv(rows: list[dict], out: Path) -> None:
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    a = ap.parse_args()
    rows, extra = build(a.raw)
    write_tsv(rows, a.out)
    a.summary.write_text(json.dumps(summarize(rows, extra), indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
