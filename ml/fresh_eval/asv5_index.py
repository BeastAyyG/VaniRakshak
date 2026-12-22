"""Decode every ASVspoof 5 clip of the rebuilt set (PR #45 manifest) and index its PCM hash.

The index is private. It lets the validator prove that no clip of the fresh set is an exact
copy of any ASVspoof 5 clip, even after re-encoding (the hash is over decoded 16-bit samples).

    python -m ml.fresh_eval.asv5_index --manifest manifest.tsv --raw-root raw --out asv5-pcm-index.tsv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def _one(args):
    root, rel = args
    pcm, rate = sf.read(str(root / rel), dtype="int16", always_2d=True)
    return rel, hashlib.sha256(np.ascontiguousarray(pcm[:, 0], dtype="<i2").tobytes()).hexdigest(), len(pcm), rate


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)
    with args.manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    jobs = [(args.raw_root, r["path"]) for r in rows]
    by_path = {r["path"]: r for r in rows}
    with ProcessPoolExecutor(args.workers) as ex, args.out.open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(["pcm_sha256", "file_sha256", "n_samples", "speaker_id"])
        for i, (rel, pcm_sha, n, rate) in enumerate(ex.map(_one, jobs, chunksize=64), 1):
            r = by_path[rel]
            if rate != 16000 or n != int(r["n_samples"]):
                raise ValueError(f"{rel}: rate or length differs from the manifest")
            w.writerow([pcm_sha, r["sha256"], n, r["speaker_id"]])
            if i % 5000 == 0:
                print("indexed", i, flush=True)
    print("indexed", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
