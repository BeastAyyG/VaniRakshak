"""Build the fresh evaluation set from ASVspoof 2019 LA (ODC-By). Audio stays in a private folder.

    python -m ml.fresh_eval.build select --out PRIVATE_DIR
    python -m ml.fresh_eval.build fetch  --out PRIVATE_DIR
    python -m ml.fresh_eval.build provenance --out PRIVATE_DIR\n    python -m ml.fresh_eval.build seal   --out PRIVATE_DIR

Selection is a pure function of the published protocol files and a fixed seed, so it can be
re-run and compared. No model is loaded anywhere.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import remote_zip, spec

PROTOCOL_MEMBER = "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.{kind}.txt"
PROTOCOL_KIND = {"eval": "trl", "dev": "trl", "train": "trn"}
AUDIO_MEMBER = "LA/ASVspoof2019_LA_{split}/flac/{utt}.flac"


def parse_protocol(text: str):
    """Rows of (speaker, utterance, attack or '-', key). Fails on a malformed line."""
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[4] not in ("bonafide", "spoof"):
            raise ValueError(f"protocol line {n} is malformed")
        spk, utt, _, attack, key = parts
        if (key == "bonafide") != (attack == "-"):
            raise ValueError(f"protocol line {n}: key and attack disagree")
        rows.append((spk, utt, attack, key))
    return rows


def rank(utt: str) -> str:
    return hashlib.sha256(f"{spec.SEED}:{utt}".encode()).hexdigest()


def select(rows, pool: str):
    """Deterministic pick: bona fide, then SPOOF_PER_ATTACK per allowed attack of this pool."""
    allowed = [a for a, v in spec.ATTACKS.items() if v[0] == pool]
    bona = sorted((r for r in rows if r[3] == "bonafide"), key=lambda r: rank(r[1]))
    want = spec.BONA_PER_POOL[pool]
    chosen = bona if want == 0 else bona[:want]
    for a in sorted(allowed):
        pick = sorted((r for r in rows if r[2] == a), key=lambda r: rank(r[1]))[:spec.SPOOF_PER_ATTACK]
        chosen += pick
    return sorted(chosen, key=lambda r: r[1])


def cmd_select(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    zf = remote_zip.open_directory(spec.SOURCE["url"], spec.SOURCE["zip_bytes"])
    index = {i.filename: i for i in zf.infolist()}
    plan = []
    for pool, split in spec.POOL_SPLITS.items():
        name = PROTOCOL_MEMBER.format(split=split, kind=PROTOCOL_KIND[split])
        text = remote_zip.read_member(spec.SOURCE["url"], index[name]).decode("ascii")
        (out / f"protocol-{split}.txt").write_text(text, encoding="ascii")
        for spk, utt, attack, key in select(parse_protocol(text), pool):
            member = AUDIO_MEMBER.format(split=split, utt=utt)
            if member not in index:
                raise ValueError(f"{member} missing from the zip")
            plan.append((pool, split, spk, utt, attack, key, member))
    with (out / "plan.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["pool", "split", "speaker_id", "utterance_id", "attack_id", "key", "member"])
        w.writerows(plan)
    print(f"planned {len(plan)} clips")


def pcm_sha256(samples: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<i2").tobytes()).hexdigest()


def cmd_fetch(out: Path, workers: int = 6) -> None:
    zf = remote_zip.open_directory(spec.SOURCE["url"], spec.SOURCE["zip_bytes"])
    index = {i.filename: i for i in zf.infolist()}
    with (out / "plan.tsv").open(encoding="utf-8") as f:
        plan = list(csv.DictReader(f, delimiter="\t"))
    audio = out / "audio"
    lock, done = threading.Lock(), [0]

    def one(r):
        label = "genuine" if r["key"] == "bonafide" else "spoof"
        rel = f"audio/{r['pool']}/{label}/{r['utterance_id']}.flac"
        dest = out / rel
        if not dest.exists():
            data = remote_zip.read_member(spec.SOURCE["url"], index[r["member"]])
            tmp = dest.with_suffix(".part")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
            tmp.replace(dest)
        data = dest.read_bytes()
        pcm, rate = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
        if rate != spec.SAMPLE_RATE or pcm.shape[1] != 1:
            raise ValueError(f"{rel}: expected 16 kHz mono")
        pcm = pcm[:, 0]
        attack = r["attack_id"] if r["attack_id"] != "-" else ""
        family = spec.ATTACKS[attack][1] if attack else ""
        with lock:
            done[0] += 1
            if done[0] % 500 == 0:
                print("fetched", done[0], flush=True)
        return {
            "path": rel, "sha256": hashlib.sha256(data).hexdigest(), "pcm_sha256": pcm_sha256(pcm),
            "pool": r["pool"], "source": f"{spec.SOURCE['name']}-{r['split']}", "corpus": spec.SOURCE["corpus_of_origin"],
            "licence": spec.SOURCE["licence"], "speaker_id": r["speaker_id"], "utterance_id": r["utterance_id"],
            "label": "genuine" if r["key"] == "bonafide" else "spoof", "attack_id": attack,
            "attack_family": family, "n_samples": len(pcm), "sample_rate": rate,
            "duration_s": f"{len(pcm) / rate:.3f}",
        }

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, plan))
    rows.sort(key=lambda r: r["path"])
    with (out / "manifest.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=spec.MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"manifest rows {len(rows)}")


def tree_sha256(root: Path) -> str:
    """One hash for the whole audio tree: sorted 'relative path NUL file sha256' lines."""
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        fh = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{p.relative_to(root).as_posix()}\0{fh}\n".encode())
    return h.hexdigest()


def cmd_seal(out: Path) -> None:
    seal = {
        "manifest_sha256": hashlib.sha256((out / "manifest.tsv").read_bytes()).hexdigest(),
        "audio_tree_sha256": tree_sha256(out / "audio"),
        "audio_files": sum(1 for x in (out / "audio").rglob("*") if x.is_file()),
    }
    (out / "seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(seal, indent=2))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["select", "fetch", "seal", "provenance"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6, help="parallel range requests for fetch")
    args = p.parse_args(argv)
    if args.command == "fetch":
        cmd_fetch(args.out, args.workers)
    elif args.command == "provenance":
        from .codecs import write_provenance
        record = write_provenance(Path(__file__).resolve().parents[2], args.out / "codec-provenance.json")
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        {"select": cmd_select, "seal": cmd_seal}[args.command](args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
