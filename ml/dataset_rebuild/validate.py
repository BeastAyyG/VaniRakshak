"""Validate a dataset manifest (and optionally the audio it points at).

Exit code 0 only when no rule fails. Each failure has a code, listed in RULES.
Usage: python -m ml.dataset_rebuild.validate --raw RAW_DIR --manifest manifest.tsv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .build_manifest import sha256_file
from .schema import (BONAFIDE_FRACTION_RANGE, COLUMNS, EXCLUSION_REASONS, LABELS,
                     LOCK_ATTACK_MIN_GROUPS, LOCK_ATTACK_MIN_SPOOF,
                     LOCK_CLEAN_BONAFIDE_MIN, MIN_VALID_SAMPLES_FOR_HEAD,
                     SAMPLE_RATE, SILENT_STD, SPLITS)

RULES = (
    "SCHEMA", "BAD_VALUE", "PATH_NOT_RELATIVE", "DUPLICATE_PATH", "DUPLICATE_TRIAL_ID",
    "MISSING_FILE", "CORRUPT_FILE", "HASH_MISMATCH", "WRONG_SAMPLE_RATE",
    "SPEAKER_OVERLAP", "GROUP_OVERLAP", "TARGET_OVERLAP", "DUPLICATE_AUDIO_ACROSS_SPLITS",
    "LABEL_CONFLICT", "TOO_SHORT_ELIGIBLE", "WRONG_TOO_SHORT_EXCLUSION", "SILENT_ELIGIBLE",
    "EXCLUSION_INCONSISTENT", "LABEL_IMBALANCE", "LOCK_FLOOR",
)


@dataclass(frozen=True)
class Issue:
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


def load_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        if r.fieldnames != COLUMNS:
            raise ValueError(f"SCHEMA: columns {r.fieldnames} != {COLUMNS}")
        return list(r)


def _is_abs(p: str) -> bool:
    return p.startswith(("/", "\\")) or (len(p) > 1 and p[1] == ":") or ".." in p.split("/")


def check_rows(rows: list[dict]) -> list[Issue]:
    """Rules that need only the manifest."""
    bad: list[Issue] = []
    seen_path, seen_trial = set(), set()
    for r in rows:
        who = r["trial_id"]
        if r["label"] not in LABELS or r["split"] not in SPLITS:
            bad.append(Issue("BAD_VALUE", f"{who}: label={r['label']} split={r['split']}"))
        if r["exclusion_reason"] and r["exclusion_reason"] not in EXCLUSION_REASONS:
            bad.append(Issue("BAD_VALUE", f"{who}: exclusion_reason={r['exclusion_reason']}"))
        if _is_abs(r["path"]):
            bad.append(Issue("PATH_NOT_RELATIVE", f"{who}: {r['path']}"))
        if r["path"] in seen_path:
            bad.append(Issue("DUPLICATE_PATH", r["path"]))
        if r["trial_id"] in seen_trial:
            bad.append(Issue("DUPLICATE_TRIAL_ID", r["trial_id"]))
        seen_path.add(r["path"]); seen_trial.add(r["trial_id"])
        elig = r["eligible"] == "1"
        if elig == bool(r["exclusion_reason"]):
            bad.append(Issue("EXCLUSION_INCONSISTENT", f"{who}: eligible={r['eligible']} reason='{r['exclusion_reason']}'"))
        if int(r["sample_rate"]) != SAMPLE_RATE and r["exclusion_reason"] != "unreadable_audio":
            bad.append(Issue("WRONG_SAMPLE_RATE", f"{who}: manifest says {r['sample_rate']}"))
        n = int(r["n_samples"])
        if elig and n < MIN_VALID_SAMPLES_FOR_HEAD:
            bad.append(Issue("TOO_SHORT_ELIGIBLE", f"{who}: {n} < {MIN_VALID_SAMPLES_FOR_HEAD} samples"))
        if r["exclusion_reason"] == "too_short_for_head" and n >= MIN_VALID_SAMPLES_FOR_HEAD:
            bad.append(Issue("WRONG_TOO_SHORT_EXCLUSION", f"{who}: {n} samples is long enough"))

    # Disjointness across splits (PR #40 grouping rule).
    for code, col in (("SPEAKER_OVERLAP", "speaker_id"), ("SPEAKER_OVERLAP", "speaker_group_id"), ("GROUP_OVERLAP", "group_id"),
                      ("TARGET_OVERLAP", "target_group_id")):
        where = defaultdict(set)
        for r in rows:
            if r[col]:
                where[r[col]].add(r["split"])
        for k, s in where.items():
            if len(s) > 1:
                bad.append(Issue(code, f"{k} in {sorted(s)}"))
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    for h, rs in by_hash.items():
        if len({r["split"] for r in rs}) > 1:
            bad.append(Issue("DUPLICATE_AUDIO_ACROSS_SPLITS", f"{h[:12]} in {sorted({r['split'] for r in rs})}"))
        if len({r["label"] for r in rs}) > 1:
            bad.append(Issue("LABEL_CONFLICT", f"{h[:12]} has labels {sorted({r['label'] for r in rs})}"))

    # Label balance per split, eligible clips only.
    lo, hi = BONAFIDE_FRACTION_RANGE
    for s in SPLITS:
        el = [r for r in rows if r["split"] == s and r["eligible"] == "1"]
        if not el:
            bad.append(Issue("LABEL_IMBALANCE", f"{s}: no eligible clips"))
            continue
        frac = sum(r["label"] == "bonafide" for r in el) / len(el)
        if not lo <= frac <= hi:
            bad.append(Issue("LABEL_IMBALANCE", f"{s}: bona fide fraction {frac:.3f} outside [{lo}, {hi}]"))

    # Lock floors (PR #40 roster). Cells below the attack floor are ineligible
    # there, so only fail when no attack cell reaches the floor.
    lock = [r for r in rows if r["split"] == "lock" and r["eligible"] == "1"]
    n_clean = sum(r["label"] == "bonafide" for r in lock)
    if n_clean < LOCK_CLEAN_BONAFIDE_MIN:
        bad.append(Issue("LOCK_FLOOR", f"{n_clean} lock bona fide clips, floor {LOCK_CLEAN_BONAFIDE_MIN}"))
    cells = defaultdict(list)
    for r in lock:
        if r["label"] == "spoof":
            cells[r["attack_type"]].append(r)
    ok = [a for a, rs in cells.items()
          if len(rs) >= LOCK_ATTACK_MIN_SPOOF and len({x["group_id"] for x in rs}) >= LOCK_ATTACK_MIN_GROUPS]
    if not ok:
        bad.append(Issue("LOCK_FLOOR", f"no lock attack reaches {LOCK_ATTACK_MIN_SPOOF} spoof / {LOCK_ATTACK_MIN_GROUPS} groups"))
    return bad


def check_files(rows: list[dict], raw: Path) -> list[Issue]:
    """Rules that need the audio: presence, decode, hash, rate, length, silence."""
    bad: list[Issue] = []
    for r in rows:
        who, p = r["trial_id"], raw / r["path"]
        if not p.is_file():
            bad.append(Issue("MISSING_FILE", f"{who}: {r['path']}"))
            continue
        declared_bad = r["exclusion_reason"] == "unreadable_audio"
        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        except Exception as e:
            if not declared_bad:
                bad.append(Issue("CORRUPT_FILE", f"{who}: {type(e).__name__}"))
            continue
        if declared_bad:
            bad.append(Issue("EXCLUSION_INCONSISTENT", f"{who}: declared unreadable but decodes"))
        if sha256_file(p) != r["sha256"]:
            bad.append(Issue("HASH_MISMATCH", who))
        if sr != SAMPLE_RATE:
            bad.append(Issue("WRONG_SAMPLE_RATE", f"{who}: file is {sr} Hz"))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if int(data.shape[0]) != int(r["n_samples"]):
            bad.append(Issue("HASH_MISMATCH", f"{who}: {data.shape[0]} samples on disk, manifest {r['n_samples']}"))
        if r["eligible"] == "1":
            if data.shape[0] < MIN_VALID_SAMPLES_FOR_HEAD:
                bad.append(Issue("TOO_SHORT_ELIGIBLE", f"{who}: {data.shape[0]} samples on disk"))
            if data.shape[0] == 0 or float(np.std(data)) <= SILENT_STD:
                bad.append(Issue("SILENT_ELIGIBLE", who))
    return bad


def validate(manifest: Path, raw: Path | None) -> list[Issue]:
    try:
        rows = load_manifest(manifest)
    except ValueError as e:
        return [Issue("SCHEMA", str(e))]
    issues = check_rows(rows)
    if raw is not None:
        issues += check_files(rows, raw)
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--raw", type=Path, help="audio root; omit to check the manifest alone")
    a = ap.parse_args()
    issues = validate(a.manifest, a.raw)
    for i in issues[:200]:
        print(i)
    if len(issues) > 200:
        print(f"... {len(issues) - 200} more")
    print(f"{'PASS' if not issues else 'FAIL'}: {len(issues)} issue(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
