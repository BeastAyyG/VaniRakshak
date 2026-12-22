"""Codec conditions for the fresh set, made by the same function the full-1222 run used.

``aligned_pcm`` is a copy of ``ml/paired_eval/preflight.py::aligned_pcm`` (file SHA-256 below).
It flushes the encoder with silence, removes the fixed codec delay, then trims to the input length.
The codec round trip itself is ``ml.real_codecs.apply_real_codec`` on main.

Conditions are made on the fly. Nothing is stored. The scoring run should pass the pinned ffmpeg
(built by ``codec.sh``, ffmpeg 8.1.2 with opencore AMR-NB and vo-amrwbenc) as ``ffmpeg``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from ml.real_codecs import apply_real_codec, find_ffmpeg

CODEC_DELAY = {"g711u": 0, "g711a": 0, "amrnb_12k2": 80, "amrwb_12k65": 95}

# Hashes of the files the full-1222 run was built from (its source.json).
PINNED = {
    "preflight.py": "067024fa88510a84d8c36e53c4e1a916eda26067898529fc8c361502cc55a28c",
    "codec.sh": "32bfb18cd6efd447ae0f9ecd7c8e9817c66bac5944ec645a6ab2cfaacf2ea034",
    "ml/real_codecs.py": "fda11ec38aac00522fc8bf67f10ce1a60ddf823f9b597dd63d05aad62181c5dc",
    # The Linux ffmpeg 8.1.2 binary that codec.sh built and the full-1222 run used (recorded in its run files).
    "ffmpeg": "76036c5dc7713a2ea39473c9d71761ab30d806e7a028ca2e1d5670bc697419f5",
}


def aligned_pcm(source: np.ndarray, condition: str, ffmpeg: str | None) -> np.ndarray:
    if condition == "clean":
        return source
    delay = CODEC_DELAY[condition]
    padded = np.pad(source, (0, 320)) if delay else source
    decoded = apply_real_codec(padded, condition, ffmpeg)
    extra = len(decoded) - len(padded)
    if extra not in ((0, 320) if condition == "amrnb_12k2" else (0,)):
        raise ValueError(f"unexpected {condition} codec length")
    result = decoded[delay:delay + len(source)]
    if result.shape != source.shape or not np.isfinite(result).all():
        raise ValueError(f"invalid {condition} codec output")
    return result


def conditions(pcm_int16: np.ndarray, ffmpeg: str | None, names=("clean", "g711u", "g711a", "amrnb_12k2", "amrwb_12k65")):
    """Yield (name, float32 audio in [-1, 1]) for one clip."""
    # The pinned run only saw fixed 64000-sample windows, a multiple of the 320-sample codec frame.
    # aligned_pcm rejects other lengths (G.711 resampling, AMR frame padding), so a clip is padded
    # with zeros to a multiple of 320 here and trimmed back to its own length afterwards.
    n = len(pcm_int16)
    source = np.pad(pcm_int16.astype(np.float32) / 32768.0, (0, -n % 320))
    for name in names:
        yield name, aligned_pcm(source, name, ffmpeg)[:n]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(repo_root: Path, ffmpeg: str | None = None) -> dict:
    """Tool and decoder versions, for the record. AMR needs an ffmpeg with both encoders."""
    exe = ffmpeg or find_ffmpeg()
    if not exe:
        raise RuntimeError("no ffmpeg with libopencore_amrnb and libvo_amrwbenc found")
    run = lambda *a: subprocess.run([exe, "-hide_banner", *a], capture_output=True, text=True, check=True).stdout
    version = subprocess.run([exe, "-version"], capture_output=True, text=True, check=True).stdout.splitlines()
    enc, dec = run("-encoders"), run("-decoders")
    import scipy

    return {
        "pinned_ffmpeg_binary_sha256": PINNED["ffmpeg"],
        "ffmpeg_is_the_pinned_binary": _sha(Path(exe)) == PINNED["ffmpeg"],
        "ffmpeg_version_line": version[0],
        "ffmpeg_configuration": next((l for l in version if l.startswith("configuration:")), "")[:2000],
        "ffmpeg_sha256": _sha(Path(exe)),
        "amr_encoders": [n for n in ("libopencore_amrnb", "libvo_amrwbenc") if n in enc],
        "amr_decoders": [n for n in ("amrnb", "amrwb") if f" {n} " in dec],
        "numpy": np.__version__, "scipy": scipy.__version__,
        "real_codecs_sha256": _sha(repo_root / "ml" / "real_codecs.py"),
        "aligned_pcm_copied_from": {"file": "ml/paired_eval/preflight.py", "file_sha256": PINNED["preflight.py"]},
        "pinned_build_script_sha256": PINNED["codec.sh"],
        "pinned_real_codecs_sha256": PINNED["ml/real_codecs.py"],
        "delays": CODEC_DELAY,
    }


def write_provenance(repo_root: Path, out: Path, ffmpeg: str | None = None) -> dict:
    record = provenance(repo_root, ffmpeg)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
