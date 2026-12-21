"""Synthetic world for the AASIST-L control tests. Random tensors and a tiny random head only.

No audio, no checkpoint, no WavLM. Nothing here is evidence about a real model.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, List

import numpy as np
import torch

from ml.aasist_l_control import adapter
from ml.paired_eval.features import feature_digest
from ml.paired_eval.protocol import Protocol, load_protocol

FRAMES = 199
WIDTH = 768


def hx(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def small_protocol() -> Protocol:
    """E's protocol (unmodified file) with tiny floors so a few synthetic trials are eligible."""
    raw = copy.deepcopy(load_protocol())
    raw["roster"]["attack_floor_min_spoof_n"]["value"] = 3
    raw["roster"]["attack_floor_min_groups"]["value"] = 3
    raw["roster"]["clean_bonafide_floor_min_n"]["value"] = 3
    return Protocol.from_dict(raw)


def provider(row) -> np.ndarray:
    """Deterministic float16 (12, 199, 768) 'hidden states' keyed on (trial, condition)."""
    seed = int(hx(f"feat|{row['trial_id']}|{row['condition']}")[:12], 16)
    return np.random.default_rng(seed).normal(0, 1, (12, FRAMES, WIDTH)).astype(np.float16)


def build_roster(p: Protocol, n_dev=5, n_lock_b=3, n_spoof=3, attacks=("A01", "A02"),
                 valid_samples=64000) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def add(tid, split, label, attack, grp, spk, tgt):
        for c in p.conditions:
            r = {"trial_id": tid, "group_id": grp, "speaker_group_id": spk, "target_group_id": tgt,
                 "label": label, "attack_id": attack, "split": split, "condition": c,
                 "window_start": 0, "window_end": valid_samples, "valid_samples": valid_samples,
                 "input_digest": hx("in|" + tid), "feature_digest": None, "eligible": True,
                 "exclusion_reason": None}
            r["feature_digest"] = feature_digest(provider(r))
            rows.append(r)

    for i in range(n_dev):
        add(f"db{i}", "dev", "bonafide", None, f"g-db{i}", f"s-db{i}", None)
    for i in range(n_lock_b):
        add(f"lb{i}", "lock", "bonafide", None, f"g-lb{i}", f"s-lb{i}", None)
    for a in attacks:
        for i in range(n_spoof):
            add(f"ls-{a}-{i}", "lock", "spoof", a, f"g-ls-{a}-{i}", f"s-ls-{a}-{i}", f"t-ls-{a}-{i}")
    return rows


def tiny_head(seed: int = 0) -> torch.nn.Module:
    """A randomly initialised AASIST-L head (~89k parameters). Deterministic per seed."""
    torch.manual_seed(seed)
    return adapter.aasist_l_factory().eval()


def hidden(b=2, t=30, seed=0) -> List[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, t, WIDTH, generator=g) for _ in range(12)]
