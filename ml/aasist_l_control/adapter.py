"""Strict AASIST-L exporter/loader on top of E's registry, plus valid-length handling.

AASIST-L (``ml.aasist_model.AASISTLHead``) cannot mask padded frames: its
BatchNorm/graph stack and the four spectral chunks all see every frame. E's
registry therefore refuses partially padded input for it. ``AasistLRunner``
meets the protocol's frame mask by trimming each sample to its valid frames
before the forward pass, which is exact in eval mode (BatchNorm uses running
statistics, so samples do not interact).

Synthetic shape/contract tests only. Nothing here is evidence about a real model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from ._shared import ensure_paired_eval

ensure_paired_eval()

from ml.aasist_model import AASISTLHead  # noqa: E402
from ml.paired_eval import audio_guard, registry  # noqa: E402
from ml.paired_eval.protocol import Protocol  # noqa: E402

HEAD_ID = "aasist_l"
MODULE_CLASS = "AASISTLHead"
FRONTEND = "microsoft/wavlm-base-plus"
IN_DIM = 768
MERGE_LAYERS = 12
#: AASISTLHead views its first 4 * (T // 4) frames as 4 spectral chunks; fewer than 4 frames cannot run.
MIN_VALID_FRAMES = 4


class AasistLAdapterError(ValueError):
    """Input or checkpoint violates the AASIST-L adapter contract."""


def aasist_l_factory() -> torch.nn.Module:
    """The one AASIST-L architecture the paired protocol allows: base-plus width, 12-layer attentive merge."""
    return AASISTLHead(in_dim=IN_DIM, merge_layers=MERGE_LAYERS, freeze_merge=False)


def register(replace: bool = True) -> None:
    """Register ``aasist_l`` with E's registry (idempotent). Does not modify E's modules."""
    registry.register_head_factory(HEAD_ID, aasist_l_factory, module_class=MODULE_CLASS, replace=replace)


def _check_architecture(module: torch.nn.Module) -> None:
    if type(module).__name__ != MODULE_CLASS:
        raise AasistLAdapterError(f"expected {MODULE_CLASS}, got {type(module).__name__}")
    if getattr(module, "in_dim", None) != IN_DIM:
        raise AasistLAdapterError(f"in_dim {getattr(module, 'in_dim', None)} != {IN_DIM} (wrong frontend width)")
    if getattr(module, "merge_layers", None) != MERGE_LAYERS or getattr(module, "merge", None) is None:
        raise AasistLAdapterError(
            f"merge_layers {getattr(module, 'merge_layers', None)} != {MERGE_LAYERS}; "
            "a single-layer or partial-merge head cannot consume hidden states 0..11")


def export(module: torch.nn.Module, seed: int, protocol: Protocol,
           calibration: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Strict export payload (E's schema). Checks the architecture before E's own checks."""
    register(replace=True)
    _check_architecture(module)
    return registry.export_head(module, HEAD_ID, seed, protocol, calibration)


def load(payload: Mapping[str, Any], protocol: Protocol, require_calibration: bool = False) -> registry.LoadedHead:
    """Strictly load a payload as AASIST-L. Any mismatch raises ``registry.RegistryError``."""
    register(replace=True)
    loaded = registry.load_head(payload, protocol, expected_head_id=HEAD_ID,
                                require_calibration=require_calibration)
    _check_architecture(loaded.module)
    return loaded


def legacy_checkpoint_to_payload(ckpt: Mapping[str, Any], seed: int, protocol: Protocol) -> Dict[str, Any]:
    """Convert an in-memory ``ml/train_cm.py`` checkpoint dict to a strict, UNCALIBRATED payload.

    The caller loads the file (not done here). Only a 12-layer-merge, base-plus checkpoint can
    be exported. Historical ``eer_threshold`` / ``operating_threshold`` are never copied into the
    calibration: thresholds are recalibrated on development rows (protocol: never borrowed).
    """
    register(replace=True)
    if ckpt.get("frontend") != FRONTEND:
        raise AasistLAdapterError(f"checkpoint frontend {ckpt.get('frontend')!r} != {FRONTEND!r}")
    if (ckpt.get("merge_layers") or None) != MERGE_LAYERS:
        raise AasistLAdapterError(
            f"checkpoint merge_layers={ckpt.get('merge_layers')!r}; only {MERGE_LAYERS}-layer merge is exportable")
    head = registry.build_aasist_from_legacy(ckpt)  # strict load
    return export(head, seed, protocol, calibration=None)


def valid_frames_from_mask(mask: Sequence[bool]) -> int:
    """Number of valid frames of a contiguous-prefix frame mask. Holes or empty masks are refused."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 1 or m.size == 0:
        raise AasistLAdapterError("frame mask must be a non-empty 1-D bool array")
    n = int(m.sum())
    if n == 0 or not bool(m[:n].all()):
        raise AasistLAdapterError("frame mask must be a contiguous valid prefix")
    return n


def valid_frames_from_samples(valid_samples: int) -> int:
    """Protocol rule (E's ``audio_guard.frame_mask``): valid frames for ``valid_samples`` of audio."""
    return valid_frames_from_mask(audio_guard.frame_mask(valid_samples))


def require_head_minimum(valid_samples: int) -> None:
    """Defence in depth behind E's roster rule: a row below the head minimum must have been declared
    ineligible with exclusion_reason ``too_short_for_head``. Reaching the scorer with one is an error."""
    need = (MIN_VALID_FRAMES - 1) * 320 + 400
    if int(valid_samples) < need:
        raise AasistLAdapterError(
            f"{valid_samples} valid samples is below the AASIST-L minimum {need}; the roster must declare "
            "exclusion_reason too_short_for_head")


class AasistLRunner:
    """Run a loaded AASIST-L head on 12 hidden-state tensors with per-sample valid lengths."""

    def __init__(self, loaded: registry.LoadedHead):
        if loaded.spec.head_id != HEAD_ID:
            raise AasistLAdapterError(f"not an AASIST-L head: {loaded.spec.head_id!r}")
        _check_architecture(loaded.module)
        self.loaded = loaded
        self.module = loaded.module

    def logits(self, features: Sequence[torch.Tensor], valid_frames: Optional[Sequence[int]] = None) -> torch.Tensor:
        """(B, 2) float32 logits ordered (spoof, genuine). Eval mode only, no gradients."""
        if self.module.training:
            raise AasistLAdapterError("runner requires eval mode")
        if not isinstance(features, (list, tuple)) or len(features) != 12:
            raise AasistLAdapterError("features must be a list of 12 hidden-state tensors (indices 0..11)")
        b, t, w = features[0].shape
        for f in features:
            if f.shape != (b, t, w) or f.dtype != torch.float32:
                raise AasistLAdapterError("all hidden states must be float32 with one common (B, T, 768) shape")
        if w != IN_DIM:
            raise AasistLAdapterError(f"hidden width {w} != {IN_DIM}")
        if valid_frames is None:
            vf = [t] * b
        else:
            vf = [int(v) for v in valid_frames]
            if len(vf) != b:
                raise AasistLAdapterError("valid_frames must have one entry per sample")
        for v in vf:
            if not MIN_VALID_FRAMES <= v <= t:
                raise AasistLAdapterError(f"valid frames {v} outside {MIN_VALID_FRAMES}..{t}")
        out = torch.empty(b, 2, dtype=torch.float32)
        with torch.no_grad():
            for n in sorted(set(vf)):
                idx = [i for i, v in enumerate(vf) if v == n]
                sub = [f[idx, :n, :] for f in features]
                out[idx] = registry.forward_logits(self.module, sub)
        if not bool(torch.isfinite(out).all()):
            raise AasistLAdapterError("non-finite logits")
        return out
