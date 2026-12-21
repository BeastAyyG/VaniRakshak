"""Model-aware head registry with a strict exporter and loader.

Common interface for every head (F: aasist_l, G: mamba2_bidir)::

    head(features) -> logits (B, 2)  or  (aux, logits (B, 2))

``features`` is a list of 12 float32 tensors (B, T, 768), one per WavLM hidden
state 0..11. Logit index 0 is spoof and index 1 is genuine. A head that masks
padded frames sets the class attribute ``accepts_frame_mask = True`` and takes a
``frame_mask`` keyword (B, T) bool; others reject partially padded input unless
the caller opts in.

Nothing here falls back silently: an unknown head, a head registered under the
wrong id, a payload for a different architecture, a state dict with missing or
unexpected keys, or a head that does not return exactly two finite logits is an
error. G registers its factory with ``register_head_factory`` without editing
this module.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import torch

from .protocol import Protocol


class RegistryError(ValueError):
    """A head is unknown, mislabeled, mismatched or violates the interface."""


class UnknownHeadError(RegistryError):
    pass


class HeadNotRegisteredError(RegistryError):
    pass


@dataclass(frozen=True)
class HeadSpec:
    head_id: str
    architecture: str
    frontend: str
    embedding_dim: int
    num_hidden_states: int
    num_logits: int
    module_class: Optional[str]  # expected type(module).__name__; None = set at registration


SPECS: Dict[str, HeadSpec] = {
    "aasist_l": HeadSpec("aasist_l", "aasist-l", "microsoft/wavlm-base-plus", 768, 12, 2, "AASISTLHead"),
    "mamba2_bidir": HeadSpec("mamba2_bidir", "mamba2-bidir", "microsoft/wavlm-base-plus", 768, 12, 2, None),
}

HEAD_PAYLOAD_FIELDS: Dict[str, str] = {
    "head_id": "aasist_l|mamba2_bidir",
    "architecture": "aasist-l|mamba2-bidir, must match the registry spec",
    "frontend": "WavLM repo id, must match the protocol",
    "embedding_dim": "768",
    "hidden_state_indices": "[0..11]",
    "num_logits": "2",
    "logit_order": "[spoof, genuine]",
    "seed": "42|43|44",
    "state_dict": "mapping name -> tensor",
    "model_digest": "sha256 of the canonical state dict",
    "protocol_digest": "digest of the protocol the head was exported under",
    "layer_merge": "the protocol layer_merge object (softmax over hidden states 0..11, zero init)",
    "calibration": "null or {threshold: float, calibration_id: str}",
}

_FACTORIES: Dict[str, Callable[[], torch.nn.Module]] = {}
_CLASS_OVERRIDE: Dict[str, str] = {}


def _aasist_factory() -> torch.nn.Module:
    from ml.aasist_model import AASISTLHead

    return AASISTLHead(in_dim=768, merge_layers=12)


def register_head_factory(head_id: str, factory: Callable[[], torch.nn.Module],
                          module_class: Optional[str] = None, replace: bool = False) -> None:
    """Register the constructor for a head. Seam for G's mamba2_bidir module."""
    if head_id not in SPECS:
        raise UnknownHeadError(f"unknown head {head_id!r}; known: {sorted(SPECS)}")
    if head_id in _FACTORIES and not replace:
        raise RegistryError(f"factory for {head_id!r} already registered")
    if SPECS[head_id].module_class is None and not module_class:
        raise RegistryError(f"{head_id!r} requires module_class (the expected class name)")
    _FACTORIES[head_id] = factory
    if module_class:
        _CLASS_OVERRIDE[head_id] = module_class


def unregister_head_factory(head_id: str) -> None:
    _FACTORIES.pop(head_id, None)
    _CLASS_OVERRIDE.pop(head_id, None)


def get_spec(head_id: str) -> HeadSpec:
    try:
        return SPECS[head_id]
    except (KeyError, TypeError):
        raise UnknownHeadError(f"unknown head {head_id!r}; known: {sorted(SPECS)}") from None


def _expected_class(head_id: str) -> str:
    return _CLASS_OVERRIDE.get(head_id) or get_spec(head_id).module_class  # type: ignore[return-value]


def build_head(head_id: str) -> torch.nn.Module:
    spec = get_spec(head_id)
    factory = _FACTORIES.get(head_id)
    if factory is None and head_id == "aasist_l":
        factory = _aasist_factory
    if factory is None:
        raise HeadNotRegisteredError(
            f"no factory registered for {head_id!r}; its owner must call register_head_factory. "
            "No other head is substituted.")
    module = factory()
    expected = _expected_class(head_id)
    if type(module).__name__ != expected:
        raise RegistryError(f"head {head_id!r} built a {type(module).__name__}, expected {expected}")
    return module


def state_dict_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Canonical SHA-256 over sorted names, dtypes, shapes and raw bytes."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        t = state_dict[name]
        if not isinstance(t, torch.Tensor):
            raise RegistryError(f"state_dict[{name!r}] is not a tensor")
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)
        h.update(name.encode() + b"|" + str(t.dtype).encode() + b"|" + str(tuple(t.shape)).encode() + b"|")
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def forward_logits(module: torch.nn.Module, features: List[torch.Tensor],
                   frame_mask: Optional[torch.Tensor] = None,
                   allow_unmasked_padding: bool = False) -> torch.Tensor:
    """Run a head and return exactly (B, 2) finite logits (spoof, genuine)."""
    if not isinstance(features, (list, tuple)) or len(features) != 12:
        raise RegistryError("features must be a list of 12 hidden-state tensors")
    kwargs = {}
    if frame_mask is not None:
        if getattr(module, "accepts_frame_mask", False):
            kwargs["frame_mask"] = frame_mask
        elif not bool(frame_mask.all()) and not allow_unmasked_padding:
            raise RegistryError(
                f"{type(module).__name__} cannot mask padded frames; refusing partially padded input")
    out = module(list(features), **kwargs)
    logits = out[-1] if isinstance(out, (tuple, list)) else out
    b = features[0].shape[0]
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (b, 2):
        raise RegistryError(f"head must return logits of shape ({b}, 2), got {getattr(logits, 'shape', type(logits))}")
    if not bool(torch.isfinite(logits).all()):
        raise RegistryError("head returned non-finite logits")
    return logits


def _probe(module: torch.nn.Module, protocol: Protocol) -> None:
    g = torch.Generator().manual_seed(0)
    feats = [torch.randn(2, 40, protocol.hidden_width, generator=g) for _ in protocol.hidden_indices]
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            forward_logits(module, feats)
    finally:
        module.train(was_training)


def export_head(module: torch.nn.Module, head_id: str, seed: int, protocol: Protocol,
                calibration: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Build the strict export payload for a trained head (never run here on real weights)."""
    spec = get_spec(head_id)
    if type(module).__name__ != _expected_class(head_id):
        raise RegistryError(
            f"module is a {type(module).__name__} but was exported as {head_id!r} ({_expected_class(head_id)})")
    if seed not in protocol.seeds:
        raise RegistryError(f"seed {seed} not in protocol seeds")
    _probe(module, protocol)
    sd = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    cal = None
    if calibration is not None:
        cal = {"threshold": float(calibration["threshold"]), "calibration_id": str(calibration["calibration_id"])}
        if not np.isfinite(cal["threshold"]):
            raise RegistryError("non-finite calibration threshold")
    return {
        "head_id": head_id,
        "architecture": spec.architecture,
        "frontend": spec.frontend,
        "embedding_dim": spec.embedding_dim,
        "hidden_state_indices": list(protocol.hidden_indices),
        "num_logits": 2,
        "logit_order": ["spoof", "genuine"],
        "seed": int(seed),
        "state_dict": sd,
        "model_digest": state_dict_digest(sd),
        "protocol_digest": protocol.digest,
        "layer_merge": dict(protocol.layer_merge),
        "calibration": cal,
    }


@dataclass
class LoadedHead:
    module: torch.nn.Module
    spec: HeadSpec
    seed: int
    model_digest: str
    threshold: Optional[float]
    calibration_id: Optional[str]


def load_head(payload: Mapping[str, Any], protocol: Protocol, expected_head_id: Optional[str] = None,
              require_calibration: bool = True, require_protocol_digest: bool = True) -> LoadedHead:
    """Strictly load an exported payload. Raises RegistryError on any mismatch."""
    if not isinstance(payload, Mapping):
        raise RegistryError("payload must be a mapping")
    missing = [k for k in HEAD_PAYLOAD_FIELDS if k not in payload]
    extra = [k for k in payload if k not in HEAD_PAYLOAD_FIELDS]
    if missing or extra:
        raise RegistryError(f"payload fields invalid: missing={missing} unknown={extra}")
    head_id = payload["head_id"]
    spec = get_spec(head_id)
    if expected_head_id is not None and head_id != expected_head_id:
        raise RegistryError(f"payload is for {head_id!r} but {expected_head_id!r} was requested")
    if payload["architecture"] != spec.architecture:
        raise RegistryError(
            f"architecture {payload['architecture']!r} does not match {head_id!r} ({spec.architecture!r})")
    if payload["frontend"] != spec.frontend or payload["frontend"] != protocol.raw["frontend"]["repo"]:
        raise RegistryError(f"wrong frontend {payload['frontend']!r}")
    if payload["embedding_dim"] != spec.embedding_dim or spec.embedding_dim != protocol.hidden_width:
        raise RegistryError(f"embedding_dim {payload['embedding_dim']!r} != {spec.embedding_dim}")
    if list(payload["hidden_state_indices"]) != list(protocol.hidden_indices):
        raise RegistryError("hidden_state_indices must be exactly 0..11 (stale or single-layer export)")
    if payload["num_logits"] != 2 or list(payload["logit_order"]) != ["spoof", "genuine"]:
        raise RegistryError("exactly two logits ordered (spoof, genuine) are required")
    if payload["seed"] not in protocol.seeds:
        raise RegistryError(f"seed {payload['seed']!r} not in protocol seeds")
    if payload["layer_merge"] != protocol.layer_merge:
        raise RegistryError("layer_merge differs from the protocol (both heads must use the same merge)")
    if require_protocol_digest and payload["protocol_digest"] != protocol.digest:
        raise RegistryError("payload was exported under a different protocol digest")
    sd = payload["state_dict"]
    if not isinstance(sd, Mapping) or not sd:
        raise RegistryError("state_dict missing or empty")
    if state_dict_digest(sd) != payload["model_digest"]:
        raise RegistryError("model_digest does not match the state_dict")

    module = build_head(head_id)
    try:
        module.load_state_dict(dict(sd), strict=True)
    except RuntimeError as e:
        raise RegistryError(f"state_dict does not fit {head_id!r}: {str(e).splitlines()[0]}") from None
    mw = getattr(getattr(module, "merge", None), "weights", None)
    if mw is not None and tuple(mw.shape) != (len(protocol.hidden_indices),):
        raise RegistryError(f"merge.weights has shape {tuple(mw.shape)}, expected (12,)")
    module.eval()
    _probe(module, protocol)

    cal = payload["calibration"]
    threshold = calibration_id = None
    if cal is not None:
        if set(cal) != {"threshold", "calibration_id"} or not np.isfinite(cal["threshold"]):
            raise RegistryError("calibration must be {threshold: finite, calibration_id}")
        threshold, calibration_id = float(cal["threshold"]), str(cal["calibration_id"])
    elif require_calibration:
        raise RegistryError("payload has no calibration")
    return LoadedHead(module, spec, int(payload["seed"]), payload["model_digest"], threshold, calibration_id)


# --- legacy (ml/train_cm.py) checkpoints ------------------------------------------------------

_LEGACY_WIDTH = {"microsoft/wavlm-base-plus": 768, "microsoft/wavlm-large": 1024}


def build_aasist_from_legacy(ckpt: Mapping[str, Any]) -> torch.nn.Module:
    """Build the AASIST-L head that a train_cm checkpoint describes and load it strictly.

    Replaces ``AASISTLHead(in_dim=...)`` + ``load_state_dict(strict=False)``, which
    silently dropped the merge weights of attentive-merge checkpoints.
    """
    from ml.aasist_model import AASISTLHead

    if ckpt.get("architecture", "aasist-l") != "aasist-l":
        raise RegistryError(f"checkpoint architecture {ckpt.get('architecture')!r} is not aasist-l")
    frontend = ckpt.get("frontend")
    if frontend not in _LEGACY_WIDTH:
        raise RegistryError(f"checkpoint frontend {frontend!r} is missing or unknown")
    if "state_dict" not in ckpt:
        raise RegistryError("checkpoint has no state_dict")
    merge = ckpt.get("merge_layers") or None
    head = AASISTLHead(in_dim=_LEGACY_WIDTH[frontend], merge_layers=merge,
                       freeze_merge=bool(ckpt.get("freeze_merge", False)))
    try:
        head.load_state_dict(ckpt["state_dict"], strict=True)
    except RuntimeError as e:
        raise RegistryError(f"checkpoint does not fit its declared head: {str(e).splitlines()[0]}") from None
    return head.eval()
