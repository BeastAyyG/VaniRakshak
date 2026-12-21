"""Bidirectional Mamba-2 head candidate (issue #34, track/mamba-2). UNVALIDATED.

Status: specification plumbing only. The real Mamba-2 kernel has not been run, upstream
revisions are pinned but platform/CUDA compatibility is untested (see
docs/22-mamba2-candidate.md) and no trained weights exist. Nothing here is a candidate result.

Architecture (draft preregistration docs/20, PR #27):
  12 WavLM hidden states (B,T,768) -> learned softmax layer merge (zero init = mean,
  same contract as the AASIST-L control; E's protocol uses this merge)
  -> Linear 768->64 -> LayerNorm -> forward Mamba-2 and an independent backward
  Mamba-2 over VALID frames only (valid frames reversed, original order restored)
  -> concat (128) -> Linear 128->64 -> residual add -> zero padded frames
  -> masked temporal mean -> Linear 64->2, logits ordered (spoof, genuine).

There is no fallback: without ``mamba_ssm`` construction raises ImportError. A simplified
SSM is never substituted. ``block_factory`` exists so tests can inject a clearly named
fake block; a head built that way is not a Mamba-2 candidate.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import platform
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_ID = "mamba2_bidir"
MODULE_CLASS = "Mamba2BidirHead"
NUM_HIDDEN_STATES = 12
IN_DIM = 768
D_MODEL = 64

# Draft starting config. Subject to the target kernel accepting it. No upstream
# revision is pinned by the draft, so ``upstream_revision`` is deliberately None.
CANDIDATE_CONFIG: Dict[str, Any] = {
    "head_id": HEAD_ID,
    "status": "unvalidated",
    "d_model": D_MODEL,
    "d_state": 64,
    "d_conv": 4,
    "expand": 2,
    "headdim": 64,
    "upstream_package": "mamba-ssm",
    "upstream_module": "mamba_ssm.modules.mamba2.Mamba2",
    "upstream_version": "v2.3.2.post1",
    "upstream_revision": "a14b1dff0454a3bc27d9eb31355dc01e4b2490ec",
    "upstream_release_url": "https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1",
    "causal_conv1d_package": "causal-conv1d",
    "causal_conv1d_version": "v1.7.0",
    "causal_conv1d_revision": "cd81f0413cad2fc1e6f17e785ac39f59aae690cd",
    "causal_conv1d_release_url": "https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0",
    "layer_merge": "learned softmax (zero init), matches AASIST-L control per E's protocol",
    "platform_cuda_compatibility": "untested",
    "real_kernel_execution": "untested",
    "logit_order": ("spoof", "genuine"),
}


def _real_mamba2_block() -> nn.Module:
    """Construct the upstream Mamba-2 block or fail clearly. Never substitutes."""
    if importlib.util.find_spec("mamba_ssm") is None:
        raise ImportError(
            "mamba2_bidir needs the upstream `mamba_ssm` package (Mamba2 block) which is not "
            "installed. Install the pinned revisions from ml/requirements-mamba2.txt "
            "(docs/22-mamba2-candidate.md) in the isolated Mamba environment. "
            "No substitute SSM is provided.")
    from mamba_ssm.modules.mamba2 import Mamba2  # type: ignore

    c = CANDIDATE_CONFIG
    return Mamba2(d_model=c["d_model"], d_state=c["d_state"], d_conv=c["d_conv"],
                  expand=c["expand"], headdim=c["headdim"])


class Mamba2BidirHead(nn.Module):
    accepts_frame_mask = True

    def __init__(self, block_factory: Optional[Callable[[], nn.Module]] = None) -> None:
        super().__init__()
        factory = block_factory or _real_mamba2_block
        self.uses_real_kernel = block_factory is None
        self.merge_weights = nn.Parameter(torch.zeros(NUM_HIDDEN_STATES))
        self.proj_in = nn.Linear(IN_DIM, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.fwd = factory()
        self.bwd = factory()
        self.proj_out = nn.Linear(2 * D_MODEL, D_MODEL)
        self.classifier = nn.Linear(D_MODEL, 2)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def _validate(features: List[torch.Tensor], frame_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if not isinstance(features, (list, tuple)) or len(features) != NUM_HIDDEN_STATES:
            raise ValueError(f"expected a list of {NUM_HIDDEN_STATES} hidden-state tensors")
        shape = features[0].shape
        if len(shape) != 3 or shape[2] != IN_DIM:
            raise ValueError(f"each hidden state must be (B, T, {IN_DIM}), got {tuple(shape)}")
        if any(f.shape != shape for f in features):
            raise ValueError("all hidden states must share one shape")
        b, t, _ = shape
        if b == 0 or t == 0:
            raise ValueError("zero-length input is rejected")
        if frame_mask is None:
            mask = torch.ones(b, t, dtype=torch.bool, device=features[0].device)
        else:
            if frame_mask.dtype != torch.bool or tuple(frame_mask.shape) != (b, t):
                raise ValueError(f"frame_mask must be bool of shape ({b}, {t})")
            mask = frame_mask
        if bool((mask.sum(dim=1) == 0).any()):
            raise ValueError("every clip needs at least one valid frame (zero valid length rejected)")
        if not all(bool(torch.isfinite(f).all()) for f in features):
            raise ValueError("non-finite hidden states are rejected")
        return mask

    @staticmethod
    def _compaction_indices(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Index maps that put valid frames first (order kept) and reverse only those.

        Returns (fwd_idx, rev_idx, lengths). ``gather(x, fwd_idx)`` compacts valid frames to
        the front, ``gather(x, rev_idx)`` also reverses them; padded slots follow unreversed.
        """
        b, t = mask.shape
        lengths = mask.sum(dim=1)
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)  # valid first, stable
        pos = torch.arange(t, device=mask.device).unsqueeze(0).expand(b, t)
        within = pos < lengths.unsqueeze(1)
        rev_pos = torch.where(within, lengths.unsqueeze(1) - 1 - pos, pos)
        rev_idx = torch.gather(order, 1, rev_pos)
        return order, rev_idx, lengths

    def forward(self, features: List[torch.Tensor], frame_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self._validate(features, frame_mask)
        b, t = mask.shape
        w = F.softmax(self.merge_weights, dim=0).view(-1, 1, 1, 1)
        x = (torch.stack(list(features), 0) * w).sum(0)            # (B,T,768)
        h = self.norm(self.proj_in(x))                              # (B,T,64)
        m = mask.unsqueeze(-1).to(h.dtype)
        h = h * m

        order, rev_idx, _ = self._compaction_indices(mask)
        inv = torch.argsort(order, dim=1)
        gi = lambda idx: idx.unsqueeze(-1).expand(-1, -1, D_MODEL)  # noqa: E731

        # Compact valid frames to the front so padding trails and cannot reach valid
        # frames through causal blocks. Both passes see only valid frames, then padded
        # slots are discarded.
        hc = torch.gather(h, 1, gi(order))
        f = self.fwd(hc)
        hr = torch.gather(h, 1, gi(rev_idx))
        r = self.bwd(hr)
        # undo reversal on the compacted layout (an involution on the valid prefix)
        lengths = mask.sum(dim=1)
        pos = torch.arange(t, device=mask.device).unsqueeze(0).expand(b, t)
        rev_pos = torch.where(pos < lengths.unsqueeze(1), lengths.unsqueeze(1) - 1 - pos, pos)
        r = torch.gather(r, 1, gi(rev_pos))
        # back to original frame positions
        f = torch.gather(f, 1, gi(inv))
        r = torch.gather(r, 1, gi(inv))

        y = self.proj_out(torch.cat([f, r], dim=-1))                # (B,T,64)
        y = (h + y) * m                                             # residual, mask padding
        pooled = y.sum(1) / m.sum(1).clamp(min=1)                   # masked temporal mean
        logits = self.classifier(pooled)                            # (B,2) spoof, genuine
        return pooled, logits


def build_mamba2_bidir() -> nn.Module:
    """Registry factory. Raises ImportError when the real kernel package is absent."""
    return Mamba2BidirHead()


def register(replace: bool = False) -> None:
    """Register with E's registry (ml.paired_eval.registry). Explicit, no import side effects."""
    try:
        from ml.paired_eval import registry
    except ImportError as e:  # E's harness (issue #32) not on this revision
        raise ImportError("ml.paired_eval.registry (issue #32 harness) is not available") from e
    registry.register_head_factory(HEAD_ID, build_mamba2_bidir, module_class=MODULE_CLASS, replace=replace)


def environment_report() -> Dict[str, Any]:
    """Read-only inspection. Imports no kernel and runs nothing on the GPU."""
    def ver(name: str) -> Optional[str]:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "mamba_ssm": ver("mamba-ssm") or ver("mamba_ssm"),
        "causal_conv1d": ver("causal-conv1d") or ver("causal_conv1d"),
        "triton": ver("triton"),
        "real_kernel_importable": importlib.util.find_spec("mamba_ssm") is not None,
        "upstream_revision_pinned": CANDIDATE_CONFIG["upstream_revision"] is not None,
        "pinned_mamba_ssm": CANDIDATE_CONFIG["upstream_revision"],
        "pinned_causal_conv1d": CANDIDATE_CONFIG["causal_conv1d_revision"],
        "platform_cuda_compatibility": CANDIDATE_CONFIG["platform_cuda_compatibility"],
        "real_kernel_execution": CANDIDATE_CONFIG["real_kernel_execution"],
    }
