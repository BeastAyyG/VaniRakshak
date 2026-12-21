"""Locate E's shared harness (``ml.paired_eval``) without copying or editing it.

E's harness (issue #32, PR #40, commit ``d7bb83a859ea49727f15c25bb23e06335f0e80e8``)
lives in a different worktree and is not on this branch's ``main`` yet. Both
trees have a regular ``ml`` package, so ``PYTHONPATH`` alone would shadow one of
them. ``ensure_paired_eval`` therefore appends E's ``ml`` directory to
``ml.__path__`` so ``ml.paired_eval`` resolves from E while ``ml.aasist_model``
keeps resolving from this tree.

Set ``VR_PAIRED_EVAL_ROOT`` to the root of a checkout of E's commit.
"""

from __future__ import annotations

import importlib
import os
import subprocess
from pathlib import Path
from typing import Optional

E_COMMIT = "d7bb83a859ea49727f15c25bb23e06335f0e80e8"
ENV_VAR = "VR_PAIRED_EVAL_ROOT"


class PairedEvalUnavailable(ImportError):
    """E's shared harness cannot be imported."""


def ensure_paired_eval(root: Optional[str] = None):
    """Import and return ``ml.paired_eval``; raise PairedEvalUnavailable if it is absent."""
    import ml

    try:
        return importlib.import_module("ml.paired_eval")
    except ImportError:
        pass
    root = root or os.environ.get(ENV_VAR)
    if not root:
        raise PairedEvalUnavailable(
            f"ml.paired_eval is not importable and {ENV_VAR} is not set; point it at a checkout of "
            f"issue #32 commit {E_COMMIT}")
    ml_dir = Path(root) / "ml"
    if not (ml_dir / "paired_eval" / "__init__.py").is_file():
        raise PairedEvalUnavailable(f"{ml_dir / 'paired_eval'} does not exist")
    if str(ml_dir) not in [str(p) for p in ml.__path__]:
        ml.__path__.append(str(ml_dir))
    importlib.invalidate_caches()
    try:
        return importlib.import_module("ml.paired_eval")
    except ImportError as e:  # pragma: no cover - defensive
        raise PairedEvalUnavailable(str(e)) from e


def paired_eval_commit() -> Optional[str]:
    """Best-effort git HEAD of the checkout that provides ml.paired_eval (None if not a git tree)."""
    pe = ensure_paired_eval()
    repo = Path(pe.__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=20, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
