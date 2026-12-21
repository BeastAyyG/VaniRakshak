"""Make E's harness importable (VR_PAIRED_EVAL_ROOT) or collect only the prerequisite test."""

from ml.aasist_l_control._shared import PairedEvalUnavailable, ensure_paired_eval

try:
    ensure_paired_eval()
    collect_ignore_glob = ["test_00_prerequisite.py"]
except PairedEvalUnavailable:
    # Only test_00_prerequisite.py is collected; it reports the skip and its reason.
    collect_ignore_glob = ["test_aasist_*.py"]
