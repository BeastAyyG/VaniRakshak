import pytest


def test_paired_eval_harness_available():
    pytest.skip("E's ml.paired_eval (issue #32, commit d7bb83a) is not importable: set VR_PAIRED_EVAL_ROOT "
                "to a checkout of that commit. The AASIST-L control tests were NOT run.")
