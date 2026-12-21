"""Resolution of PR #24 (Goal 2) against PR #40 (paired evaluation, issue #32).

Both intents must survive in ml/evaluate_cm.py and ml/train_cm.py. Checked by
parsing source, as test_goal2_code_gaps.py does, so no torch is needed.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = (ROOT / "ml" / "evaluate_cm.py").read_text(encoding="utf-8")
TRAIN = (ROOT / "ml" / "train_cm.py").read_text(encoding="utf-8")


def test_no_conflict_markers():
    for src in (EVAL, TRAIN):
        assert "<<<<<<<" not in src and ">>>>>>>" not in src


def test_evaluate_keeps_both_intents():
    # #40: strict head from the checkpoint, load failures abort.
    assert "build_aasist_from_legacy(ckpt)" in EVAL
    assert "AudioLoadError" in EVAL
    # #24: merge layer list reaches the feature selector.
    assert 'ckpt.get("merge_layer_list")' in EVAL
    assert "select_wavlm_features(" in EVAL and "merge_layer_list" in EVAL


def test_train_keeps_both_intents():
    for name in ("calibration_block", "resolve_merge_config", "RawBoostAugmenter",
                 "NeuralCodecAugmenter", "LoadFailureTracker", "AudioLoadError"):
        assert name in TRAIN
    assert "extra_raw_augmenters" in TRAIN and "max_load_failures" in TRAIN