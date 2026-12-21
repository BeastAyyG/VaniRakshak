"""Manifest schema and constants for the rebuilt training dataset.

Eligibility constants mirror paired protocol v1 (draft PR #40,
docs/evaluation/paired-protocol-v1.json). They are copied, not imported, because
that PR is not on main. `test_constants_match_protocol_v1` pins them to the
protocol file when it is present.
"""

COLUMNS = [
    "path",              # relative to the raw root, forward slashes; never absolute
    "sha256",            # sha256 of the file bytes
    "source",            # e.g. asvspoof5-train
    "licence",           # SPDX-like id of the source licence
    "speaker_id",
    "speaker_group_id",  # PR #40 grouping key; equals speaker_id here
    "target_group_id",   # spoof target identity; empty for bona fide
    "group_id",          # utterance family; one utterance per group in ASVspoof 5
    "trial_id",          # unique per clip
    "label",             # bonafide | spoof
    "attack_type",       # A01.. for spoof, bonafide otherwise
    "duration_s",
    "n_samples",
    "sample_rate",
    "split",             # train | dev | lock
    "eligible",          # 1 or 0
    "exclusion_reason",  # empty when eligible
]

SPLITS = ("train", "dev", "lock")
LABELS = ("bonafide", "spoof")
EXCLUSION_REASONS = (
    "unreadable_audio", "too_short", "too_short_for_head", "silent",
    "duplicate_content", "label_conflict", "consent_withdrawn",
)

SAMPLE_RATE = 16000
# PR #40: 4 frames * 320 hop + 400 receptive field => (4 - 1) * 320 + 400
MIN_FRAMES_FOR_HEAD = 4
MIN_VALID_SAMPLES_FOR_HEAD = (MIN_FRAMES_FOR_HEAD - 1) * 320 + 400  # 1360
SILENT_STD = 1e-6  # PR #40 normalisation skips windows with std <= 1e-6

# PR #40 roster floors for the lock split.
LOCK_CLEAN_BONAFIDE_MIN = 500
LOCK_ATTACK_MIN_SPOOF = 50
LOCK_ATTACK_MIN_GROUPS = 20

# Spec for label balance: bona fide fraction of eligible clips per split.
# ASVspoof 5 is spoof-heavy by design (about 9% bona fide in train).
BONAFIDE_FRACTION_RANGE = (0.05, 0.60)

LICENCE = "ODC-By-1.0"
