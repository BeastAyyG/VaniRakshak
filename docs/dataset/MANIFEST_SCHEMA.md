# Rebuilt training dataset: manifest schema

Source: ASVspoof 5 database (Zenodo 10.5281/zenodo.14498691, ODC-By 1.0, open access, no sign-in).
Rebuild of the lost R42 data. No claim of matching the original. See the owner-private R42 recovery notes.
Audio is never committed. Paths in the manifest are relative to the raw root.

Build and check:

    python -m ml.dataset_rebuild.build_manifest --raw RAW --out manifest.tsv --summary summary.json
    python -m ml.dataset_rebuild.validate --raw RAW --manifest manifest.tsv

Tab-separated, columns in this order:

| Column | Meaning |
|---|---|
| path | relative path of the FLAC file |
| sha256 | sha256 of the file bytes |
| source | asvspoof5-train or asvspoof5-dev |
| licence | ODC-By-1.0 |
| speaker_id, speaker_group_id | speaker (spoof clips: the target speaker) |
| target_group_id | spoof target speaker, empty for bona fide |
| group_id, trial_id | one clip is one group and one trial |
| label | bonafide or spoof |
| attack_type | A01..A32 for spoof, bonafide otherwise |
| duration_s, n_samples, sample_rate | measured from the file |
| split | train, dev or lock |
| eligible, exclusion_reason | 1/0 and a reason from paired protocol v1 |

Splits: ASVspoof 5 train speakers are `train`. ASVspoof 5 dev speakers are halved by speaker (SHA-256 order) into `dev` and `lock`.
So no speaker, target or clip crosses a split. Attacks in train (A01-A08) and dev (A09-A16) differ by design of the corpus.

Validator rules (each has a unit test on a bad fixture): SCHEMA, BAD_VALUE, PATH_NOT_RELATIVE, DUPLICATE_PATH, DUPLICATE_TRIAL_ID,
MISSING_FILE, CORRUPT_FILE, HASH_MISMATCH, WRONG_SAMPLE_RATE, SPEAKER_OVERLAP, GROUP_OVERLAP, TARGET_OVERLAP,
DUPLICATE_AUDIO_ACROSS_SPLITS, LABEL_CONFLICT, TOO_SHORT_ELIGIBLE (below 1,360 samples), WRONG_TOO_SHORT_EXCLUSION,
SILENT_ELIGIBLE, EXCLUSION_INCONSISTENT, LABEL_IMBALANCE (bona fide share per split outside 5-60%), LOCK_FLOOR
(500 clean bona fide, and at least one attack with 50 spoof clips and 20 groups in `lock`).

Limits: eligibility constants are copied from paired protocol v1 (draft PR #40). The `lock` split holds clips only;
the five codec conditions are made at scoring time. The 5-60% balance range is my reading of "the spec", which gives no number.
