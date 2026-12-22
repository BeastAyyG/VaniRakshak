"""Fixed facts about the source and the no-overlap rules. Everything is checkable.

Sources of the facts (fetched live on 2026-12-22):
  - ASVspoof 5 paper, arXiv 2502.08857v4: source speech is MLS English, itself from LibriVox;
    attack table 2 (A01-A32).
  - ASVspoof 2019 paper, arXiv 1911.01601: LA attack table 1 (A01-A19).
  - Edinburgh DataShare item 10283/3336: ASVspoof 2019 database, Open Data Commons Attribution.
"""

from __future__ import annotations

SOURCE = {
    "name": "asvspoof2019-la",
    "title": "ASVspoof 2019 database, logical access (LA)",
    "doi": "10.7488/ds/2555",
    "url": "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content",
    "zip_bytes": 7640952520,
    "zip_md5_published": "30c98f11d8b2bc21f2c257bfd78bb5c5",
    "licence": "ODC-By-1.0",
    "corpus_of_origin": "VCTK",
    "recorded_by": "CSTR, University of Edinburgh",
}

# Corpus of origin must not be one of these (ASVspoof 5 draws on MLS English = LibriVox audiobooks).
BANNED_CORPORA = frozenset({
    "mls", "librivox", "librispeech", "libritts", "librilight", "ljspeech", "m-ailabs", "librimix",
})
ALLOWED_LICENCES = frozenset({"ODC-By-1.0", "CC-BY-4.0", "CC0-1.0", "MIT"})

# Architecture families named in the ASVspoof 5 attack table (acoustic models, VC models, vocoders).
ASV5_FAMILIES = frozenset({
    "glow-tts", "grad-tts", "fastpitch", "vits", "toucantts", "tacotron2", "unit-selection-concat",
    "stargan-zsvc", "yourtts", "cyclegan-wavenet", "ppg-vc", "wav2vec-f0-vc", "zmm-tts", "diffvc",
    "xtts", "marytts",
    "hifigan", "wavegrad", "waveglow", "wavenet", "bigvgan",
})

# attack id -> (pool, family key, components)
# Family key names the whole system. Components are the parts named in the 2019 paper's Table 1.
ATTACKS = {
    "A07": ("confirm", "world-gan-postfilter", ("rnn-acoustic", "world", "gan-postfilter")),
    "A08": ("confirm", "neural-source-filter", ("hmm-duration", "ar-rnn", "neural-source-filter")),
    "A09": ("confirm", "vocaine", ("rnn-acoustic", "vocaine")),
    "A13": ("confirm", "moment-matching-vc", ("world", "moment-matching", "waveform-filtering")),
    "A14": ("confirm", "asr-rnn-straight-vc", ("asr-ppg", "rnn", "straight")),
    "A17": ("confirm", "vae-vc-filtering", ("world", "vae", "waveform-filtering")),
    "A18": ("confirm", "ivector-plda-vc", ("ivector-plda", "mfcc-vocoder")),
    "A02": ("calibration", "hmm-ar-rnn-world", ("hmm-duration", "ar-rnn", "vae", "world")),
    "A03": ("calibration", "ff-world", ("feed-forward", "world")),
    "A05": ("calibration", "vae-vc-world", ("world", "vae")),
    "A06": ("calibration", "gmm-ubm-vc", ("gmm-ubm", "spectral-filtering-ola")),
}

# Left out on purpose, with the reason. Not in the set.
EXCLUDED_ATTACKS = {
    "A01": "WaveNet vocoder (ASVspoof 5 A15 uses WaveNet)",
    "A04": "waveform concatenation (ASVspoof 5 A12 and A19)",
    "A10": "attention plus autoregressive RNN, Tacotron-like (ASVspoof 5 A11 is Tacotron2)",
    "A11": "same Tacotron-like front end as A10",
    "A12": "WaveNet vocoder",
    "A15": "WaveNet vocoder",
    "A16": "same algorithm as A04, waveform concatenation",
    "A19": "same algorithm as A06; kept out so the sealed pool holds only systems unseen in LA train",
}

POOL_SPLITS = {"confirm": "eval", "calibration": "dev"}  # 2019 LA partition feeding each pool
BONA_PER_POOL = {"confirm": 3200, "calibration": 0}      # 0 means every available bona fide clip
SPOOF_PER_ATTACK = 500

MIN_CONFIRM_GENUINE = 3000
MIN_SPOOF_PER_FAMILY = 300
MIN_SAMPLES = 1360  # same floor the ASVspoof 5 rebuild used (too_short_for_head)
SAMPLE_RATE = 16000
CONDITIONS = ("clean", "g711u", "g711a", "amrnb_12k2", "amrwb_12k65")
SEED = "fresh-eval-v1"

MANIFEST_COLUMNS = (
    "path", "sha256", "pcm_sha256", "pool", "source", "corpus", "licence", "speaker_id",
    "utterance_id", "label", "attack_id", "attack_family", "n_samples", "sample_rate", "duration_s",
)
