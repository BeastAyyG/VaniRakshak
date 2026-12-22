# Fresh evaluation set

A new test set for models trained on ASVspoof 5. It is built from ASVspoof 2019 LA (VCTK speakers),
which shares no source corpus, speaker or attack system with ASVspoof 5. This PR holds the builder,
the validator, the tests, the licence table and aggregate counts. It holds no audio, no per-clip
manifest, no labels per file and no per-file hashes. Nothing in this PR scores audio.

## Why this source

ASVspoof 5 speech comes from Multilingual LibriSpeech English, which is LibriVox audiobooks
(arXiv 2502.08857, section 2). Sets built on LibriVox are out: LibriSpeech, LibriTTS, MLS, LJSpeech.
ASVspoof 2019 LA bona fide speech is VCTK, recorded at CSTR Edinburgh.

## Licence table

| Set | Licence | Used | Reason |
|---|---|---|---|
| ASVspoof 2019 LA (Edinburgh DataShare 10283/3336) | Open Data Commons Attribution 1.0 (commercial use allowed) | yes | open, no sign-in, range requests work |
| VCTK 0.92 (10283/3443) | CC BY 4.0 | no | bona fide only; already inside 2019 LA |
| ASVspoof 2015 / SAS (10283/853) | CC BY 4.0 (readme: free for commercial and non-commercial use) | no | 24 GB sequential gzip, about 2 MB/s from this host |
| WaveFake (Zenodo 5642694) | CC BY-SA 4.0 | no | bona fide halves are LJSpeech (LibriVox) and JSUT |
| JSUT | research use only, no redistribution | no | not an open licence |
| LibriSpeech, LibriTTS, MLS (OpenSLR 12, 60, 94) | CC BY 4.0 | no | LibriVox source, rule a |
| LJ Speech | public domain | no | recorded by LibriVox, rule a |
| MLAAD (Hugging Face) | CC BY-NC 4.0, gated | no | non-commercial, sign-in |
| In-the-Wild (Hugging Face) | CC BY-NC 4.0 | no | non-commercial |
| Codecfake (Zenodo) | CC BY-NC-ND 4.0 | no | non-commercial, no derivatives |

## Pools

| Pool | 2019 LA partition | Attacks kept | Use |
|---|---|---|---|
| confirm (sealed) | eval | A07, A08, A09, A13, A14, A17, A18 | one-shot test |
| calibration | dev | A02, A03, A05, A06 | may set cutoffs |

Left out on purpose: A01, A12, A15 (WaveNet vocoder), A04, A16 (waveform concatenation),
A10, A11 (Tacotron-like), A19 (same algorithm as A06). Reasons are in `ml/fresh_eval/spec.py`.

## Codec conditions

clean, G.711 mu-law, G.711 A-law, AMR-NB 12.2k, AMR-WB 12.65k. They are made on the fly by
`ml/fresh_eval/codecs.py`, which copies `aligned_pcm` from the full-1222 run and calls
`ml.real_codecs.apply_real_codec`. Hashes of the pinned files are in that module.

## Use

```
python -m ml.fresh_eval.build select|fetch|provenance|seal --out PRIVATE_DIR
python -m ml.fresh_eval.asv5_index --manifest M --raw-root R --out INDEX
python -m ml.fresh_eval.validate --root PRIVATE_DIR --asv5-index INDEX --full
python -m pytest tests/fresh_eval -q
```

## Aggregate counts (built 2026-12-22)

| pool | attack | family | clips |
|---|---|---|---|
| calibration | A02 | hmm-ar-rnn-world | 500 |
| calibration | A03 | ff-world | 500 |
| calibration | A05 | vae-vc-world | 500 |
| calibration | A06 | gmm-ubm-vc | 500 |
| calibration | genuine | - | 2548 |
| confirm | A07 | world-gan-postfilter | 500 |
| confirm | A08 | neural-source-filter | 500 |
| confirm | A09 | vocaine | 500 |
| confirm | A13 | moment-matching-vc | 500 |
| confirm | A14 | asr-rnn-straight-vc | 500 |
| confirm | A17 | vae-vc-filtering | 500 |
| confirm | A18 | ivector-plda-vc | 500 |
| confirm | genuine | - | 3200 |

confirm: 67 speakers, 6.04 h. calibration: 20 speakers, 4.54 h. Every clip is 16 kHz mono. Conditions are made at scoring time.

## Seal (commitment)

- manifest SHA-256: `cabab8df4f11bdd9b1aa7db06e2a19fa6398847a8324329567107e61a72899fd`
- audio tree SHA-256 (sorted relative path, NUL, file SHA-256 per line): `82f5e1d1979532a8f5c3873d9eaaf6d4cb7d2f174b61d1a4b802072c2f763dca`
- 11,248 files

## What this set cannot answer

- Modern neural TTS or zero-shot cloning: the kept attacks are vocoder-era systems.
- Speaker diversity beyond VCTK; accents are British and similar.
- Both pools share the VCTK corpus. They differ by speaker, partition and attack system, not by corpus.
- Clip-level text overlap with ASVspoof 5 is unverified.

