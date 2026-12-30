<div align="center">

# VaniRakshak

Research project: detect AI voice-clone fraud on live calls.

![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)
![Python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Android](https://img.shields.io/badge/android-Kotlin-3DDC84?style=flat-square&logo=android&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-orange?style=flat-square)

<br>

<img alt="VaniRakshak logo: a microphone inside a shield" src="assets/logo_transparent.png" width="160">

</div>

## About

Voice cloning makes phone fraud easier. VaniRakshak is a research prototype that scores
call audio for synthetic speech, checks it against an enrolled voice, and grades each
call `ALLOW`, `CHALLENGE` or `BLOCK`. It is not a finished product and has not been
independently validated.

## Features

- **Streaming and one-shot scoring** over WebSocket and REST (FastAPI backend in `vanirakshak-backend/`).
- **Risk tiers** `ALLOW`, `CHALLENGE`, `BLOCK`, with a challenge engine for borderline calls.
- **Speaker check** against an enrolled voice.
- **Hash-chained audit log**, designed so audio is analysed in memory and not kept.
- **Web console** (Next.js, `frontend/`) and an **Android call guard** (Kotlin, `vanirakshak-android/`).
- **Detectors default to deterministic stubs**, so the pipeline runs on a laptop with no GPU or model download. Stub scores are not real detection. Real backends are opt-in, see [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Quick start

Needs Python 3.11+ and Node.js 20+.

```bash
git clone https://github.com/BeastAyyG/VaniRakshak.git
cd VaniRakshak/vanirakshak-backend
pip install -r requirements.txt
python run.py demo      # offline demo, no server needed
python run.py serve     # API on http://localhost:8000
```

In a second terminal, check the server:

```bash
curl http://localhost:8000/api/v1/health
```

Web console build and lint:

```bash
cd frontend
npm ci
npm run lint
npm run build
```

To run the console and backend together, see [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Usage

From the repo root, run the contract and integration check (25 checks) and the docs check:

```bash
python scripts/integration_check.py
python scripts/check_docs.py
```

Backend tests (stub detectors):

```bash
export PYTHONPATH=vanirakshak-backend:.
pip install pytest
pytest vanirakshak-backend/tests/
```

## Results so far

All numbers come from the repo's own reports.

- Codec augmentation (G.711, AMR-NB, AMR-WB at p=0.2) cut the worst narrowband miss rate from about 59% to about 20% in the confirmatory retrain. It also raised clean false rejects past the preregistered guard on one of two seeds, so the preregistered verdict is **HARMS**. See [`docs/17-confirmatory-codec-retrain-results.md`](docs/17-confirmatory-codec-retrain-results.md).
- The recommended deployment rule is recalibrating the threshold, not retraining. See [`docs/19-post16-recalibration-and-alternatives.md`](docs/19-post16-recalibration-and-alternatives.md).
- A two-emulator WebRTC call run produced 95 live verdict frames over 75 s. See [`docs/voip/phase3-phase4.md`](docs/voip/phase3-phase4.md).
- Not yet done: evaluation on real phone audio and a run on physical phones.

## How it works

```mermaid
flowchart LR
  A[Call audio] --> B[Detectors: synthetic speech and speaker check]
  B --> C[Risk fusion]
  C --> D{Tier}
  D -->|low| E[ALLOW]
  D -->|borderline| F[CHALLENGE]
  D -->|high| G[BLOCK]
```

Design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Project structure

| Path | Contents |
|---|---|
| `vanirakshak-backend/` | FastAPI service, risk fusion, challenge engine, audit chain |
| `frontend/` | Next.js web console |
| `vanirakshak-android/` | Android call guard (Kotlin) |
| `voip-signaling/`, `voip-turn/` | Signaling server and TURN helper for in-app calls |
| `voip-sip-screening/` | Phone-network call screening server (early skeleton) |
| `ml/`, `scripts/`, `benchmarks/` | Training, evaluation and benchmark code |
| `docs/` | Plans, preregistrations, results, protocol and runbook |

## Roadmap

- [x] Backend with stub detectors, risk tiers and audit chain
- [x] Web console and Android call guard
- [x] In-app WebRTC calls with live verdicts (emulator-verified)
- [ ] Phone-network call screening (skeleton only, planned)
- [ ] Evaluation on real phone audio (planned)

Several open pull requests carry unmerged work on evaluation, the Android app and the protocol.

## Contributing

Issues and pull requests are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first.

## License

Apache-2.0, see [`LICENSE`](LICENSE).