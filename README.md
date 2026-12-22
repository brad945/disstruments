# Disstruments (in progress)

A passion project and audio-research project of mine. Give it a song and it gives back
stems and an instrument breakdown, with key, BPM and loudness, in a dark DAW-style report.
The focus is **fine-grained instrument identification**: not just "keys" or "guitar", but
Rhodes vs Wurlitzer, nylon vs steel-string, clean vs distorted, 808 vs acoustic kit.

The instrument model is my own: a 1.2M-parameter CNN on log-mel spectrograms, trained from
scratch on synthetic renders only. On real music (OpenMIC) it ties MERT-95M, a music
foundation model about 80x its size, when both are trained on the same synthetic data
(0.785 vs 0.774 mean AP; 95% CI of the difference [-0.009, +0.027]). The tie holds across
3 training seeds, and also when both models train on real human-labelled music instead.

Later I want to turn this into **Instrumake**: software that turns the aforementioned breakdown into a
starting point in a DAW (matching instruments, key, tempo), so you can build on any song at
any point and improvise on it. That comes from my own background of years of music production and
composition and well over a decade of performance/playing piano, violin, and guitar. 

## How it works

1. **Transcode** the upload (ffmpeg) and catch duplicates.
2. **Split stems** with Demucs (vocals, drums, bass, other). Off-the-shelf, not my work.
3. **Which instruments are there?** PANNs on the mix and on each stem, with per-class Platt
   calibration I fit on real data. A stem only vouches for its own instrument.
4. **Which kind?** My CNN, on the full mix, names one subtype per instrument, and only
   when the top subtype clearly beats the runner-up. Otherwise it says "subtype uncertain".
5. **Key / BPM / LUFS** with classic signal processing (librosa, Krumhansl-Schmuckler,
   pyloudnorm).

Confidence is shown honestly: below 0.30 is hidden, 0.30-0.60 shows "?".

## Metrics at a glance

Mean average precision (AP: 1.0 = perfect, higher is better) on **MoisesDB**, 240 real,
professionally recorded songs that no model trains on (720 ten-second clips). Coarse = guitar,
bass, piano, organ, synth, drums. Subtypes = clean / distorted electric guitar, upright bass,
acoustic piano, synth pad, synth lead, acoustic kit.

| # | date | what changed | coarse (6) | subtypes (7) |
|---|---|---|---|---|
| 1 | 2026-10-09 | First model (M3): synthetic MIDI renders only | 0.660 | 0.457 |
| 2 | 2026-10-12 | Added real one-note recordings to the training data (NSynth, Iowa) | 0.668 | 0.468 |
| 3 | 2026-10-12 | First version served in the app (M5) | 0.674 | 0.461 |
| 4 | 2026-10-13 | **+ ±12 dB gain augmentation. Served now.** | **0.703** | **0.566** |
| 5 | 2026-12-22 | Licence-clean data + distillation fine-tune on real coarse labels (staged, not served: see below) | 0.689 | 0.517 |

Reference: MERT-95M, a published music foundation model ~80× larger, trained on the same
synthetic data (3 seeds): coarse 0.670, subtypes 0.485.

Side branch: a licence-clean version of #4 (owned or commercially licensed data only, for a
future commercial release) scores 0.674 / 0.539.

On my own hand-labelled golden set (25 full songs, labels frozen before scoring), the served
model scores 0.693 on fine-grained nodes, where random guessing scores 0.478.

Row 5 is the model a commercial release would ship: trained only on owned MIDI and commercially
licensed samples, then fine-tuned on real coarse labels with distillation so it keeps its
subtypes. It detects 20 coarse classes instead of 9 (0.725 vs 0.303 AP on the 11 the synthetic
model never saw) at a cost of 0.05 on subtypes against row 4, so row 4 stays served for now.

What a user actually sees is narrower than mAP: given a guitar is present, the served model picks
clean vs distorted correctly 83% of the time on MoisesDB (guessing the commoner one: 55%). For
keys (piano / pad / lead) it is 74% against a 67% guess. Subtype names are shown as hints with a
"?" when unsure, and that is the honest level of the feature today.

## What the research found so far

- **Synthetic training holds up on independent music.** In a pre-registered experiment
  (3 seeds), training on real human-labelled OpenMIC beats synthetic training on OpenMIC's own
  test set (+0.12 AP), but on MoisesDB the two tie, for both my CNN and MERT. The OpenMIC gap
  is home-field advantage. My CNN also ties MERT when both train on real labels.
  Fine-tuning on coarse real labels ("piano") erases subtype skill ("Rhodes"), so the served
  model stays trained on synthetic data.
- **Forgetting can be switched off, and the obvious proxy for it lies.** A four-phase
  pre-registered plan (fine-tune recipe, anchors, width, final one-time scoring) found that
  gated distillation from the synthetic model (keep the teacher's subtype predictions on the
  real clips, weight 0.3) returns real-music subtype AP to the synthetic-only level (0.46
  vs 0.34 after a plain fine-tune, paired CI excludes 0) while matching the plain fine-tune
  on the real coarse classes. Head-first warm-up (LP-FT) and doubling the width both looked
  like retention on the synthetic validation set and bought almost nothing on real music;
  only a real held-out set tells the two apart. Width (4x the parameters) earned nothing on
  any real-music metric.
- **The closing run confirmed it on licence-clean data (3 seeds)** and produced the staged
  model in row 5. Research on this line stopped here by decision: the remaining gap is
  real recordings labelled at the subtype level, not architecture or parameters.
- **Volume doesn't help; diversity does.** 10x more synthetic data left real-music scores
  flat (0.784 -> 0.785) while synthetic validation kept rising. Adding real one-note
  recordings (NSynth, Iowa) nearly doubled AP on unseen nylon/steel guitar.
- **A loudness shortcut.** Loudness-normalised renders taught the model "louder = present".
  I measured it on real multitracks (MoisesDB) and fixed it with +/-12 dB gain augmentation:
  leaf mAP 0.41 -> 0.49.
- **What licence-clean data costs.** Training only on owned or commercially licensed
  material costs about 0.02 mAP on real music (0.490 -> 0.471).
- **Calibration has to be fit on real data.** Temperature fit on synthetic data is useless
  on real music. Fit on real held-out clips, it partly transfers to full songs (voice ECE
  0.56 -> 0.11), and some apparent calibration failures turned out to be ranking failures.
- **Evaluation discipline.** Artist-disjoint splits, paired bootstrap CIs, hand-labelled
  "golden" sets of full songs (labels frozen before scoring), and adoption rules written
  before each run. One of them rejected my own v8 model.

Details: `docs/debriefs/` (m1-m5, golden, v8, triangle-plan, anchor-plan), `ML_ENGINEERING.md`,
`docs/research/literature-check.md`.

## Quick start (Mac, Apple Silicon)

```bash
brew install ffmpeg            # if you don't have it
make setup                     # python venv + npm install
make setup-ml                  # torch/demucs/panns/librosa (~several GB, one-time)
make api                       # backend :8642  (terminal 1)
make web                       # frontend :3642 (terminal 2)
```

Ports live in the Makefile (`API_PORT`/`WEB_PORT`, default 8642/3642).

Open http://localhost:3642, drop in an mp3/wav/flac you own, watch the stages stream,
click through to the report.

No models yet? `make api-fake` runs the entire app with deterministic fake ML —
useful for UI work and exactly what the test suite uses.

`make setup-ml` also fetches and sha256-verifies the PANNs checkpoints (2 × 327 MB) via
`backend/scripts/fetch_weights.sh`; Demucs `htdemucs` weights (84 MB) download on first
run. Measured on an M5 (2026-09-27): a 133 s song takes ~20 s end-to-end, of which
separation is ~11 s on MPS (`docs/debriefs/phase-1.md`).

## Features (PRD F-numbers)

- Upload + validation + dedup (F1-F4), job queue with live SSE progress (F22)
- 4-stem Demucs separation with synced solo/mute stem mixer + downloads (F6, F16, F17)
- Instrument tagging with calibrated confidence + when-it-plays lanes (F7, F15)
- Fine-grained subtypes from my own model, served via ONNX (F29, F30, F33)
- Key / BPM / LUFS (F8), waveform, provenance panel (F13)
- Rate limiting fully implemented but dormant (F23): flip `DISS_RATE_LIMITING_ENABLED=1`
- Cost ledger always on (F24)

My instrument model isn't in the repo (it was trained on research-only data). With local
renders, `make leaf-model` exports it to `~/.disstruments/models/leaf`; without it the app
runs PANNs-only. Eval harness: `cd backend && .venv/bin/python -m disstruments.ml.eval --help`.

Deferred: structure (F9), chords (F10), MIDI export (F11), genre profiles (F19).

## Layout

```
backend/disstruments/
  config.py        all limits/config (DISS_* env vars)
  db.py            SQLAlchemy models (SQLite now, Postgres-shaped)
  storage.py       Storage interface (local FS now, S3 later)
  jobqueue.py      queue interface + admission control (Celery later)
  ratelimit.py     token buckets + headers (dormant locally)
  main.py          FastAPI routes (/api/v1)
  pipeline/        transcode → separation → tagging → attributes → runner
  pipeline/leaf_tagging.py   my instrument model (ONNX) + subtype rule
  ml/              taxonomy, dataset loaders, synth renders, models, eval harness, golden sets
frontend/app/      Next.js: upload+library page, /songs/[id] report
```

## Tests

```bash
make test
```

Runs fake-ML end-to-end (upload→report→stems→dedup), rate-limit contract with limits
**on**, and admission checks — per the PRD rule that dormant code is still tested code.

## Legal defaults baked in

Stems are only served to the uploader; canonical processing copies are deleted after
each job; nothing is ever trained on uploads. See PRD §9 before any public deployment.
