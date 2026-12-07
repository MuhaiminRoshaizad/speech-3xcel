# Speech3xcel

A free Android app for adults who stutter. It guides daily prolonged-speech practice, runs simulated speaking situations, keeps a ladder of real-life situations to work through, and measures speaking rate and stuttering moments as you practise. I stutter, and I couldn't find a practice app that was free, kept my recordings on my phone and said how accurate its numbers were, so I'm building one.

Everything runs on the phone. The app needs no account and makes no network calls, and recordings are deleted after a retention period you choose, with only the measurements kept.

> Speech3xcel is a practice and self-monitoring tool. It doesn't diagnose or treat stuttering. If you stutter and want support, please talk to a qualified speech-language pathologist.

## What it does

- **Weekly check-ins** record a reading passage, a one-minute monologue and a timed answer, then ask you to rate your own severity. Each task gets an estimated %SS (percentage of syllables stuttered) and speaking rate.
- **Practice** starts with short lessons on prolonged speech, then moves to timed attempts with a pacing guide. After each attempt you see the measured rate and any detected events, and you rate severity and naturalness yourself. Those ratings decide when you move up a step. The model's numbers sit next to them and never change your step.
- **Speaking scenarios** cover ordering at a counter, a meeting introduction, a project update, a short presentation, a job interview and a phone booking. Each has three difficulty levels, a spoken partner and room sound.
- **The situation ladder** ranks real situations from easy to hard, with anxiety ratings before and after each one, based on CBT exposure.
- **Progress** charts everything over time, shows %SS separately for reading, solo talking, scenarios and real situations, and exports a PDF or CSV you can bring to a clinician.

## Status

Started December 2026, on a 20-week plan.

| Phase | Work | Status |
|---|---|---|
| 0 | Repository setup | Done |
| 1 | SEP-28k download and speaker-independent splits | In progress |
| 2 | Speaking rate estimator | Not started |
| 3 | wav2vec 2.0 teacher model | Not started |
| 4 | Distilled student model and int8 LiteRT export | Not started |
| 5 | Flutter app skeleton | Not started |
| 6 | Kotlin audio plugin and parity tests | Not started |
| 7 | App features | Not started |
| 8 | Evaluation tooling | Not started |

## Documentation

| File | What it covers |
|---|---|
| [docs/CHANGES.md](docs/CHANGES.md) | Where the build differs from the specification, and why |
| [docs/model_card.md](docs/model_card.md) | What the detection model is for, what it's trained on, and its limits |
| [ml/data/README.md](ml/data/README.md) | How the training data is downloaded, checked and split |

## Getting started

The app needs Flutter 3.x and runs on Android 10 or later.

```bash
flutter pub get
flutter run
```

The ML code needs Python 3.11+ and ffmpeg on your PATH.

```bash
cd ml
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Before committing: `flutter analyze` and `flutter test` at the root, and `pytest` in `ml/`.

## Data and licence

The detection model is trained on [SEP-28k](https://github.com/apple/ml-stuttering-events-dataset) (Lea et al., 2021) using the speaker-independent SEP-28k-E split from [Bayerl et al. (2022)](https://github.com/th-nuernberg/ml-stuttering-events-dataset-extended). SEP-28k is licensed under CC BY-NC 4.0, so the trained model, and any build of this app that includes it, can only be used for non-commercial purposes. The podcast audio stays under its owners' copyright. This repository holds no dataset audio, recordings or large model weights.

Thanks to the podcast hosts and guests whose conversations make up SEP-28k.
