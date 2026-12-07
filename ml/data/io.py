"""Reading the dataset CSVs and 16-bit PCM WAV files."""

import csv
import wave
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE


def read_csv(path: Path) -> list[dict[str, str]]:
    # The upstream files pad values with a space after each comma, and a few
    # speaker names carry bytes that are not valid UTF-8.
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f, skipinitialspace=True)]


def read_episodes(path: Path) -> list[dict[str, str]]:
    """SEP-28k_episodes.csv has no header: name, (unused slug), url, show, episode id."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        rows = csv.reader(f, skipinitialspace=True)
        return [{"url": r[2].strip(), "show": r[3].strip(), "ep_id": r[4].strip()} for r in rows if r]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def episode_wav(wav_dir: Path, show: str, ep_id: str) -> Path:
    return wav_dir / show / f"{int(ep_id)}.wav"


def clip_wav(clip_dir: Path, show: str, ep_id: str, clip_id: str) -> Path:
    # Same naming as Apple's extract_clips.py, so clips can be compared with other work.
    return clip_dir / show / f"{show}_{int(ep_id)}_{int(clip_id)}.wav"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.astype(np.int16).tobytes())


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()
