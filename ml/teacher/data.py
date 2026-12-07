"""Labelled 3-second clips from a manifest, as float waveforms for wav2vec 2.0."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.config import EVENT_COLUMNS, SAMPLE_RATE
from data.io import read_wav

LABELS = list(EVENT_COLUMNS.values())
CLIP_SAMPLES = 3 * SAMPLE_RATE


def load_clip(path: Path) -> np.ndarray:
    """Float samples in [-1, 1], exactly 3 s long."""
    audio = read_wav(path).astype(np.float32) / 32768
    # A few clips run a little short or long of 3 s; pad the end with silence or cut it.
    return np.pad(audio[:CLIP_SAMPLES], (0, max(0, CLIP_SAMPLES - len(audio))))


class ClipDataset(Dataset):
    def __init__(self, manifest: Path, clips_dir: Path, limit: int | None = None):
        with open(manifest, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))[:limit]
        self.clips_dir = Path(clips_dir)

    def __len__(self) -> int:
        return len(self.rows)

    def labels(self) -> torch.Tensor:
        return torch.tensor([[float(r[k]) for k in LABELS] for r in self.rows])

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[i]
        audio = load_clip(self.clips_dir / row["path"])
        return torch.from_numpy(audio), torch.tensor([float(row[k]) for k in LABELS])
