"""Compute log-mel features for every clip in a split once, so training doesn't redo it.

Writes .data/features/<split>.npy as float16, one (64, 300) block per
manifest row in manifest order. float16 halves the size (about 0.85 GB for
all three splits) and log-mel values sit well inside its range.

  python -m student.cache
"""

import argparse
from pathlib import Path

import numpy as np

from data.config import CLIP_DIR, DATA_ROOT, MANIFEST_DIR, SPLITS
from data.io import read_csv
from teacher.data import CLIP_SAMPLES, load_clip

from .features import HOP, N_MELS, log_mel

FEATURE_DIR = DATA_ROOT / "features"
FRAMES = CLIP_SAMPLES // HOP


def build(manifest: Path, clips_dir: Path, out: Path) -> None:
    rows = read_csv(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(len(rows), N_MELS, FRAMES))
    for i, row in enumerate(rows):
        feats[i] = log_mel(load_clip(clips_dir / row["path"]))
    feats.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, default=CLIP_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--out", type=Path, default=FEATURE_DIR)
    args = ap.parse_args()
    for split in SPLITS:
        build(args.manifests / f"manifest_{split}.csv", args.clips, args.out / f"{split}.npy")
        print(f"{split} done", flush=True)


if __name__ == "__main__":
    main()
