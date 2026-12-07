"""Run a trained teacher over a split and save its raw logits for distillation.

Rows come out in manifest order, the same order as the student's feature
cache, so row i of the logits belongs to row i of the features.

  python -m teacher.export --weights .data/runs/teacher/best.pt --split train \
      --out .data/runs/teacher/train_logits.npy
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.config import CLIP_DIR, MANIFEST_DIR
from .data import ClipDataset
from .model import Teacher


def export_logits(model: Teacher, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    logits = []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for wave, _ in loader:
            logits.append(model(wave.to(device)).float().cpu().numpy())
    return np.concatenate(logits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "dev"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips", type=Path, default=CLIP_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Teacher.pretrained()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    dataset = ClipDataset(args.manifests / f"manifest_{args.split}.csv", args.clips)
    loader = DataLoader(dataset, args.batch, shuffle=False)
    logits = export_logits(model.to(device), loader, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, logits)
    print(f"{len(logits)} rows of logits written to {args.out}")


if __name__ == "__main__":
    main()
