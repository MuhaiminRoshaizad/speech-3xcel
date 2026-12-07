"""Fine-tune the wav2vec 2.0 teacher on the SEP-28k-E train split (Table 3.14).

Trains for up to 20 epochs and keeps the checkpoint with the best dev macro
F1, stopping early after PATIENCE epochs without improvement. Writes to
--out: best.pt (weights), history.csv (one row per epoch) and
dev_probs.npy with dev_labels.npy, which the per-type thresholds are tuned on
later. The test split is never read here.

Local smoke test on a CPU, a few clips only:
  python -m teacher.train --limit 16 --epochs 1 --batch 4 --out .data/runs/smoke
On Kaggle, point it at the uploaded dataset:
  python -m teacher.train --clips /kaggle/input/<dataset>/clips \
      --manifests /kaggle/input/<dataset>/manifests --out /kaggle/working/teacher
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from data.config import CLIP_DIR, MANIFEST_DIR
from .data import LABELS, ClipDataset
from .model import Teacher

ENCODER_LR = 3e-5
HEAD_LR = 1e-3
PATIENCE = 3


def pos_weight(labels: torch.Tensor) -> torch.Tensor:
    """Negatives over positives per type, so rare events weigh as much as common ones."""
    positives = labels.sum(dim=0)
    return (len(labels) - positives) / positives.clamp(min=1)


def macro_f1(truth: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> float:
    """Mean of the per-type F1 scores. A fixed 0.5 cut is only for picking the checkpoint."""
    per_type = f1_score(truth, probs >= threshold, average=None, zero_division=0)
    return float(np.mean(per_type))


def predict(model: Teacher, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, truth = [], []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for wave, y in loader:
            probs.append(torch.sigmoid(model(wave.to(device)).float()).cpu().numpy())
            truth.append(y.numpy())
    return np.concatenate(truth), np.concatenate(probs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, default=CLIP_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N clips of each split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train = ClipDataset(args.manifests / "manifest_train.csv", args.clips, args.limit)
    dev = ClipDataset(args.manifests / "manifest_dev.csv", args.clips, args.limit)
    train_loader = DataLoader(train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    dev_loader = DataLoader(dev, args.batch, num_workers=args.workers)
    print(f"{device}: {len(train)} train clips, {len(dev)} dev clips")

    model = Teacher.pretrained().to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight(train.labels()).to(device))
    head = list(model.head.parameters()) + [model.layer_logits]
    opt = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": ENCODER_LR},
        {"params": head, "lr": HEAD_LR},
    ])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, stale, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for wave, y in train_loader:
            opt.zero_grad()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(wave.to(device)).float(), y.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()

        truth, probs = predict(model, dev_loader, device)
        f1 = macro_f1(truth, probs)
        per_type = f1_score(truth, probs >= 0.5, average=None, zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / max(1, len(train_loader)), "dev_macro_f1": f1,
                        **{f"dev_f1_{k}": round(float(v), 4) for k, v in zip(LABELS, per_type)},
                        "minutes": round((time.time() - start) / 60, 1)})
        print(history[-1], flush=True)

        if f1 > best:
            best, stale = f1, 0
            torch.save(model.state_dict(), args.out / "best.pt")
            np.save(args.out / "dev_probs.npy", probs)
            np.save(args.out / "dev_labels.npy", truth)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"No dev improvement for {PATIENCE} epochs, stopping.")
                break

    with open(args.out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best dev macro F1 {best:.3f}; weights in {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
