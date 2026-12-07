"""Train the student CNN on cached log-mel features (3.5.11, Table 3.15).

Without --teacher-logits it learns from the labels alone, which is the
"labels only" row of Table 3.16. With them it also matches the teacher's
softened outputs:

  L = alpha * BCE(y, s) + (1 - alpha) * T^2 * BCE(sigmoid(t / T), sigmoid(s / T))

where s and t are the student and teacher logits. The label term carries the
same class weights as the teacher's loss.

Keeps the checkpoint with the best dev macro F1 and writes best.pt,
history.csv, dev_probs.npy and dev_labels.npy to --out. The test split is
never read. Build the feature cache first with `python -m student.cache`.

  python -m student.train --out .data/runs/student_labels
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.training import macro_f1, per_type_f1, pos_weight
from data.config import MANIFEST_DIR
from teacher.data import LABELS

from .cache import FEATURE_DIR
from .model import Student

LR = 1e-3
PATIENCE = 5
FREQ_MASKS, MAX_FREQ_MASK = 2, 8  # SpecAugment, in mel bands
TIME_MASKS, MAX_TIME_MASK = 2, 20  # in 10 ms frames


def spec_augment(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blank a few random bands and stretches of time with the clip's mean level."""
    mel = mel.copy()
    fill = mel.mean()
    for _ in range(FREQ_MASKS):
        width = rng.integers(0, MAX_FREQ_MASK + 1)
        start = rng.integers(0, mel.shape[0] - width + 1)
        mel[start:start + width] = fill
    for _ in range(TIME_MASKS):
        width = rng.integers(0, MAX_TIME_MASK + 1)
        start = rng.integers(0, mel.shape[1] - width + 1)
        mel[:, start:start + width] = fill
    return mel


class FeatureDataset(Dataset):
    def __init__(self, features: Path, manifest: Path, teacher_logits: Path | None = None,
                 augment: bool = False, seed: int = 0):
        self.features = np.load(features, mmap_mode="r")
        with open(manifest, newline="", encoding="utf-8") as f:
            self.labels = np.array([[float(r[k]) for k in LABELS] for r in csv.DictReader(f)], dtype=np.float32)
        if len(self.labels) != len(self.features):
            raise ValueError(f"{manifest} has {len(self.labels)} rows but {features} has {len(self.features)}")
        self.teacher = np.load(teacher_logits).astype(np.float32) if teacher_logits else None
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        mel = self.features[i].astype(np.float32)
        if self.augment:
            mel = spec_augment(mel, self.rng)
        teacher = self.teacher[i] if self.teacher is not None else np.full(len(LABELS), np.nan, np.float32)
        return torch.from_numpy(mel), torch.from_numpy(self.labels[i]), torch.from_numpy(teacher)


def distillation_loss(student: torch.Tensor, labels: torch.Tensor, teacher: torch.Tensor | None,
                      weights: torch.Tensor, alpha: float, temperature: float) -> torch.Tensor:
    hard = F.binary_cross_entropy_with_logits(student, labels, pos_weight=weights)
    if teacher is None:
        return hard
    soft = F.binary_cross_entropy_with_logits(student / temperature, torch.sigmoid(teacher / temperature))
    return alpha * hard + (1 - alpha) * temperature ** 2 * soft


def predict(model: Student, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, truth = [], []
    with torch.no_grad():
        for mel, y, _ in loader:
            probs.append(torch.sigmoid(model(mel)).numpy())
            truth.append(y.numpy())
    return np.concatenate(truth), np.concatenate(probs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=FEATURE_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--teacher-logits", type=Path, default=None, help="teacher logits for the train split, .npy")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    train = FeatureDataset(args.features / "train.npy", args.manifests / "manifest_train.csv",
                           args.teacher_logits, augment=True, seed=args.seed)
    dev = FeatureDataset(args.features / "dev.npy", args.manifests / "manifest_dev.csv")
    train_loader = DataLoader(train, args.batch, shuffle=True, drop_last=True)
    dev_loader = DataLoader(dev, 256)
    distil = args.teacher_logits is not None
    print(f"{len(train)} train clips, {len(dev)} dev clips, {'distillation' if distil else 'labels only'}")

    model = Student()
    weights = pos_weight(torch.from_numpy(train.labels))
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best, stale, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for mel, y, teacher in train_loader:
            opt.zero_grad()
            loss = distillation_loss(model(mel), y, teacher if distil else None, weights,
                                     args.alpha, args.temperature)
            loss.backward()
            opt.step()
            total += loss.item()

        truth, probs = predict(model, dev_loader)
        f1 = macro_f1(truth, probs)
        history.append({"epoch": epoch, "train_loss": round(total / len(train_loader), 4),
                        "dev_macro_f1": round(f1, 4),
                        **{f"dev_f1_{k}": round(float(v), 4) for k, v in zip(LABELS, per_type_f1(truth, probs))},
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
