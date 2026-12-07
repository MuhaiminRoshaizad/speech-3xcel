"""Pieces shared by the teacher and student training scripts."""

import numpy as np
import torch
from sklearn.metrics import f1_score


def pos_weight(labels: torch.Tensor) -> torch.Tensor:
    """Negatives over positives per type, so rare events weigh as much as common ones."""
    positives = labels.sum(dim=0)
    return (len(labels) - positives) / positives.clamp(min=1)


def per_type_f1(truth: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return f1_score(truth, probs >= threshold, average=None, zero_division=0)


def macro_f1(truth: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> float:
    """Mean of the per-type F1 scores. A fixed 0.5 cut is only for picking the checkpoint."""
    return float(np.mean(per_type_f1(truth, probs, threshold)))
