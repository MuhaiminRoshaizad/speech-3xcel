import numpy as np
import pytest
import torch

from common.training import macro_f1, pos_weight


def test_pos_weight_is_negatives_over_positives():
    labels = torch.tensor([[1, 0], [0, 0], [1, 1], [0, 0]], dtype=torch.float32)
    assert pos_weight(labels).tolist() == [1.0, 3.0]


def test_pos_weight_survives_a_type_with_no_positives():
    labels = torch.zeros(4, 1)
    assert torch.isfinite(pos_weight(labels)).all()


def test_macro_f1_averages_the_types():
    truth = np.array([[1, 0], [0, 1], [1, 0]])
    probs = np.array([[0.9, 0.1], [0.2, 0.2], [0.8, 0.3]])
    # Type 0 is perfect (F1 1.0); type 1 misses its only positive (F1 0.0).
    assert macro_f1(truth, probs) == pytest.approx(0.5)
