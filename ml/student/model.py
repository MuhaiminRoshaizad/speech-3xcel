"""The student: a small CNN on log-mel spectrograms (Table 3.15).

Convolutions only, no recurrent layers, because they convert and quantise
to LiteRT more reliably. Attention pooling at the end lets the model weigh
the half second of a window where an event happens over the rest of it.
"""

import torch
from torch import nn


def conv_block(c_in: int, c_out: int, pool: tuple[int, int] | None) -> nn.Sequential:
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class AttentionPool(nn.Module):
    """Weighted mean over time, with weights the model learns to put on the event."""

    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(channels, channels), nn.Tanh(), nn.Linear(channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T) -> (B, C)
        x = x.transpose(1, 2)
        weights = torch.softmax(self.score(x), dim=1)
        return (weights * x).sum(dim=1)


class Student(nn.Module):
    def __init__(self, n_labels: int = 5):
        super().__init__()
        self.convs = nn.Sequential(
            conv_block(1, 32, (2, 2)),
            conv_block(32, 64, (2, 2)),
            conv_block(64, 128, (2, 1)),
            conv_block(128, 128, None),
        )
        self.temporal = nn.Sequential(nn.Conv1d(128, 128, 3, padding=2, dilation=2), nn.ReLU())
        self.pool = AttentionPool(128)
        self.head = nn.Linear(128, n_labels)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (B, 64, frames) raw log-mel. Returns one logit per event type."""
        # Per-clip normalisation, so microphone gain doesn't change the prediction.
        mel = (mel - mel.mean(dim=(1, 2), keepdim=True)) / (mel.std(dim=(1, 2), keepdim=True) + 1e-5)
        x = self.convs(mel.unsqueeze(1))  # (B, 128, 8, frames / 4)
        x = self.temporal(x.mean(dim=2))
        return self.head(self.pool(x))

