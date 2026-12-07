"""The teacher: wav2vec 2.0 Base with a small multi-label head (Table 3.14).

Every Transformer layer's output is mixed with learned weights, averaged over
time and passed to one linear layer with a logit per event type. Layers hold
different kinds of information about the audio, so the model learns how much
of each one to use instead of relying on the last layer alone.
"""

import torch
from torch import nn
from transformers import Wav2Vec2Model

from .data import LABELS

BASE_MODEL = "facebook/wav2vec2-base"  # Apache-2.0, pre-trained on LibriSpeech audio only


class Teacher(nn.Module):
    def __init__(self, encoder: Wav2Vec2Model):
        super().__init__()
        # LayerDrop skips whole layers in training, which would leave the layer mix one short.
        encoder.config.layerdrop = 0.0
        self.encoder = encoder
        n_states = encoder.config.num_hidden_layers + 1  # each layer's output plus its input
        self.layer_logits = nn.Parameter(torch.zeros(n_states))
        self.head = nn.Linear(encoder.config.hidden_size, len(LABELS))

    @classmethod
    def pretrained(cls) -> "Teacher":
        encoder = Wav2Vec2Model.from_pretrained(BASE_MODEL)
        # The convolutional front end already gives general acoustic features; freezing it saves memory.
        encoder.freeze_feature_encoder()
        return cls(encoder)

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # Zero mean and unit variance per clip, as the base model was pre-trained on.
        wave = (wave - wave.mean(dim=1, keepdim=True)) / (wave.std(dim=1, keepdim=True) + 1e-7)
        states = self.encoder(wave, output_hidden_states=True).hidden_states
        mixed = torch.einsum("l,lbtd->btd", self.layer_weights(), torch.stack(states))
        return self.head(mixed.mean(dim=1))
