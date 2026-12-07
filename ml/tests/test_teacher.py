import csv

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import Wav2Vec2Config, Wav2Vec2Model

from data.io import write_wav
from teacher.data import CLIP_SAMPLES, LABELS, ClipDataset
from teacher.export import export_logits
from teacher.model import Teacher


def tiny_encoder():
    config = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                            intermediate_size=64, conv_dim=(16, 16), conv_kernel=(10, 8),
                            conv_stride=(10, 8), num_conv_pos_embeddings=16,
                            num_conv_pos_embedding_groups=2)
    return Wav2Vec2Model(config)


def test_one_logit_per_event_type():
    logits = Teacher(tiny_encoder())(torch.randn(3, CLIP_SAMPLES))
    assert logits.shape == (3, len(LABELS))


def test_layer_weights_start_even():
    # 2 Transformer layers plus the input to the first one.
    weights = Teacher(tiny_encoder()).layer_weights()
    assert weights.tolist() == pytest.approx([1 / 3] * 3)


def test_quiet_and_loud_copies_give_the_same_output():
    # Each clip is normalised first, so recording level doesn't change the prediction.
    model = Teacher(tiny_encoder()).eval()
    wave = torch.randn(1, CLIP_SAMPLES)
    with torch.no_grad():
        assert torch.allclose(model(wave), model(wave * 0.01), atol=1e-4)


def test_dataset_pads_short_clips_and_trims_long_ones(tmp_path):
    rows = []
    for name, seconds in (("short", 2.5), ("long", 3.2)):
        write_wav(tmp_path / "clips" / f"{name}.wav", np.full(int(seconds * 16000), 3000, dtype=np.int16))
        rows.append({"path": f"{name}.wav", **{k: int(name == "long") for k in LABELS}})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", *LABELS])
        writer.writeheader()
        writer.writerows(rows)

    ds = ClipDataset(manifest, tmp_path / "clips")
    (short, short_y), (long, long_y) = ds[0], ds[1]
    assert short.shape == long.shape == (CLIP_SAMPLES,)
    assert short[-1] == 0  # padded with silence at the end
    assert short_y.tolist() == [0.0] * len(LABELS)
    assert long_y.tolist() == [1.0] * len(LABELS)


def test_a_few_steps_on_one_batch_lower_the_loss():
    torch.manual_seed(0)
    model = Teacher(tiny_encoder())
    waves = torch.randn(4, CLIP_SAMPLES)
    labels = torch.tensor([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0]],
                          dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = loss_fn(model(waves), labels).item()
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(model(waves), labels)
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_exported_logits_keep_manifest_order():
    torch.manual_seed(0)
    model = Teacher(tiny_encoder()).eval()
    waves = torch.randn(5, CLIP_SAMPLES)
    loader = DataLoader(TensorDataset(waves, torch.zeros(5, len(LABELS))), batch_size=2)
    with torch.no_grad():
        one_by_one = np.stack([model(w[None])[0].numpy() for w in waves])
    assert np.allclose(export_logits(model, loader, torch.device("cpu")), one_by_one, atol=1e-5)
