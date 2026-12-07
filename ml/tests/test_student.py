import csv

import numpy as np
import pytest
import torch

from data.io import write_wav
from student.cache import FRAMES, build
from student.features import N_FFT, N_MELS, log_mel, mel_filterbank
from student.model import Student
from student.train import FeatureDataset, distillation_loss, spec_augment
from teacher.data import CLIP_SAMPLES, LABELS

SR = 16_000


def tone(hz, seconds=3.0, amplitude=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_a_3_second_clip_gives_64_bands_by_300_frames():
    assert log_mel(tone(440)).shape == (N_MELS, 300) == (N_MELS, FRAMES)


def test_silence_gives_finite_features():
    assert np.isfinite(log_mel(np.zeros(CLIP_SAMPLES, np.float32))).all()


def test_every_mel_band_covers_at_least_one_fft_bin():
    filters = mel_filterbank()
    assert filters.shape == (N_MELS, N_FFT // 2 + 1)
    assert (filters.max(axis=1) > 0).all()


def test_a_tone_is_loudest_in_the_band_around_its_frequency():
    centres = mel_filterbank().argmax(axis=1) * SR / N_FFT
    loudest = log_mel(tone(1000)).mean(axis=1).argmax()
    assert abs(centres[loudest] - 1000) < 60


def test_doubling_the_gain_shifts_every_value_by_log_4():
    quiet, loud = log_mel(tone(1000)), log_mel(tone(1000, amplitude=0.6))
    # Power goes up four times; checked where the signal is far above the log floor.
    strong = quiet > -5
    assert np.allclose(loud[strong] - quiet[strong], np.log(4), atol=1e-3)


def test_student_gives_one_logit_per_type():
    assert Student()(torch.randn(3, N_MELS, FRAMES)).shape == (3, len(LABELS))


def test_student_size_matches_table_3_15():
    params = sum(p.numel() for p in Student().parameters())
    assert 280_000 < params < 320_000


def test_student_ignores_recording_level():
    # A gain change adds a constant to log-mel, which the per-clip normalisation removes.
    model = Student().eval()
    mel = torch.randn(1, N_MELS, FRAMES)
    with torch.no_grad():
        assert torch.allclose(model(mel), model(mel + 3.0), atol=1e-4)


def test_spec_augment_keeps_the_shape_and_masks_something():
    mel = np.random.default_rng(0).normal(size=(N_MELS, FRAMES)).astype(np.float32)
    out = spec_augment(mel, np.random.default_rng(1))
    assert out.shape == mel.shape
    assert not np.array_equal(out, mel)
    assert not np.shares_memory(out, mel)


def test_without_a_teacher_the_loss_is_weighted_bce():
    student, labels, weights = torch.randn(4, 5), torch.randint(0, 2, (4, 5)).float(), torch.full((5,), 3.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(student, labels, pos_weight=weights)
    assert distillation_loss(student, labels, None, weights, 0.5, 2.0) == pytest.approx(expected.item())


def test_soft_term_has_no_pull_when_student_matches_teacher():
    logits = torch.randn(4, 5, requires_grad=True)
    loss = distillation_loss(logits, torch.zeros(4, 5), logits.detach(), torch.ones(5), alpha=0.0, temperature=2.0)
    loss.backward()
    assert torch.allclose(logits.grad, torch.zeros_like(logits.grad), atol=1e-6)


def test_cached_features_line_up_with_manifest_rows(tmp_path):
    rows = []
    for i, hz in enumerate((300, 2000)):
        write_wav(tmp_path / "clips" / f"{i}.wav", (tone(hz) * 32767).astype(np.int16))
        rows.append({"path": f"{i}.wav", **{k: i for k in LABELS}})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", *LABELS])
        writer.writeheader()
        writer.writerows(rows)

    build(manifest, tmp_path / "clips", tmp_path / "train.npy")
    ds = FeatureDataset(tmp_path / "train.npy", manifest)
    (mel0, y0, _), (mel1, y1, _) = ds[0], ds[1]
    assert mel0.shape == (N_MELS, FRAMES)
    assert y0.tolist() == [0.0] * 5 and y1.tolist() == [1.0] * 5
    # The 2 kHz clip is the second row, so its energy sits in a higher band.
    assert mel1.mean(dim=1).argmax() > mel0.mean(dim=1).argmax()


def test_a_few_steps_lower_the_loss():
    torch.manual_seed(0)
    model = Student()
    mel, labels = torch.randn(8, N_MELS, FRAMES), torch.randint(0, 2, (8, 5)).float()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = distillation_loss(model(mel), labels, None, torch.ones(5), 0.5, 2.0).item()
    for _ in range(20):
        opt.zero_grad()
        loss = distillation_loss(model(mel), labels, None, torch.ones(5), 0.5, 2.0)
        loss.backward()
        opt.step()
    assert loss.item() < first
