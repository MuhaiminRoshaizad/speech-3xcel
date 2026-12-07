import numpy as np
import pytest

from rate.nuclei import SAMPLE_RATE, find_nuclei, speaking_rate

RNG = np.random.default_rng(0)


def voiced_burst(seconds=0.12, f0=150.0, level=0.3):
    """A vowel-like burst: a few harmonics of f0 under a smooth envelope."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 5))
    return level * np.hanning(len(t)) * tone / np.max(np.abs(tone))


def noise_burst(seconds=0.12, level=0.3):
    return level * np.hanning(int(seconds * SAMPLE_RATE)) * RNG.uniform(-1, 1, int(seconds * SAMPLE_RATE))


def gap(seconds):
    return 0.001 * RNG.uniform(-1, 1, int(seconds * SAMPLE_RATE))


def sequence(bursts, pause=0.13, edge=0.5):
    parts = [gap(edge)]
    for b in bursts:
        parts += [b, gap(pause)]
    parts.append(gap(edge))
    return np.concatenate(parts)


def test_ut4_ten_voiced_bursts_count_ten():
    nuclei = find_nuclei(sequence([voiced_burst() for _ in range(10)]))
    assert len(nuclei) == 10


def test_unvoiced_bursts_are_not_syllables():
    # Fricatives such as "s" are loud but have no pitch.
    assert find_nuclei(sequence([noise_burst() for _ in range(5)])) == []


def test_burst_far_below_the_loudest_is_ignored():
    # 40 dB under the loud bursts puts it below the 25 dB floor.
    bursts = [voiced_burst(), voiced_burst(level=0.003), voiced_burst()]
    assert len(find_nuclei(sequence(bursts))) == 2


def dipped_burst(dip_factor, seconds=0.4):
    """One long voiced sound whose loudness sags in the middle by dip_factor."""
    burst = voiced_burst(seconds)
    t = np.linspace(-1, 1, len(burst))
    return burst * (1 - (1 - dip_factor) * np.exp(-(t / 0.15) ** 2))


def test_shallow_dip_keeps_one_syllable():
    # A prolongation sags a little but is still one syllable (dip under 2 dB).
    assert len(find_nuclei(sequence([dipped_burst(0.85)]))) == 1


def test_deep_dip_splits_into_two_syllables():
    assert len(find_nuclei(sequence([dipped_burst(0.3)]))) == 2


def test_rate_uses_speech_duration_without_leading_and_trailing_silence():
    audio = sequence([voiced_burst() for _ in range(10)], edge=2.0)
    result = speaking_rate(audio)
    assert result.syllables == 10
    # 10 bursts of 0.12 s with 9 pauses of 0.13 s: about 2.4 s of speech.
    assert result.duration_s == pytest.approx(2.37, abs=0.1)
    assert result.rate_spm == pytest.approx(60 * 10 / result.duration_s)


def test_silence_has_no_rate():
    result = speaking_rate(gap(3.0))
    assert result.syllables == 0
    assert result.rate_spm is None
