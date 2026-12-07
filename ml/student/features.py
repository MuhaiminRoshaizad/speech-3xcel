"""Log-mel spectrogram for the student model (3.5.9).

This is the reference the phone's Kotlin code has to match (UT1), so every
step is written out with numpy instead of calling a library whose defaults
could change: 25 ms periodic Hann frames every 10 ms, zero-padded to a
512-point FFT, power spectrum, 64 triangular HTK mel bands from 0 to 8 kHz,
then the natural log. A 3 s clip gives exactly 300 frames: frame t starts at
sample 160 * t, and the end of the clip is padded with zeros so the last
frames are complete.
"""

import numpy as np

from data.config import SAMPLE_RATE

FRAME = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
N_MELS = 64
LOG_FLOOR = 1e-6  # keeps log() finite on digital silence


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """Shape (N_MELS, N_FFT // 2 + 1). Triangles peak at 1 and are not area-normalised."""
    edges = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2), N_MELS + 2))
    bins = np.arange(N_FFT // 2 + 1) * SAMPLE_RATE / N_FFT
    lo, centre, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bins - lo) / (centre - lo)
    falling = (hi - bins) / (hi - centre)
    return np.maximum(0.0, np.minimum(rising, falling))


_WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)  # periodic Hann
_FILTERS = mel_filterbank()


def log_mel(audio: np.ndarray) -> np.ndarray:
    """audio: float samples in [-1, 1] at 16 kHz. Returns (N_MELS, len(audio) // HOP)."""
    n_frames = len(audio) // HOP
    padded = np.pad(audio.astype(np.float64), (0, (n_frames - 1) * HOP + FRAME - len(audio)))
    starts = np.arange(n_frames)[:, None] * HOP
    frames = padded[starts + np.arange(FRAME)] * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2
    return np.log(power @ _FILTERS.T + LOG_FLOOR).T.astype(np.float32)
