"""Speaking rate from syllable nuclei (Algorithm 3.2, after De Jong and Wempe, 2009).

A syllable nucleus is the vowel at the centre of a syllable. It shows up as
a peak in the intensity contour that is loud enough, separated from the
previous peak by a dip, and voiced. Counting those peaks gives a syllable
count without speech recognition.

The thresholds are starting values. They get tuned later on hand syllable
counts from the developer's own recordings, then tested on the volunteers'.

Known weak spots: fast speech can merge two peaks into one, and a
prolongation is one long peak, so it counts as one syllable however long it
is held.
"""

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 400  # 25 ms
HOP = 160  # 10 ms


@dataclass(frozen=True)
class Params:
    floor_below_peak_db: float = 25.0  # peaks must be within this of the 99th percentile
    min_dip_db: float = 2.0  # drop needed between two peaks to count both
    # Voicing check: a 40 ms autocorrelation, pitch searched between 75 and 500 Hz.
    # 0.45 is Praat's default voicing threshold for its autocorrelation pitch method.
    voicing_threshold: float = 0.45
    pitch_min_hz: float = 75.0
    pitch_max_hz: float = 500.0
    voicing_window_s: float = 0.04


@dataclass(frozen=True)
class RateResult:
    nuclei_s: list[float]
    syllables: int
    duration_s: float  # from the first to the last frame above the floor
    rate_spm: float | None  # syllables per minute; None when nothing was found


def intensity_db(samples: np.ndarray) -> np.ndarray:
    x = samples.astype(np.float64)
    if len(x) < FRAME:
        return np.empty(0)
    n = 1 + (len(x) - FRAME) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP][:n]
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def _median3(values: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return values.copy()
    padded = np.pad(values, 1, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 3), axis=1)


def _floor(intensity: np.ndarray, p: Params) -> float:
    return float(np.percentile(intensity, 99)) - p.floor_below_peak_db


def is_voiced(samples: np.ndarray, frame: int, p: Params = Params()) -> bool:
    """Normalised autocorrelation peak in the pitch range, around the centre of a frame."""
    centre = frame * HOP + FRAME // 2
    half = int(p.voicing_window_s * SAMPLE_RATE) // 2
    seg = samples[max(0, centre - half):centre + half].astype(np.float64)
    seg -= seg.mean()
    lo, hi = int(SAMPLE_RATE / p.pitch_max_hz), int(SAMPLE_RATE / p.pitch_min_hz)
    if len(seg) <= hi:
        return False
    best = 0.0
    for lag in range(lo, hi + 1):
        a, b = seg[:-lag], seg[lag:]
        denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
        if denom > 0:
            best = max(best, np.dot(a, b) / denom)
    return best >= p.voicing_threshold


def find_nuclei(samples: np.ndarray, p: Params = Params()) -> list[float]:
    """Times in seconds of the syllable nuclei in 16 kHz mono audio."""
    intensity = _median3(intensity_db(samples))
    if len(intensity) < 3:
        return []
    floor = _floor(intensity, p)
    nuclei: list[int] = []
    last_value = -np.inf
    dip = np.inf
    for t in range(1, len(intensity) - 1):
        dip = min(dip, intensity[t])
        is_peak = intensity[t] > intensity[t - 1] and intensity[t] >= intensity[t + 1]
        if not is_peak or intensity[t] <= floor:
            continue
        if intensity[t] - dip >= p.min_dip_db and is_voiced(samples, t, p):
            nuclei.append(t)
            last_value = dip = intensity[t]
        elif nuclei and intensity[t] > last_value and is_voiced(samples, t, p):
            # Same syllable, louder peak: move the nucleus to it. The plan's
            # pseudocode leaves the voicing check out here; it is kept so an
            # unvoiced burst can never become a nucleus.
            nuclei[-1] = t
            last_value = dip = intensity[t]
    return [t * HOP / SAMPLE_RATE for t in nuclei]


def speaking_rate(samples: np.ndarray, p: Params = Params()) -> RateResult:
    """Syllables per minute over the speech, with leading and trailing silence trimmed.

    Pauses inside the speech stay in the duration, because a silent block
    looks like a pause and must not be removed.
    """
    nuclei = find_nuclei(samples, p)
    intensity = _median3(intensity_db(samples))
    above = np.flatnonzero(intensity > _floor(intensity, p)) if len(intensity) else []
    duration = 0.0 if len(above) == 0 else ((above[-1] - above[0]) * HOP + FRAME) / SAMPLE_RATE
    rate = 60 * len(nuclei) / duration if nuclei and duration > 0 else None
    return RateResult(nuclei, len(nuclei), duration, rate)
