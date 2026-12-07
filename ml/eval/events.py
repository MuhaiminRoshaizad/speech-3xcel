"""From window probabilities to events and %SS (Algorithms 3.1 and 3.3).

The model scores 3 s windows taken every 1.5 s. A window counts as positive
for a type when its probability reaches that type's threshold, and a run of
positive windows of one type becomes one event. Event times are only as
precise as the hop, about 1.5 s.

%SS counts stuttering moments per 100 syllables. Interjections are left out,
and events of different types that overlap in time count as one moment,
since a listener would hear one stutter there.
"""

from dataclasses import dataclass

import numpy as np

from data.config import EVENT_COLUMNS

TYPES = list(EVENT_COLUMNS.values())  # column order of the probability matrix
STUTTER_TYPES = {"block", "prolongation", "sound_rep", "word_rep"}
HOP_S = 1.5
WINDOW_S = 3.0
MIN_SYLLABLES = 30  # below this the sample is too short for a stable %SS


@dataclass
class Event:
    type: str
    start: float
    end: float
    confidence: float
    user_rejected: bool = False


def merge_windows(probs: np.ndarray, thresholds: dict[str, float]) -> list[Event]:
    """Algorithm 3.1. probs has one row per window and one column per type in TYPES."""
    events = []
    for k, kind in enumerate(TYPES):
        current = None
        for w, p in enumerate(probs[:, k]):
            if p >= thresholds[kind]:
                if current is None:
                    current = Event(kind, w * HOP_S, w * HOP_S + WINDOW_S, float(p))
                else:
                    current.end = w * HOP_S + WINDOW_S
                    current.confidence = max(current.confidence, float(p))
            elif current is not None:
                events.append(current)
                current = None
        if current is not None:
            events.append(current)
    return sorted(events, key=lambda e: e.start)


def count_moments(events: list[Event]) -> int:
    """Stuttering moments: overlapping events merged, interjections and rejected events left out.

    Events that only touch (one ends exactly where the next starts) stay
    separate, because the windows behind them don't share any audio.
    """
    counted = sorted((e for e in events if e.type in STUTTER_TYPES and not e.user_rejected),
                     key=lambda e: e.start)
    moments, moment_end = 0, None
    for e in counted:
        if moment_end is None or e.start >= moment_end:
            moments += 1
            moment_end = e.end
        else:
            moment_end = max(moment_end, e.end)
    return moments


def percent_syllables_stuttered(events: list[Event], syllable_count: int) -> float | None:
    """Algorithm 3.3. None when there are fewer than 30 syllables."""
    if syllable_count < MIN_SYLLABLES:
        return None
    return round(100 * count_moments(events) / syllable_count, 1)
