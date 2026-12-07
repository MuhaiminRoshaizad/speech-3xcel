"""Turning SEP-28k annotator counts into training labels.

Each SEP-28k column holds how many of the three annotators heard that
event in the clip, so every rule here is a vote threshold.
"""

from collections.abc import Iterable, Mapping

from .config import EVENT_COLUMNS, EXCLUDE_COLUMNS, MAJORITY


def votes(row: Mapping[str, str], column: str) -> int:
    return int(str(row[column]).strip() or 0)


def is_excluded(row: Mapping[str, str]) -> bool:
    return any(votes(row, c) >= MAJORITY for c in EXCLUDE_COLUMNS)


def event_labels(row: Mapping[str, str]) -> dict[str, int]:
    return {name: int(votes(row, col) >= MAJORITY) for col, name in EVENT_COLUMNS.items()}


def overlapping_speakers(rows: Iterable[Mapping[str, str]]) -> dict[str, set[str]]:
    """Speakers found in more than one split. Must be empty: train and test never share a speaker."""
    seen: dict[str, set[str]] = {}
    for row in rows:
        seen.setdefault(row["speaker"], set()).add(row["split"])
    return {s: splits for s, splits in seen.items() if len(splits) > 1}
