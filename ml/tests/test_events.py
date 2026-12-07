import numpy as np
import pytest

from eval.events import TYPES, Event, count_moments, merge_windows, percent_syllables_stuttered

THRESHOLDS = {t: 0.5 for t in TYPES}


def probs_for(kind, values):
    probs = np.zeros((len(values), len(TYPES)))
    probs[:, TYPES.index(kind)] = values
    return probs


def test_two_consecutive_positive_windows_make_one_event():
    # UT3
    (event,) = merge_windows(probs_for("block", [0.7, 0.9]), THRESHOLDS)
    assert (event.type, event.start, event.end) == ("block", 0.0, 4.5)
    assert event.confidence == pytest.approx(0.9)


def test_a_negative_window_splits_events():
    events = merge_windows(probs_for("word_rep", [0.8, 0.2, 0.8]), THRESHOLDS)
    assert [(e.start, e.end) for e in events] == [(0.0, 3.0), (3.0, 6.0)]


def test_a_probability_equal_to_the_threshold_is_positive():
    assert len(merge_windows(probs_for("block", [0.5]), THRESHOLDS)) == 1


def test_each_type_uses_its_own_threshold():
    probs = np.full((1, len(TYPES)), 0.4)
    thresholds = {**THRESHOLDS, "interjection": 0.3}
    assert [e.type for e in merge_windows(probs, thresholds)] == ["interjection"]


def test_events_of_different_types_come_back_sorted_by_start():
    probs = np.zeros((3, len(TYPES)))
    probs[2, TYPES.index("block")] = 0.9
    probs[0, TYPES.index("word_rep")] = 0.9
    assert [e.type for e in merge_windows(probs, THRESHOLDS)] == ["word_rep", "block"]


def test_fewer_than_30_syllables_gives_no_estimate():
    # UT5
    assert percent_syllables_stuttered([Event("block", 0, 3, 0.9)], 29) is None


def test_interjections_alone_give_zero():
    # UT6
    events = [Event("interjection", 0, 3, 0.9), Event("interjection", 6, 9, 0.8)]
    assert percent_syllables_stuttered(events, 40) == 0.0


def test_overlapping_events_of_different_types_count_once():
    events = [Event("block", 0, 4.5, 0.9), Event("word_rep", 1.5, 6, 0.8)]
    assert count_moments(events) == 1


def test_a_chain_of_overlaps_is_one_moment():
    events = [Event("block", 0, 3, 0.9), Event("sound_rep", 1.5, 4.5, 0.8),
              Event("word_rep", 4, 7, 0.7)]
    assert count_moments(events) == 1


def test_events_that_only_touch_count_twice():
    events = [Event("block", 0, 4.5, 0.9), Event("word_rep", 4.5, 7.5, 0.8)]
    assert count_moments(events) == 2


def test_rejected_events_are_left_out():
    events = [Event("block", 0, 3, 0.9, user_rejected=True), Event("block", 6, 9, 0.9)]
    assert count_moments(events) == 1


def test_estimate_is_rounded_to_one_decimal():
    events = [Event("block", t, t + 3, 0.9) for t in (0, 6, 12)]
    assert percent_syllables_stuttered(events, 70) == 4.3  # 4.2857...
