from data.labels import event_labels, is_excluded, overlapping_speakers

EMPTY = {k: "0" for k in ("Block", "Prolongation", "SoundRep", "WordRep", "Interjection",
                          "Music", "NoSpeech", "Unsure", "DifficultToUnderstand")}


def row(**votes):
    return {**EMPTY, **{k: str(v) for k, v in votes.items()}}


def test_label_needs_two_of_three_votes():
    labels = event_labels(row(Block=1, SoundRep=2, Interjection=3))
    assert labels == {"block": 0, "prolongation": 0, "sound_rep": 1, "word_rep": 0, "interjection": 1}


def test_clip_with_one_exclusion_vote_is_kept():
    assert not is_excluded(row(Music=1, NoSpeech=1, Unsure=1, DifficultToUnderstand=1))


def test_clip_with_majority_on_any_exclusion_is_dropped():
    for column in ("Music", "NoSpeech", "Unsure", "DifficultToUnderstand"):
        assert is_excluded(row(**{column: 2}))


def test_values_with_upstream_padding_are_read():
    assert event_labels({**row(), "Block": " 2"})["block"] == 1


def test_speaker_in_two_splits_is_reported():
    rows = [{"speaker": "A", "split": "train"}, {"speaker": "A", "split": "test"},
            {"speaker": "B", "split": "dev"}]
    assert overlapping_speakers(rows) == {"A": {"train", "test"}}


def test_disjoint_speakers_report_nothing():
    rows = [{"speaker": "A", "split": "train"}, {"speaker": "B", "split": "test"}]
    assert overlapping_speakers(rows) == {}
