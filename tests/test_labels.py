import pytest

from emotion_dynamics.labels import HSEMOTION_LABELS, LABELS, STATES, clip_state, parse_clip


def test_label_sets_are_consistent():
    assert sorted(LABELS) == sorted(HSEMOTION_LABELS)
    assert STATES == LABELS[:7]
    assert "contempt" not in STATES


def test_parse_clip():
    c = parse_clip("02-01-06-01-02-01-12.mp4")
    assert c["emotion"] == "fearful" and c["actor"] == "12" and c["modality"] == "02"


def test_calm_is_neutral():
    assert clip_state("02-01-02-01-01-01-03") == STATES.index("neutral")


def test_parse_rejects_other_names():
    with pytest.raises(ValueError):
        parse_clip("video.mp4")
