import pytest

from src.detection import Detection, ObjectClass


def make(**overrides):
    defaults = dict(
        object_class=ObjectClass.PEDESTRIAN,
        confidence=0.9,
        bbox=(100, 100, 150, 250),
        distance=20.0,
        lateral_offset=0.0,
        speed=0.0,
    )
    defaults.update(overrides)
    return Detection(**defaults)


def test_in_ego_lane():
    assert make(lateral_offset=1.0).in_ego_lane()
    assert not make(lateral_offset=3.0).in_ego_lane()


def test_is_stopped():
    assert make(speed=0.1).is_stopped()
    assert not make(speed=4.0).is_stopped()


def test_rejects_bad_confidence():
    with pytest.raises(ValueError):
        make(confidence=1.5)


def test_rejects_negative_distance():
    with pytest.raises(ValueError):
        make(distance=-1.0)