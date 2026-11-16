from perception.tracker import Tracker
from src.detection import Detection, ObjectClass

DT = 0.1
EGO = 10.0  # ego speed m/s


def make(distance, lateral=0.0, cls=ObjectClass.VEHICLE):
    return Detection(
        object_class=cls,
        confidence=0.9,
        bbox=(0, 0, 10, 10),
        distance=distance,
        lateral_offset=lateral,
        speed=0.0,
    )


def test_new_object_gets_id_and_zero_speed():
    out = Tracker(DT).update([make(20.0)], EGO)
    assert out[0].track_id == 0
    assert out[0].speed == 0.0


def test_stopped_object_detected_as_stopped():
    tr = Tracker(DT)
    tr.update([make(20.0)], EGO)
    out = tr.update([make(19.0)], EGO)  # gap closed by ego's own motion
    assert abs(out[0].speed) < 1e-6
    assert out[0].is_stopped()


def test_object_moving_at_ego_speed():
    tr = Tracker(DT)
    tr.update([make(20.0)], EGO)
    out = tr.update([make(20.0)], EGO)  # gap unchanged
    assert abs(out[0].speed - 10.0) < 1e-6


def test_slower_object():
    tr = Tracker(DT)
    tr.update([make(20.0)], EGO)
    out = tr.update([make(19.5)], EGO)
    assert abs(out[0].speed - 5.0) < 1e-6


def test_keeps_same_id():
    tr = Tracker(DT)
    first = tr.update([make(20.0)], EGO)
    second = tr.update([make(19.0)], EGO)
    assert first[0].track_id == second[0].track_id


def test_two_objects_matched_even_if_order_swaps():
    tr = Tracker(DT)
    a, b = tr.update([make(20.0, lateral=0.0), make(20.0, lateral=3.0)], EGO)
    out = tr.update([make(19.0, lateral=3.0), make(19.0, lateral=0.0)], EGO)
    assert out[0].track_id == b.track_id
    assert out[1].track_id == a.track_id


def test_different_class_not_matched():
    tr = Tracker(DT)
    first = tr.update([make(20.0, cls=ObjectClass.VEHICLE)], EGO)
    second = tr.update([make(19.0, cls=ObjectClass.PEDESTRIAN)], EGO)
    assert second[0].track_id != first[0].track_id


def test_survives_short_miss():
    tr = Tracker(DT)
    first = tr.update([make(20.0)], EGO)
    tr.update([], EGO)                     # missed one frame
    out = tr.update([make(18.0)], EGO)     # 2 frames later, stopped object
    assert out[0].track_id == first[0].track_id
    assert abs(out[0].speed) < 1e-6


def test_dropped_after_max_missed():
    tr = Tracker(DT, max_missed=3)
    first = tr.update([make(20.0)], EGO)
    for _ in range(4):
        tr.update([], EGO)
    out = tr.update([make(20.0)], EGO)
    assert out[0].track_id != first[0].track_id


def test_speed_is_smoothed_after_first_measurement():
    tr = Tracker(DT, smoothing=0.5)
    tr.update([make(20.0)], EGO)            # new, speed 0
    tr.update([make(20.0)], EGO)            # first measurement: 10
    out = tr.update([make(19.5)], EGO)      # measured 5, smoothed: 0.5*5 + 0.5*10
    assert abs(out[0].speed - 7.5) < 1e-6