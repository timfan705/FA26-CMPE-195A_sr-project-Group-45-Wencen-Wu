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


def test_pedestrian_and_cyclist_share_a_track():
    tr = Tracker(DT)
    first = tr.update([make(20.0, cls=ObjectClass.PEDESTRIAN)], EGO)
    second = tr.update([make(19.0, cls=ObjectClass.CYCLIST)], EGO)
    assert second[0].track_id == first[0].track_id


def test_cyclist_label_sticks_after_confirmation():
    tr = Tracker(DT, cyclist_confirm_frames=2)
    tr.update([make(20.0, cls=ObjectClass.PEDESTRIAN)], EGO)
    one = tr.update([make(19.0, cls=ObjectClass.CYCLIST)], EGO)
    two = tr.update([make(18.0, cls=ObjectClass.CYCLIST)], EGO)
    later = tr.update([make(17.0, cls=ObjectClass.PEDESTRIAN)], EGO)  # bicycle missed this frame
    assert [d[0].object_class for d in (one, two, later)] == [ObjectClass.CYCLIST] * 3


def test_single_cyclist_frame_does_not_relabel_a_pedestrian():
    tr = Tracker(DT, cyclist_confirm_frames=2)
    tr.update([make(20.0, cls=ObjectClass.PEDESTRIAN)], EGO)
    tr.update([make(19.0, cls=ObjectClass.CYCLIST)], EGO)
    out = tr.update([make(18.0, cls=ObjectClass.PEDESTRIAN)], EGO)
    assert out[0].object_class == ObjectClass.PEDESTRIAN


def test_fast_person_becomes_cyclist():
    # Gap unchanged while the ego does 10 m/s, so the 'person' is also doing 10 m/s
    tr = Tracker(DT, fast_person_speed=2.5, fast_person_frames=5)
    classes = [tr.update([make(30.0, cls=ObjectClass.PEDESTRIAN)], EGO)[0].object_class for _ in range(7)]
    assert classes[:5] == [ObjectClass.PEDESTRIAN] * 5   # frame 1 has no speed yet, then 4 fast frames
    assert classes[5:] == [ObjectClass.CYCLIST] * 2


def test_standing_pedestrian_stays_pedestrian():
    tr = Tracker(DT)
    out = None
    for i in range(20):
        out = tr.update([make(30.0 - i * EGO * DT, cls=ObjectClass.PEDESTRIAN)], EGO)  # gap closes at ego speed
    assert out[0].object_class == ObjectClass.PEDESTRIAN


def test_fast_vehicle_is_not_relabeled():
    tr = Tracker(DT)
    out = None
    for _ in range(10):
        out = tr.update([make(30.0, cls=ObjectClass.VEHICLE)], EGO)
    assert out[0].object_class == ObjectClass.VEHICLE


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