from types import SimpleNamespace

from perception.detector import Box2D, boxes_to_box2d, carla_image_to_bgr, is_rider, merge_riders
from src.detection import ObjectClass

PERSON = ObjectClass.PEDESTRIAN
BIKE = ObjectClass.CYCLIST
CAR = ObjectClass.VEHICLE


def test_is_rider_when_bicycle_is_under_person():
    assert is_rider((100, 100, 140, 150), (105, 120, 135, 185))


def test_is_rider_false_when_boxes_are_side_by_side():
    assert not is_rider((100, 100, 140, 150), (200, 120, 230, 185))


def test_is_rider_false_when_bicycle_is_above_person():
    assert not is_rider((100, 100, 140, 200), (105, 60, 135, 110))


def test_merge_riders_joins_person_and_weak_bicycle():
    out = merge_riders([Box2D(PERSON, 0.7, (100, 100, 140, 150)), Box2D(BIKE, 0.2, (105, 120, 135, 185))], 0.4)
    assert len(out) == 1
    assert out[0].object_class == BIKE
    assert out[0].confidence == 0.7
    assert out[0].bbox == (100, 100, 140, 185)


def test_merge_riders_keeps_lone_pedestrian():
    out = merge_riders([Box2D(PERSON, 0.7, (100, 100, 140, 150))], 0.4)
    assert [b.object_class for b in out] == [PERSON]


def test_merge_riders_drops_weak_unpaired_boxes():
    out = merge_riders([
        Box2D(BIKE, 0.2, (105, 120, 135, 185)),     # weak bicycle, nobody on it
        Box2D(PERSON, 0.3, (400, 100, 440, 150)),   # weak person
        Box2D(CAR, 0.3, (600, 100, 700, 150)),      # weak car
    ], 0.4)
    assert out == []


def test_merge_riders_keeps_confident_parked_bicycle_and_car():
    out = merge_riders([Box2D(BIKE, 0.8, (105, 120, 135, 185)), Box2D(CAR, 0.9, (600, 100, 700, 150))], 0.4)
    assert sorted(b.object_class.value for b in out) == ["cyclist", "vehicle"]


def test_merge_riders_uses_each_bicycle_once():
    out = merge_riders([
        Box2D(PERSON, 0.9, (100, 100, 140, 150)),
        Box2D(PERSON, 0.6, (102, 100, 142, 150)),
        Box2D(BIKE, 0.5, (105, 120, 135, 185)),
    ], 0.4)
    assert sorted(b.object_class.value for b in out) == ["cyclist", "pedestrian"]


def test_maps_coco_classes():
    boxes = boxes_to_box2d(
        xyxy=[[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 2, 2]],
        confidences=[0.9, 0.8, 0.7],
        class_ids=[0, 1, 2],   # person, bicycle, car
    )
    assert [b.object_class for b in boxes] == [
        ObjectClass.PEDESTRIAN, ObjectClass.CYCLIST, ObjectClass.VEHICLE
    ]


def test_drops_other_classes():
    boxes = boxes_to_box2d([[0, 0, 10, 10]], [0.9], [9])  # 9 = traffic light
    assert boxes == []


def test_drops_low_confidence():
    boxes = boxes_to_box2d([[0, 0, 10, 10]], [0.3], [0], min_confidence=0.5)
    assert boxes == []


def test_bbox_converted_to_ints():
    boxes = boxes_to_box2d([[1.6, 2.2, 10.9, 20.1]], [0.9], [0])
    assert boxes[0].bbox == (1, 2, 10, 20)


def test_carla_image_to_bgr_drops_alpha():
    # 1x2 image, BGRA pixels: (1,2,3,255) and (4,5,6,255)
    fake = SimpleNamespace(raw_data=bytes([1, 2, 3, 255, 4, 5, 6, 255]), width=2, height=1)
    bgr = carla_image_to_bgr(fake)
    assert bgr.shape == (1, 2, 3)
    assert bgr.tolist() == [[[1, 2, 3], [4, 5, 6]]]