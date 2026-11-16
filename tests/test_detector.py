from types import SimpleNamespace

from perception.detector import boxes_to_box2d, carla_image_to_bgr
from src.detection import ObjectClass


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