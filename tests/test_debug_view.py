import numpy as np
import pytest

from simulation.debug_view import detection_label, draw_overlay, hud_lines
from src.detection import Detection, ObjectClass


def make(cls=ObjectClass.CYCLIST, bbox=(10, 10, 40, 60)):
    return Detection(object_class=cls, confidence=0.9, bbox=bbox, distance=23.44, lateral_offset=0.0, speed=4.06)


def test_detection_label():
    assert detection_label(make()) == "cyclist 23.4 m 4.1 m/s"


def test_hud_lines_convert_to_kmh():
    lines = hud_lines("follow", "cyclist ahead in lane", speed=5.0, target_speed=4.0, key_distance=12.34)
    assert lines == ["FOLLOW: cyclist ahead in lane", "speed 18 km/h, target 14 km/h", "ground truth distance 12.3 m"]


def test_hud_lines_without_key_actor():
    assert len(hud_lines("continue", "path clear", 8.0, 8.33, None)) == 2


def test_draw_overlay_returns_marked_copy():
    pytest.importorskip("cv2")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    out = draw_overlay(frame, [make()], ["FOLLOW: cyclist ahead in lane"], target_bbox=(10, 10, 40, 60))
    assert out.shape == frame.shape
    assert out.any()           # something was drawn
    assert not frame.any()     # the input frame is untouched
