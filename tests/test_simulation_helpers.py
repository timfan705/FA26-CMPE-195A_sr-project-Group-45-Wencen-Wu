import math
import queue
from types import SimpleNamespace

import numpy as np
import pytest

from simulation.ground_truth import build_ground_truth, classify_actor, in_camera_view, world_to_ego
from simulation.sensors import wait_for_frame
from src.detection import ObjectClass


# --- Sensor sync ---

def make_queue(frames):
    q = queue.Queue()
    for f in frames:
        q.put(SimpleNamespace(frame=f))
    return q


def test_wait_for_frame_returns_matching_frame():
    assert wait_for_frame(make_queue([10]), 10).frame == 10


def test_wait_for_frame_drops_old_frames():
    assert wait_for_frame(make_queue([8, 9, 10]), 10).frame == 10


def test_wait_for_frame_errors_if_frame_skipped():
    with pytest.raises(RuntimeError):
        wait_for_frame(make_queue([11]), 10)


def test_wait_for_frame_times_out():
    with pytest.raises(queue.Empty):
        wait_for_frame(queue.Queue(), 10, timeout=0.01)


# --- Ground truth ---

def test_classify_actor():
    assert classify_actor("walker.pedestrian.0001") == ObjectClass.PEDESTRIAN
    assert classify_actor("vehicle.bh.crossbike") == ObjectClass.CYCLIST
    assert classify_actor("vehicle.tesla.model3") == ObjectClass.VEHICLE
    assert classify_actor("vehicle.kawasaki.ninja") == ObjectClass.VEHICLE  # motorcycle, not cyclist
    assert classify_actor("traffic.traffic_light") is None


def test_world_to_ego_translation_and_rotation():
    # ego at (100, 50) facing +y (yaw 90): world +y is ego forward, world -x is ego right
    yaw = math.radians(90)
    c, s = math.cos(yaw), math.sin(yaw)
    ego_to_world = np.array([[c, -s, 0, 100], [s, c, 0, 50], [0, 0, 1, 0], [0, 0, 0, 1]])
    world_to_ego_m = np.linalg.inv(ego_to_world)
    pts = world_to_ego(np.array([[100.0, 60.0, 0.0], [97.0, 50.0, 0.0]]), world_to_ego_m)
    assert np.allclose(pts[0], [10, 0, 0])   # 10 m ahead
    assert np.allclose(pts[1], [0, 3, 0])    # 3 m to the right


def test_in_camera_view():
    assert in_camera_view(10, 0, 90, 30)
    assert in_camera_view(10, 9.9, 90, 30)       # just inside 45 degrees
    assert not in_camera_view(10, 10.1, 90, 30)  # just outside
    assert not in_camera_view(-5, 0, 90, 30)     # behind
    assert not in_camera_view(40, 0, 90, 30)     # too far


def test_build_ground_truth_filters_and_converts():
    identity = np.eye(4)
    objects = [
        ("walker.pedestrian.0001", (15.0, 1.0, 0.0)),   # kept
        ("vehicle.tesla.model3", (-10.0, 0.0, 0.0)),    # behind
        ("traffic.traffic_light", (10.0, 0.0, 0.0)),    # not a class we detect
        ("vehicle.bh.crossbike", (25.0, -2.0, 0.0)),    # kept
    ]
    gt = build_ground_truth(objects, identity)
    assert [(g.object_class, g.distance, g.lateral_offset) for g in gt] == [
        (ObjectClass.PEDESTRIAN, 15.0, 1.0),
        (ObjectClass.CYCLIST, 25.0, -2.0),
    ]