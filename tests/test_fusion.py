from types import SimpleNamespace

import numpy as np

from perception.detector import Box2D
from perception.fusion import (
    camera_intrinsics,
    fuse,
    lidar_to_array,
    points_in_bbox,
    project_to_image,
    shrink_bbox,
    transform_points,
    clean_lidar_points,
)
from src.detection import ObjectClass

K = camera_intrinsics(800, 600, 90.0)  # f = 400, image center (400, 300)
I = np.eye(4)                           # camera and LiDAR both at vehicle origin


def cluster(x, y, half_w=0.3, half_h=0.5, n=7):
    """Grid of points on a vertical surface x meters ahead, centered at lateral y."""
    ys, zs = np.meshgrid(np.linspace(y - half_w, y + half_w, n), np.linspace(-half_h, half_h, n))
    return np.column_stack([np.full(ys.size, x), ys.ravel(), zs.ravel()])


def box(bbox, cls=ObjectClass.PEDESTRIAN):
    return Box2D(cls, 0.9, bbox)


# --- Math helpers ---

def test_camera_intrinsics():
    assert np.allclose(K, [[400, 0, 400], [0, 400, 300], [0, 0, 1]])


def test_point_straight_ahead_projects_to_center():
    uv, valid = project_to_image(np.array([[10.0, 0.0, 0.0]]), K)
    assert valid[0]
    assert np.allclose(uv[0], [400, 300])


def test_point_to_the_right_projects_right():
    uv, _ = project_to_image(np.array([[10.0, 5.0, 0.0]]), K)
    assert np.allclose(uv[0], [600, 300])


def test_point_above_projects_up():
    uv, _ = project_to_image(np.array([[10.0, 0.0, 5.0]]), K)
    assert np.allclose(uv[0], [400, 100])


def test_point_behind_camera_invalid():
    _, valid = project_to_image(np.array([[-5.0, 0.0, 0.0]]), K)
    assert not valid[0]


def test_transform_points_translation():
    m = np.eye(4)
    m[0, 3] = 1.0
    assert np.allclose(transform_points(np.array([[0.0, 0.0, 0.0]]), m), [[1, 0, 0]])


def test_points_in_bbox():
    uv = np.array([[5, 5], [15, 5]])
    assert points_in_bbox(uv, (0, 0, 10, 10)).tolist() == [True, False]


def test_shrink_bbox():
    assert shrink_bbox((0, 0, 100, 200), 0.5) == (25, 50, 75, 150)


def test_lidar_to_array_drops_intensity():
    raw = np.array([[1, 2, 3, 0.5], [4, 5, 6, 0.9]], dtype=np.float32).tobytes()
    out = lidar_to_array(SimpleNamespace(raw_data=raw))
    assert np.allclose(out, [[1, 2, 3], [4, 5, 6]])


# --- Fusion ---

def test_fuse_pedestrian_ahead():
    dets = fuse([box((380, 280, 420, 320))], cluster(15.0, 0.0), I, I, K)
    assert len(dets) == 1
    assert abs(dets[0].distance - 15.0) < 0.1
    assert abs(dets[0].lateral_offset) < 0.1
    assert dets[0].object_class == ObjectClass.PEDESTRIAN


def test_fuse_object_to_the_right():
    dets = fuse([box((460, 280, 500, 320))], cluster(15.0, 3.0), I, I, K)
    assert len(dets) == 1
    assert abs(dets[0].lateral_offset - 3.0) < 0.1


def test_fuse_box_with_no_points_dropped():
    dets = fuse([box((0, 0, 50, 50))], cluster(15.0, 0.0), I, I, K)
    assert dets == []


def test_fuse_ignores_background_points():
    # 35 hits on the pedestrian at 15 m, 9 hits on a wall behind at 40 m
    points = np.vstack([cluster(15.0, 0.0), cluster(40.0, 0.0, n=3)])
    dets = fuse([box((380, 280, 420, 320))], points, I, I, K)
    assert abs(dets[0].distance - 15.0) < 0.1

def test_clean_lidar_points_removes_nonfinite_values():
    points = np.array([
        [10.0, 0.0, 0.0],
        [np.nan, 1.0, 0.0],
        [np.inf, 0.0, 0.0],
    ])

    out = clean_lidar_points(points)

    assert out.shape == (1, 3)
    assert np.allclose(out[0], [10.0, 0.0, 0.0])


def test_clean_lidar_points_applies_range_limit():
    points = np.array([
        [10.0, 0.0, 0.0],
        [60.0, 0.0, 0.0],
    ])

    out = clean_lidar_points(points, max_range=50.0)

    assert out.shape == (1, 3)
    assert np.allclose(out[0], [10.0, 0.0, 0.0])