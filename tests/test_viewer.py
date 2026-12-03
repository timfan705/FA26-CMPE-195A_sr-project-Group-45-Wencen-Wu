import numpy as np
import pytest

from perception.fusion import camera_intrinsics
from simulation.viewer import (
    GROUND_MAX_Z,
    TopViewConfig,
    average_fps,
    densify_path,
    height_colors,
    path_band,
    project_ground_points,
    to_top_view,
    trim_path,
)
from src.detection import Detection, ObjectClass

CFG = TopViewConfig(size_px=600, ahead_m=45.0, behind_m=15.0)  # 10 px per meter

# Camera 1.5 m ahead of and 2.4 m above the vehicle origin, looking forward (same as CAMERA_MOUNT)
VEHICLE_TO_CAMERA = np.array([[1.0, 0, 0, -1.5], [0, 1.0, 0, 0], [0, 0, 1.0, -2.4], [0, 0, 0, 1.0]])
K = camera_intrinsics(1280, 720, 90.0)


def test_top_view_scale():
    assert CFG.px_per_m == 10.0


def test_top_view_ego_origin_is_centered_and_three_quarters_down():
    u, v = to_top_view(0.0, 0.0, CFG)
    assert (float(u), float(v)) == (300.0, 450.0)


def test_top_view_forward_is_up_and_right_is_right():
    u, v = to_top_view([10.0, 0.0], [0.0, 5.0], CFG)
    assert list(u) == [300.0, 350.0]
    assert list(v) == [350.0, 450.0]


def test_height_colors_ground_is_dim_and_tall_is_red():
    ground, low, tall = height_colors(np.array([0.0, GROUND_MAX_Z + 0.01, 3.0]))
    assert tuple(ground) == (110, 85, 60)
    assert low[1] == 255 and low[2] < 10      # green
    assert tall[2] == 255 and tall[1] == 0    # red


def test_path_band_straight_ahead():
    left, right = path_band(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), half_width=1.0)
    assert np.allclose(left[:, 1], -1.0)   # y is to the right, so left is negative
    assert np.allclose(right[:, 1], 1.0)
    assert np.allclose(left[:, 0], [0.0, 10.0, 20.0])


def test_path_band_needs_two_points():
    left, right = path_band(np.array([[0.0, 0.0]]))
    assert len(left) == 0 and len(right) == 0


def test_densify_path_starts_at_ego_and_fills_the_gap():
    dense = densify_path(np.array([[6.0, 0.0], [8.0, 0.0]]), step=1.0)
    assert np.allclose(dense[:, 0], np.arange(0.0, 9.0))
    assert np.allclose(dense[:, 1], 0.0)


def test_densify_path_drops_waypoints_behind_the_ego():
    dense = densify_path(np.array([[-3.0, 0.5], [4.0, 0.0]]), step=2.0)
    assert dense[0].tolist() == [0.0, 0.0]
    assert (dense[:, 0] >= 0.0).all()


def test_densify_path_empty():
    assert len(densify_path(np.empty((0, 2)))) == 0


def test_trim_path():
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
    assert trim_path(path, 9.0)[:, 0].tolist() == [0.0, 5.0]


def test_ground_point_straight_ahead_projects_below_image_center():
    uv = project_ground_points(np.array([[21.5, 0.0]]), VEHICLE_TO_CAMERA, K)  # 20 m in front of the camera
    assert uv.shape == (1, 2)
    assert abs(uv[0, 0] - 640.0) < 1e-6          # centered left to right
    assert abs(uv[0, 1] - (360.0 + 640.0 * 2.4 / 20.0)) < 1e-6   # below the horizon by f * height / depth


def test_ground_point_to_the_right_projects_right_of_center():
    uv = project_ground_points(np.array([[21.5, 3.0]]), VEHICLE_TO_CAMERA, K)
    assert uv[0, 0] > 640.0


def test_ground_points_too_close_are_dropped():
    uv = project_ground_points(np.array([[1.0, 0.0], [2.0, 0.0], [30.0, 0.0]]), VEHICLE_TO_CAMERA, K)
    assert len(uv) == 1


def test_average_fps():
    assert average_fps([0.05] * 40) == pytest.approx(20.0)
    assert average_fps([1.0] * 30 + [0.1] * 20) == pytest.approx(10.0)   # only the last 20 ticks count
    assert average_fps([]) == 0.0


def test_draw_top_view_and_compose_shapes():
    pytest.importorskip("cv2")
    from simulation.viewer import compose, draw_control_bars, draw_path_on_camera, draw_top_view

    points = np.array([[10.0, 0.0, 1.0], [20.0, -3.0, 0.0], [500.0, 0.0, 1.0]])   # the last one is off the image
    det = Detection(ObjectClass.VEHICLE, 0.9, (600, 300, 700, 380), distance=10.0, lateral_offset=0.0, speed=0.0)
    path = np.array([[float(x), 0.0] for x in range(2, 42, 2)])   # waypoints every 2 m, like the agent's route
    top = draw_top_view(points, [det], path, CFG)
    assert top.shape == (600, 600, 3)

    camera = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_path_on_camera(camera, path, VEHICLE_TO_CAMERA, K)
    assert camera[600:, 560:720].any()          # the path is shaded on the road ahead
    draw_control_bars(camera, throttle=0.4, brake=0.0, steer=-0.2, fps=20.0)
    assert compose(camera, top).shape == (720, 1280 + 720, 3)   # top view scaled to the camera's height


def test_compose_three_is_full_hd_with_each_panel_in_place():
    pytest.importorskip("cv2")
    from simulation.viewer import compose_three

    chase = np.full((540, 960, 3), 50, dtype=np.uint8)
    camera = np.full((720, 1280, 3), 100, dtype=np.uint8)
    top = np.full((960, 960, 3), 150, dtype=np.uint8)
    frame = compose_three(chase, camera, top, "03-cyclist-in-lane", "FOLLOW: cyclist ahead in lane")
    assert frame.shape == (1080, 1920, 3)
    assert frame[300, 500].tolist() == [50, 50, 50]       # chase view, top left
    assert frame[800, 500].tolist() == [100, 100, 100]    # ego camera, bottom left
    assert frame[500, 1500].tolist() == [150, 150, 150]   # LiDAR top view, right
