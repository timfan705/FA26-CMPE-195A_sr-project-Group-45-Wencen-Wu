"""Camera + LiDAR fusion: turn YOLO boxes into Detections with distance.

Frames (CARLA / Unreal convention): x forward, y right, z up.
Pinhole camera convention: x right, y down, z forward (depth).
Converting a point from the UE camera frame to pinhole: [y, -z, x].
"""

from typing import List, Tuple

import numpy as np

from perception.detector import Box2D
from src.detection import Detection

MIN_DEPTH_M = 0.1


# ---------- Pure math (unit tested) ----------

def camera_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """3x3 intrinsic matrix K for a CARLA RGB camera."""
    f = width / (2.0 * np.tan(np.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to an (N, 3) array of points."""
    homo = np.hstack([points, np.ones((len(points), 1))])
    return (homo @ np.asarray(matrix).T)[:, :3]


def project_to_image(points_cam: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project points in the UE camera frame to pixels.

    Returns (uv, valid): uv is (N, 2) pixel coords, valid marks points in front of the camera.
    """
    x = points_cam[:, 1]    # right
    y = -points_cam[:, 2]   # down
    z = points_cam[:, 0]    # forward (depth)
    valid = z > MIN_DEPTH_M
    z_safe = np.where(valid, z, 1.0)
    u = K[0, 0] * x / z_safe + K[0, 2]
    v = K[1, 1] * y / z_safe + K[1, 2]
    return np.stack([u, v], axis=1), valid


def shrink_bbox(bbox, factor: float):
    """Shrink a box around its center. Cuts down on ground and background points at the edges."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * factor / 2.0, (y2 - y1) * factor / 2.0
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def points_in_bbox(uv: np.ndarray, bbox) -> np.ndarray:
    """Boolean mask of pixel coords inside the box (inclusive)."""
    x1, y1, x2, y2 = bbox
    return (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)


def fuse(
    boxes: List[Box2D],
    lidar_points: np.ndarray,
    lidar_to_camera: np.ndarray,
    lidar_to_vehicle: np.ndarray,
    K: np.ndarray,
    min_points: int = 3,
    shrink: float = 0.5,
) -> List[Detection]:
    """Attach distance and lateral offset to each box using LiDAR points.

    lidar_points: (N, 3) in the LiDAR sensor frame.
    Distance and lateral offset are measured from the ego vehicle origin.
    Boxes with fewer than min_points LiDAR hits are dropped.
    Speed is set to 0.0 here; tracking fills it in later.
    """
    if not boxes or len(lidar_points) == 0:
        return []

    cam_pts = transform_points(lidar_points, lidar_to_camera)
    veh_pts = transform_points(lidar_points, lidar_to_vehicle)
    uv, valid = project_to_image(cam_pts, K)

    detections = []
    for box in boxes:
        inside = valid & points_in_bbox(uv, shrink_bbox(box.bbox, shrink))
        if inside.sum() < min_points:
            continue
        hits = veh_pts[inside]
        detections.append(Detection(
            object_class=box.object_class,
            confidence=box.confidence,
            bbox=box.bbox,
            distance=float(max(0.0, np.median(hits[:, 0]))),
            lateral_offset=float(np.median(hits[:, 1])),
            speed=0.0,
        ))
    return detections


# ---------- Thin CARLA helpers ----------

def lidar_to_array(measurement) -> np.ndarray:
    """carla.LidarMeasurement -> (N, 3) float array of x, y, z (drops intensity)."""
    data = np.frombuffer(measurement.raw_data, dtype=np.float32).reshape(-1, 4)
    return data[:, :3].copy()

# ------ for future use, if we want to keep intensity values as well ------

def lidar_to_array_with_intensity(measurement) -> np.ndarray:
    """Convert CARLA LiDAR data to an (N, 4) array: x, y, z, intensity."""
    data = np.frombuffer(
        measurement.raw_data,
        dtype=np.float32,
    ).reshape(-1, 4)

    return data.copy()

# ------ Helps filter out invalid NaN or Infinite points, and optionally limit the range of points. ------

def clean_lidar_points(
    points: np.ndarray,
    max_range: float | None = None,
) -> np.ndarray:
    """Remove invalid LiDAR points and optionally limit their range."""
    points = np.asarray(points, dtype=np.float32)

    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    points = points.reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)

    if max_range is not None:
        distance = np.linalg.norm(points, axis=1)
        valid &= distance <= max_range

    return points[valid].copy()
# ------

def sensor_matrices(camera_mount, lidar_mount) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed transforms from the carla.Transform used to attach each sensor to the ego.

    Returns (lidar_to_camera, lidar_to_vehicle). Compute once at setup.
    """
    cam_to_vehicle = np.array(camera_mount.get_matrix())
    lidar_to_vehicle = np.array(lidar_mount.get_matrix())
    lidar_to_camera = np.linalg.inv(cam_to_vehicle) @ lidar_to_vehicle
    return lidar_to_camera, lidar_to_vehicle


def intrinsics_from_camera(camera_actor) -> np.ndarray:
    """Build K from a spawned CARLA camera's attributes."""
    a = camera_actor.attributes
    return camera_intrinsics(int(a["image_size_x"]), int(a["image_size_y"]), float(a["fov"]))