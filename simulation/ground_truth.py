"""What CARLA says is really around the ego, in the ego frame. Used to measure recall.

Ground truth is filtered to objects in front of the ego, inside the camera's
horizontal field of view, and within range. It does not account for occlusion,
so recall measured against it is a slight underestimate.
"""

import math
from typing import List, Optional

import numpy as np

from evaluation.metrics import GroundTruthObject
from src.detection import ObjectClass

BICYCLES = {"vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets"}


# ---------- Pure helpers (unit tested) ----------

def classify_actor(type_id: str) -> Optional[ObjectClass]:
    """Map a CARLA actor type to our classes. None = not something we detect."""
    if type_id.startswith("walker.pedestrian"):
        return ObjectClass.PEDESTRIAN
    if type_id in BICYCLES:
        return ObjectClass.CYCLIST
    if type_id.startswith("vehicle."):
        return ObjectClass.VEHICLE  # cars, trucks, buses, motorcycles
    return None


def world_to_ego(points_xyz: np.ndarray, world_to_ego_matrix) -> np.ndarray:
    """Apply the ego's inverse transform (4x4) to (N, 3) world points."""
    homo = np.hstack([points_xyz, np.ones((len(points_xyz), 1))])
    return (homo @ np.asarray(world_to_ego_matrix).T)[:, :3]


def in_camera_view(x: float, y: float, fov_deg: float, max_range: float) -> bool:
    """In front of the ego, inside the horizontal FOV, and within range."""
    if x <= 0 or x > max_range:
        return False
    return abs(math.degrees(math.atan2(y, x))) <= fov_deg / 2.0


def build_ground_truth(objects, world_to_ego_matrix, fov_deg: float = 90.0, max_range: float = 30.0) -> List[GroundTruthObject]:
    """objects: list of (type_id, (x, y, z) world location)."""
    kept = [(classify_actor(t), loc) for t, loc in objects]
    kept = [(c, loc) for c, loc in kept if c is not None]
    if not kept:
        return []
    ego_pts = world_to_ego(np.array([loc for _, loc in kept], dtype=float), world_to_ego_matrix)
    out = []
    for (cls, _), (x, y, _) in zip(kept, ego_pts):
        if in_camera_view(x, y, fov_deg, max_range):
            out.append(GroundTruthObject(cls, float(x), float(y)))
    return out


# ---------- CARLA wrapper ----------

def ground_truth_from_world(world, ego, fov_deg: float = 90.0, max_range: float = 30.0) -> List[GroundTruthObject]:
    objects = []
    for actor in world.get_actors():
        if actor.id == ego.id:
            continue
        if actor.type_id.startswith(("walker.pedestrian", "vehicle.")):
            loc = actor.get_location()
            objects.append((actor.type_id, (loc.x, loc.y, loc.z)))
    return build_ground_truth(objects, ego.get_transform().get_inverse_matrix(), fov_deg, max_range)