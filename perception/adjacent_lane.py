"""Check whether the lane to the left of the ego vehicle is safe for a lane change.

Uses CARLA ground truth (map + actor positions). Can be swapped for a
LiDAR-based check later without changing the decision layer.

Coordinates follow CARLA: x forward, y to the right.
"""

from typing import Tuple

import carla

Vec2 = Tuple[float, float]


def is_adjacent_lane_clear(world, ego_vehicle, ahead_m: float = 30.0, behind_m: float = 15.0) -> bool:
    """True if a same-direction left lane exists, lane change is legal, and no vehicle is nearby in it."""
    ego_tf = ego_vehicle.get_transform()
    ego_wp = world.get_map().get_waypoint(
        ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
    )

    if not left_lane_change_allowed(ego_wp):
        return False

    ego_pos = (ego_tf.location.x, ego_tf.location.y)
    fwd = ego_tf.get_forward_vector()
    right = ego_tf.get_right_vector()

    for actor in world.get_actors().filter("vehicle.*"):  # includes bikes in CARLA
        if actor.id == ego_vehicle.id:
            continue
        loc = actor.get_location()
        if in_left_lane_window(
            ego_pos, (fwd.x, fwd.y), (right.x, right.y), (loc.x, loc.y),
            ego_wp.lane_width, ahead_m, behind_m,
        ):
            return False
    return True


def left_lane_change_allowed(ego_wp) -> bool:
    """Left lane exists, is a driving lane, goes the same direction, and lane markings allow the change."""
    if ego_wp.lane_change not in (carla.LaneChange.Left, carla.LaneChange.Both):
        return False
    left = ego_wp.get_left_lane()
    if left is None or left.lane_type != carla.LaneType.Driving:
        return False
    return left.lane_id * ego_wp.lane_id > 0  # same sign = same direction


def in_left_lane_window(
    ego_pos: Vec2,
    forward: Vec2,
    right: Vec2,
    other_pos: Vec2,
    lane_width: float,
    ahead_m: float,
    behind_m: float,
) -> bool:
    """Pure geometry: is other_pos in the left lane, within the ahead/behind window?"""
    dx = other_pos[0] - ego_pos[0]
    dy = other_pos[1] - ego_pos[1]

    lon = dx * forward[0] + dy * forward[1]  # + = ahead, - = behind
    lat = dx * right[0] + dy * right[1]      # + = right, - = left

    in_left_lane = -1.5 * lane_width <= lat <= -0.5 * lane_width
    in_range = -behind_m <= lon <= ahead_m
    return in_left_lane and in_range