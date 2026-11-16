"""List spawn points with a long straight road ahead, for picking ego_spawn_index.

Usage (CARLA server running, from repo root):
    python -m scenarios.find_spawns Town03
    python -m scenarios.find_spawns Town03 --left-lane     # scenario 02 needs a left lane
"""

import argparse
import os

import carla

from perception.adjacent_lane import left_lane_change_allowed
from scenarios.base import is_straight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("town")
    parser.add_argument("--length", type=float, default=100.0, help="meters of straight road needed")
    parser.add_argument("--left-lane", action="store_true", help="require a same-direction left lane")
    args = parser.parse_args()

    client = carla.Client(os.getenv("CARLA_HOST", "localhost"), 2000)
    client.set_timeout(30.0)
    world = client.load_world(args.town)
    cmap = world.get_map()

    found = 0
    for i, sp in enumerate(cmap.get_spawn_points()):
        wp = cmap.get_waypoint(sp.location)
        if not is_straight(wp, args.length):
            continue
        if args.left_lane and not left_lane_change_allowed(wp):
            continue
        found += 1
        print(f"{i:4d}  x={sp.location.x:8.1f}  y={sp.location.y:8.1f}  yaw={sp.rotation.yaw:7.1f}  lane_width={wp.lane_width:.1f}")
    print(f"{found} spawn points with {args.length:.0f} m of straight road")


if __name__ == "__main__":
    main()