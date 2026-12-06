import argparse
import random
import time

import carla


def parse_args():
    """Read optional vehicle-spawn settings from the command line."""
    parser = argparse.ArgumentParser(
        description="Spawn a random CARLA vehicle with autopilot."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1000.0,
        help="How long the vehicle remains in the world, in seconds.",
    )
    parser.add_argument(
        "--vehicle-filter",
        default="vehicle.*",
        help="CARLA blueprint filter for the vehicle.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed for repeatable vehicle and spawn selection.",
    )
    parser.add_argument(
        "--town",
        help="Optional CARLA town to load before spawning.",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="CARLA server host.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=2000,
        help="CARLA server port.",
    )
    return parser.parse_args()


def main():
    """Connect to CARLA, spawn one vehicle, and enable autopilot."""
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    world = client.load_world(args.town) if args.town else client.get_world()

    blueprints = world.get_blueprint_library().filter(args.vehicle_filter)
    if not blueprints:
        raise SystemExit(
            f"No vehicle blueprints matched: {args.vehicle_filter}"
        )

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise SystemExit("No spawn points are available on this map.")

    vehicle_bp = random.choice(blueprints)
    spawn_point = random.choice(spawn_points)

    vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)

    if vehicle is None:
        print("Could not spawn vehicle. Try again.")
        return

    print("Vehicle spawned:", vehicle.type_id)

    vehicle.set_autopilot(True)
    print("Autopilot enabled!")

    try:
        time.sleep(args.duration)
    finally:
        if vehicle.is_alive:
            vehicle.destroy()
        print("Vehicle removed.")


if __name__ == "__main__":
    main()