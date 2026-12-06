"""Print basic information about the connected CARLA world."""

import argparse

import carla


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect a running CARLA world."
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    return parser.parse_args()


def main():
    args = parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    world = client.get_world()
    carla_map = world.get_map()
    blueprints = world.get_blueprint_library()

    vehicles = blueprints.filter("vehicle.*")
    walkers = blueprints.filter("walker.pedestrian.*")
    spawn_points = carla_map.get_spawn_points()

    print("CARLA world information")
    print("-----------------------")
    print(f"Map: {carla_map.name}")
    print(f"Server version: {client.get_server_version()}")
    print(f"Vehicle blueprints: {len(vehicles)}")
    print(f"Pedestrian blueprints: {len(walkers)}")
    print(f"Vehicle spawn points: {len(spawn_points)}")


if __name__ == "__main__":
    main()