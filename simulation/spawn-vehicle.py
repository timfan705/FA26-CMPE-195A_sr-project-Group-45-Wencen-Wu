
import carla
import random
import time

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()

# Select a random vehicle
blueprints = world.get_blueprint_library().filter("vehicle.*")
vehicle_bp = random.choice(blueprints)

# Select a spawn location
spawn_points = world.get_map().get_spawn_points()
spawn_point = random.choice(spawn_points)

# Spawn vehicle
vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)

if vehicle is None:
    print("Could not spawn vehicle. Try again.")
else:
    print("Vehicle spawned:", vehicle.type_id)

    # Enable autonomous driving
    vehicle.set_autopilot(True)

    print("Autopilot enabled!")

    try:
        time.sleep(1000)
    finally:
        vehicle.destroy()
        print("Vehicle removed.")
