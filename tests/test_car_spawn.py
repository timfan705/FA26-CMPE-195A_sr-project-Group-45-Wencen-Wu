
import carla
import time

client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

world = client.get_world()
print("Connected to:", world.get_map().name)

blueprints = world.get_blueprint_library().filter("vehicle.*")
vehicle_bp = blueprints.find("vehicle.tesla.model3")
spawn_points = world.get_map().get_spawn_points()

vehicle = None
spawn_transform = None

for spawn_point in spawn_points:
    vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
    if vehicle is not None:
        spawn_transform = spawn_point
        break

if vehicle is None:
    print("Could not spawn vehicle.")
else:
    try:
        print("Vehicle spawned:", vehicle.type_id)

        location = spawn_transform.location
        print("\n--- Spawn Information ---")
        print(f"X: {location.x:.2f}")
        print(f"Y: {location.y:.2f}")
        print(f"Z: {location.z:.2f}")

        # Visual marker above original spawn location
        world.debug.draw_string(
            location + carla.Location(z=2),
            "SPAWN",
            draw_shadow=True,
            color=carla.Color(255, 0, 0),
            life_time=60.0
        )

        vehicle.set_autopilot(True)
        print("\nAutopilot enabled!")

        print("Vehicle driving for 60 seconds...")
        time.sleep(60)

    finally:
        vehicle.destroy()
        print("Vehicle removed.")
