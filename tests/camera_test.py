
import carla
import time
from pathlib import Path

# Connect to CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

# Output directory
output_dir = Path("results/camera")
output_dir.mkdir(parents=True, exist_ok=True)

vehicle = None
camera = None

try:
    # Spawn vehicle
    vehicle_bp = blueprints.filter("vehicle.*")[0]
    vehicle = None

    for spawn_point in world.get_map().get_spawn_points():
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle:
            break

    if vehicle is None:
        raise RuntimeError("Could not find an available vehicle spawn point.")

    vehicle.set_autopilot(True)
    print(f"Vehicle spawned: {vehicle.type_id}")

    # Configure RGB camera
    camera_bp = blueprints.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", "800")
    camera_bp.set_attribute("image_size_y", "600")
    camera_bp.set_attribute("fov", "90")
    camera_bp.set_attribute("sensor_tick", "0.2")

    # Attach camera to vehicle
    camera_transform = carla.Transform(
        carla.Location(x=1.5, z=2.4)
    )

    camera = world.spawn_actor(
        camera_bp,
        camera_transform,
        attach_to=vehicle
    )

    print("Camera attached successfully!")
    print("Capturing images for 15 seconds...")

    # Receive and save camera images
    def process_image(image):
        filename = output_dir / f"{image.frame:06d}.png"
        image.save_to_disk(str(filename))
        print(f"Saved image: {filename}")

    camera.listen(process_image)

    time.sleep(15)

finally:
    # Clean up
    if camera:
        camera.stop()
        camera.destroy()

    if vehicle:
        vehicle.destroy()

    print("Camera test completed.")
