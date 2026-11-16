
import carla
import time
from pathlib import Path

# ===========================
# Configuration
# ===========================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 360
CAMERA_FPS = 5
CAPTURE_DURATION = 60  # seconds

# Save images to project_root/results/camera/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(30.0)

    world = client.get_world()
    blueprint_library = world.get_blueprint_library()

    print("Connected to CARLA:", world.get_map().name)

    vehicle = None
    camera = None

    try:
        # ===========================
        # 1. Spawn Tesla Model 3
        # ===========================

        vehicle_bp = blueprint_library.find("vehicle.tesla.model3")
        spawn_points = world.get_map().get_spawn_points()

        for spawn_point in spawn_points:
            vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)

            if vehicle is not None:
                break

        if vehicle is None:
            print("Could not spawn Tesla Model 3.")
            return

        print("Vehicle spawned:", vehicle.type_id)

        location = vehicle.get_location()
        print(
            f"Spawn position: X={location.x:.2f}, "
            f"Y={location.y:.2f}, Z={location.z:.2f}"
        )

        # ===========================
        # 2. Configure RGB Camera
        # ===========================

        camera_bp = blueprint_library.find("sensor.camera.rgb")

        camera_bp.set_attribute("image_size_x", str(CAMERA_WIDTH))
        camera_bp.set_attribute("image_size_y", str(CAMERA_HEIGHT))
        camera_bp.set_attribute("fov", "90")

        # Capture at 5 FPS
        camera_bp.set_attribute("sensor_tick", str(1.0 / CAMERA_FPS))

        # Attach camera to front of vehicle
        camera_transform = carla.Transform(
            carla.Location(x=1.5, z=1.7),
            carla.Rotation(pitch=0)
        )

        camera = world.spawn_actor(
            camera_bp,
            camera_transform,
            attach_to=vehicle
        )

        print("RGB camera attached.")

        # ===========================
        # 3. Save Camera Images
        # ===========================

        image_count = 0

        def save_image(image):
            nonlocal image_count

            filename = OUTPUT_DIR / f"frame_{image.frame:06d}.png"
            image.save_to_disk(str(filename))

            image_count += 1

            if image_count % 25 == 0:
                print(f"Captured {image_count} images...")

        camera.listen(save_image)

        # ===========================
        # 4. Enable Autopilot
        # ===========================

        vehicle.set_autopilot(True)

        print("Autopilot enabled!")
        print(f"Capturing at {CAMERA_FPS} FPS...")
        print(f"Duration: {CAPTURE_DURATION} seconds")
        print(f"Output directory: {OUTPUT_DIR}")

        # Keep simulation running while capturing
        time.sleep(CAPTURE_DURATION)

        print(f"\nCapture complete! Total images: {image_count}")

    finally:
        # ===========================
        # 5. Cleanup
        # ===========================

        if camera is not None:
            camera.stop()
            camera.destroy()

        if vehicle is not None:
            vehicle.destroy()

        print("Camera and vehicle cleaned up.")


if __name__ == "__main__":
    main()
