
import carla
import time
import pygame
import numpy as np

# Connect to CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle = None
camera = None

try:
    # Spawn vehicle
    vehicle_bp = blueprints.find("vehicle.tesla.model3")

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

    # initialize Pygame display

    pygame.init()

    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("CARLA - Vehicle RGB Camera")

    clock = pygame.time.Clock()

    # Store the latest camera frame
    latest_frame = {"data": None}

    # Camera callback: receive sensor data
    def process_image(image):
        latest_frame["data"] = (
            image.raw_data,
            image.width,
            image.height
        )

    camera.listen(process_image)


    # camera view to follow vehicle with spectator

    spectator = world.get_spectator()

    running = True

    while running:

        # Handle Pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Update spectator position
        transform = vehicle.get_transform()
        forward = transform.get_forward_vector()
        location = transform.location

        spectator_location = carla.Location(
            x=location.x - forward.x * 8,
            y=location.y - forward.y * 8,
            z=location.z + 4
        )

        spectator_rotation = carla.Rotation(
            pitch=-15,
            yaw=transform.rotation.yaw
        )

        spectator.set_transform(
            carla.Transform(
                spectator_location,
                spectator_rotation
            )
        )
    
    # seperate view to display rgb cam feed

    frame = latest_frame["data"]

    if frame is not None:
        raw_data, width, height = frame

        image = np.frombuffer( raw_data, dtype=np.uint8)

        image = image.reshape((height, width, 4))

        # Convert BGRA to RGB
        rgb_image = image[:, :, :3][:, :, ::-1]

        # Convert NumPy array to Pygame surface
        surface = pygame.surfarray.make_surface(
            np.transpose(rgb_image, (1, 0, 2))
        )

        screen.blit(surface, (0, 0))
        pygame.display.flip()

    clock.tick(60)


finally:
    # Clean up
    if camera:
        camera.stop()
        camera.destroy()

    if vehicle:
        vehicle.destroy()
    
    pygame.quit()

    print("Dual-view test terminated.")
