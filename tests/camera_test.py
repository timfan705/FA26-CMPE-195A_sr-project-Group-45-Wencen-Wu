
import carla
import pygame
import numpy as np
import queue

# Connect to CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

world = client.load_world("Town01")
blueprints = world.get_blueprint_library()
print("Map:", world.get_map().name)

# --- Synchronous mode (world + traffic manager) ---
original_settings = world.get_settings()
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05  # 20 FPS sim
world.apply_settings(settings)

traffic_manager = client.get_trafficmanager()
traffic_manager.set_synchronous_mode(True)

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

    vehicle.set_autopilot(True, traffic_manager.get_port())
    print(f"Vehicle spawned: {vehicle.type_id}")

    # Configure RGB camera
    camera_bp = blueprints.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", "800")
    camera_bp.set_attribute("image_size_y", "600")
    camera_bp.set_attribute("fov", "90")

    # Attach camera to vehicle
    camera_transform = carla.Transform(
        carla.Location(x=1.8, z=1.3),
        carla.Rotation(pitch=0)
    )

    camera = world.spawn_actor(
        camera_bp,
        camera_transform,
        attach_to=vehicle,
        attachment_type=carla.AttachmentType.Rigid
    )

    print("Camera attached successfully!")

    image_queue = queue.Queue()
    camera.listen(image_queue.put)

    # initialize Pygame display

    pygame.init()

    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("CARLA - Vehicle RGB Camera")

    clock = pygame.time.Clock()

    spectator = world.get_spectator()

    running = True

    while running:

        # Handle Pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Advance simulation exactly one step
        world.tick()

        # Spectator follows using the vehicle's own frame of reference
        vt = vehicle.get_transform()
        spectator_loc = vt.transform(carla.Location(x=-8, z=4))
        spectator.set_transform(
            carla.Transform(
                spectator_loc,
                carla.Rotation(pitch=-15, yaw=vt.rotation.yaw)
            )
        )

        # Grab this tick's camera frame
        try:
            image = image_queue.get(timeout=2.0)
        except queue.Empty:
            continue

        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        rgb = arr[:, :, :3][:, :, ::-1]  # BGRA -> RGB
        surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        screen.blit(surface, (0, 0))
        pygame.display.flip()

        clock.tick(60)


finally:

    # Restore async mode so the server doesn't stay frozen
    world.apply_settings(original_settings)
    traffic_manager.set_synchronous_mode(False)

    # Clean up
    if camera:
        camera.stop()
        camera.destroy()

    if vehicle:
        vehicle.destroy()
    
    pygame.quit()

    print("Dual-view test terminated.")
