import carla

# Connect to CARLA server
client = carla.Client("127.0.0.1", 2000)
client.set_timeout(60.0)

print("Connecting to CARLA...")

# Verify server connection
print("CARLA server version:", client.get_server_version())

# Load Town01
print("\nLoading Town01...")
world = client.load_world("Town01")

# Verify map loaded
print("\nSuccessfully connected to CARLA!")
print("Current map:", world.get_map().name)

# Retrieve available vehicle blueprints
blueprints = world.get_blueprint_library().filter("vehicle.*")

print("Available vehicles:", len(blueprints))