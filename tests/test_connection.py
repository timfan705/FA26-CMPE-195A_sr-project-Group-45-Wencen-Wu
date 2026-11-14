
import carla

# Connect to the CARLA server
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

# Retrieve the current simulation world
world = client.get_world()

print("Successfully connected to CARLA!")
print("Current map:", world.get_map().name)

# Print available vehicle blueprints
blueprints = world.get_blueprint_library().filter("vehicle.*")

print("Available vehicles:", len(blueprints))
