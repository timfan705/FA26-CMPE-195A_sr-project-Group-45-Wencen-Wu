"""Attach the ego sensors and hand back one synchronized set of data per tick.

Sync mode pattern: every sensor callback pushes into its own queue, and after
world.tick() we pull from each queue until we get the data for that frame.
"""

import math
import queue
from dataclasses import dataclass
from typing import Dict, List, Optional

import carla

# Mount points relative to the ego vehicle (x forward, y right, z up), in meters
CAMERA_MOUNT = carla.Transform(carla.Location(x=1.5, z=2.4))
LIDAR_MOUNT = carla.Transform(carla.Location(x=0.0, z=2.4))
# Third-person view from behind the ego, for the viewer and recordings only
CHASE_MOUNT = carla.Transform(carla.Location(x=-8.0, z=4.0), carla.Rotation(pitch=-15.0))


@dataclass(frozen=True)
class SensorConfig:
    image_width: int = 1280             # matches poc.yaml
    image_height: int = 720
    fov: float = 90.0
    # LiDAR: roughly a Velodyne HDL-64E. The first live run used 32 channels and 200k points/s,
    # which put about 1 point on a cyclist at 20 m, so fusion dropped almost every box.
    lidar_channels: int = 64
    lidar_range: float = 50.0
    lidar_points_per_second: int = 1_300_000
    lidar_upper_fov: float = 2.0
    lidar_lower_fov: float = -24.9
    lidar_dropoff_general_rate: float = 0.0   # CARLA's default randomly drops 45% of points


# ---------- Pure helper (unit tested) ----------

def wait_for_frame(q, frame: int, timeout: float = 2.0):
    """Pull from a queue until data for `frame` arrives. Older frames are dropped."""
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data
        if data.frame > frame:
            raise RuntimeError(f"Sensor skipped frame {frame} (got {data.frame})")


# ---------- CARLA sensor rig ----------

class SensorRig:
    def __init__(self, world, ego, dt: float, config: SensorConfig = SensorConfig(), chase_camera: bool = False):
        """chase_camera: also attach a third-person camera behind the ego. Display only, the
        pipeline never reads it. It costs render time, so leave it off when measuring FPS."""
        self.world = world
        self.actors: List = []
        self._queues: Dict[str, queue.Queue] = {}
        self._collisions: List[str] = []
        self._lane_invasions = 0
        lib = world.get_blueprint_library()

        cam_bp = lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(config.image_width))
        cam_bp.set_attribute("image_size_y", str(config.image_height))
        cam_bp.set_attribute("fov", str(config.fov))
        self.camera = self._attach(cam_bp, CAMERA_MOUNT, ego, "camera")

        lidar_bp = lib.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", str(config.lidar_channels))
        lidar_bp.set_attribute("range", str(config.lidar_range))
        lidar_bp.set_attribute("points_per_second", str(config.lidar_points_per_second))
        lidar_bp.set_attribute("upper_fov", str(config.lidar_upper_fov))
        lidar_bp.set_attribute("lower_fov", str(config.lidar_lower_fov))
        lidar_bp.set_attribute("dropoff_general_rate", str(config.lidar_dropoff_general_rate))
        # One full 360 sweep per tick, otherwise each tick only gets part of the scene
        lidar_bp.set_attribute("rotation_frequency", str(1.0 / dt))
        self.lidar = self._attach(lidar_bp, LIDAR_MOUNT, ego, "lidar")

        self.chase = None
        if chase_camera:
            chase_bp = lib.find("sensor.camera.rgb")
            chase_bp.set_attribute("image_size_x", "960")
            chase_bp.set_attribute("image_size_y", "540")
            chase_bp.set_attribute("fov", "90")
            self.chase = self._attach(chase_bp, CHASE_MOUNT, ego, "chase")

        col = world.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        col.listen(lambda e: self._collisions.append(e.other_actor.type_id))
        self.actors.append(col)

        lane = world.spawn_actor(lib.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        lane.listen(lambda e: self._count_lane_invasion())
        self.actors.append(lane)

    def _attach(self, bp, mount, ego, name):
        actor = self.world.spawn_actor(bp, mount, attach_to=ego)
        q = queue.Queue()
        actor.listen(q.put)
        self._queues[name] = q
        self.actors.append(actor)
        return actor

    def _count_lane_invasion(self):
        self._lane_invasions += 1

    def get(self, frame: int, timeout: float = 2.0):
        """Camera image and LiDAR sweep for this frame."""
        return wait_for_frame(self._queues["camera"], frame, timeout), wait_for_frame(self._queues["lidar"], frame, timeout)

    def get_chase(self, frame: int, timeout: float = 2.0):
        """Third-person image for this frame, or None if the rig has no chase camera."""
        if self.chase is None:
            return None
        return wait_for_frame(self._queues["chase"], frame, timeout)

    def pop_events(self):
        """Collision (type_id of what we hit, or None) and lane invasion since the last call."""
        collision = self._collisions[0] if self._collisions else None
        invaded = self._lane_invasions > 0
        self._collisions.clear()
        self._lane_invasions = 0
        return collision, invaded

    def destroy(self):
        # destroy() also stops the stream. Calling stop() first only adds a CARLA warning per sensor.
        for a in self.actors:
            if a.is_alive:
                a.destroy()
        self.actors.clear()


def vehicle_speed(vehicle) -> float:
    v = vehicle.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)