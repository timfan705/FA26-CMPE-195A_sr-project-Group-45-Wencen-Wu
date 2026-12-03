"""Base class and helpers for scripted test scenarios.

Actors are placed relative to the ego's starting waypoint, so scenarios don't
depend on hard-coded map coordinates. Only the town and ego spawn index are
map-specific: pick them on the desktop with `python -m scenarios.find_spawns`.

Distances are center to center, in meters. Speeds in m/s.
"""

from dataclasses import dataclass
from typing import List, Optional

import carla


@dataclass(frozen=True)
class ScenarioConfig:
    name: str                 # matches docs/scenarios/<name>.md and the evaluation criteria
    town: str
    ego_spawn_index: int      # index into world.get_map().get_spawn_points(); TBD on desktop
    ego_target_speed: float   # m/s
    timeout_s: float          # end the run after this long


# ---------- Pure helpers (unit tested) ----------

def angle_diff_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two headings, handling wrap-around."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def is_straight(waypoint, length_m: float = 100.0, step_m: float = 5.0, max_yaw_change_deg: float = 5.0) -> bool:
    """True if the road ahead stays straight and junction-free for length_m."""
    start_yaw = waypoint.transform.rotation.yaw
    wp, travelled = waypoint, 0.0
    while travelled < length_m:
        nxt = wp.next(step_m)
        if not nxt:
            return False
        wp = nxt[0]
        travelled += step_m
        if wp.is_junction or angle_diff_deg(wp.transform.rotation.yaw, start_yaw) > max_yaw_change_deg:
            return False
    return True


# ---------- CARLA scenario base ----------

class Scenario:
    config: ScenarioConfig
    # carla.MapLayer values to switch off before the run. Only layered (_Opt) maps support this.
    hidden_map_layers: tuple = ()

    def __init__(self, world):
        self.world = world
        self.map = world.get_map()
        self.actors: List = []
        self.key_actor = None       # the actor the pass criteria measure distance to
        self.started = False
        self.ego_spawn = self.map.get_spawn_points()[self.config.ego_spawn_index]

    # --- override these ---

    def setup(self, ego):
        """Spawn scenario actors. Called once after the ego is spawned."""
        raise NotImplementedError

    def tick(self, ego):
        """Called every simulation tick. Use it to trigger actor behavior."""

    # --- shared ---

    def spawn_ego(self, blueprint_id: str = "vehicle.tesla.model3"):
        bp = self.world.get_blueprint_library().find(blueprint_id)
        bp.set_attribute("role_name", "hero")
        ego = self.world.spawn_actor(bp, self.ego_spawn)
        self.actors.append(ego)
        return ego

    def key_actor_distance(self, ego) -> Optional[float]:
        if self.key_actor is None:
            return None
        return ego.get_location().distance(self.key_actor.get_location())

    def cleanup(self):
        for actor in reversed(self.actors):
            if actor.is_alive:
                actor.destroy()
        self.actors.clear()

    def _start_waypoint(self):
        # Use the spawn transform: in sync mode the ego's location isn't valid until after a tick
        return self.map.get_waypoint(self.ego_spawn.location)

    def _waypoint_ahead(self, distance_m: float):
        nxt = self._start_waypoint().next(distance_m)
        if not nxt:
            raise RuntimeError(f"{self.config.name}: road ends before {distance_m} m")
        return nxt[0]

    def _spawn(self, blueprint_id: str, transform, lift_m: float = 0.5):
        bp = self.world.get_blueprint_library().find(blueprint_id)
        loc = transform.location
        lifted = carla.Transform(carla.Location(x=loc.x, y=loc.y, z=loc.z + lift_m), transform.rotation)
        actor = self.world.try_spawn_actor(bp, lifted)
        if actor is None:
            raise RuntimeError(f"{self.config.name}: could not spawn {blueprint_id} at {lifted.location}")
        self.actors.append(actor)
        return actor