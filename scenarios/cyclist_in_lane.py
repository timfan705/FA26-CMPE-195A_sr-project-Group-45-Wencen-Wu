"""Scenario 03: slower cyclist ahead in the ego lane (docs/scenarios/03-cyclist-in-lane.md)."""

import carla

from scenarios.base import Scenario, ScenarioConfig


class CyclistInLane(Scenario):
    config = ScenarioConfig(
        name="03-cyclist-in-lane",
        town="Town03",
        ego_spawn_index=0,          # TBD: pick with scenarios.find_spawns
        ego_target_speed=8.33,
        timeout_s=40.0,
    )
    cyclist_distance_m = 40.0
    cyclist_speed = 4.0             # m/s, about 15 km/h

    def setup(self, ego):
        self.key_actor = self._spawn("vehicle.bh.crossbike", self._waypoint_ahead(self.cyclist_distance_m).transform)

    def tick(self, ego):
        if not self.started:
            # local frame: x forward. Constant velocity goes straight, so use a straight road.
            self.key_actor.enable_constant_velocity(carla.Vector3D(x=self.cyclist_speed, y=0.0, z=0.0))
            self.started = True