"""Scenario 03: slower cyclist ahead in the ego lane (docs/scenarios/03-cyclist-in-lane.md)."""

import carla

from scenarios.base import Scenario, ScenarioConfig


class CyclistInLane(Scenario):
    config = ScenarioConfig(
        name="03-cyclist-in-lane",
        town="Town03_Opt",          # plain Town03 crashes the server at -quality-level=Low
        ego_spawn_index=46,         # x=22.5 y=207.5 yaw=-0.1, 140 m straight (index is for the _Opt map)
        ego_target_speed=8.33,
        timeout_s=24.0,             # the cyclist (4 m/s from 40 m) reaches the end of the 140 m straight at 25 s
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