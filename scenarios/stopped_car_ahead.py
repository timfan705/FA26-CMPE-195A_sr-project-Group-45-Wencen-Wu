"""Scenario 02: stopped car blocking the ego lane (docs/scenarios/02-stopped-car-ahead.md).

02  : adjacent left lane clear, ego may change lanes
02b : a car drives beside the ego in the left lane, so the ego has to stop first
Needs a spawn point with a same-direction left lane: find_spawns --left-lane
"""

import carla

from perception.adjacent_lane import left_lane_change_allowed
from scenarios.base import Scenario, ScenarioConfig


class StoppedCarAhead(Scenario):
    config = ScenarioConfig(
        name="02-stopped-car-ahead",
        town="Town03",
        ego_spawn_index=0,          # TBD: pick with scenarios.find_spawns --left-lane
        ego_target_speed=8.33,
        timeout_s=30.0,
    )
    stopped_distance_m = 60.0
    block_left_lane = False

    def setup(self, ego):
        start = self._start_waypoint()
        if not left_lane_change_allowed(start):
            raise RuntimeError(f"{self.config.name}: spawn point has no usable left lane")

        self.key_actor = self._spawn("vehicle.audi.a2", self._waypoint_ahead(self.stopped_distance_m).transform)
        self.key_actor.apply_control(carla.VehicleControl(hand_brake=True))

        if self.block_left_lane:
            left = start.get_left_lane()
            self._blocker = self._spawn("vehicle.lincoln.mkz_2020", left.transform)

    def tick(self, ego):
        if self.block_left_lane and not self.started:
            # local frame: x forward. Keeps pace with the ego's target speed.
            self._blocker.enable_constant_velocity(carla.Vector3D(x=self.config.ego_target_speed, y=0.0, z=0.0))
            self.started = True


class StoppedCarAdjacentBlocked(StoppedCarAhead):
    config = ScenarioConfig(
        name="02b-stopped-car-adjacent-blocked",
        town="Town03",
        ego_spawn_index=0,          # TBD: same spawn as 02
        ego_target_speed=8.33,
        timeout_s=40.0,
    )
    block_left_lane = True