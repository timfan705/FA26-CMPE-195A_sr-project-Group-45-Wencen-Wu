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
        town="Town03_Opt",          # plain Town03 crashes the server at -quality-level=Low
        ego_spawn_index=46,         # x=22.5 y=207.5 yaw=-0.1, 140 m straight, left lane (index is for the _Opt map)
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
            self._blocker_agent = None

    def tick(self, ego):
        if not self.block_left_lane:
            return
        if self._blocker_agent is None:
            # Built here, not in setup(): in sync mode the blocker's location is only valid after a tick.
            # It needs a real driver. With enable_constant_velocity it has no steering, so at the end
            # of the straight it drove on into a pole.
            from agents.navigation.basic_agent import BasicAgent  # only exists on the CARLA machine

            self._blocker_agent = BasicAgent(self._blocker, target_speed=self.config.ego_target_speed * 3.6)
            self._blocker_agent.ignore_vehicles(True)
            self._blocker_agent.ignore_traffic_lights(True)
            self._blocker_agent.ignore_stop_signs(True)
            self.started = True
        self._blocker.apply_control(self._blocker_agent.run_step())


class StoppedCarAdjacentBlocked(StoppedCarAhead):
    config = ScenarioConfig(
        name="02b-stopped-car-adjacent-blocked",
        town="Town03_Opt",
        ego_spawn_index=46,         # same spawn as 02
        ego_target_speed=8.33,
        timeout_s=40.0,
    )
    block_left_lane = True