r"""Apply ControlCommands to the ego vehicle with CARLA's BasicAgent.

Desktop only. Needs CARLA's `agents` package on PYTHONPATH:
    set PYTHONPATH=%PYTHONPATH%;C:\CARLA_0.9.16\PythonAPI\carla
Not unit tested; verify on the desktop.
"""

from itertools import islice

import carla

from control.controller import ControlCommand

MS_TO_KMH = 3.6
MIN_LANE_CHANGE_PLAN_SPEED = 4.0  # m/s, matches ControlConfig.avoid_min_speed

# Gains for BasicAgent's speed PID (error in km/h, output is throttle or brake).
# CARLA's default K_P of 1.0 hunts at cruise: measured Dec 2 on the Tesla Model 3, throttle swung
# between 0.75 and brake 0.30 about 4 times a second and speed saw-toothed 8.00 to 8.42 m/s, which
# shows as the car surging. The hunting starts between K_P 0.7 and 0.8 at cruise. FOLLOW adds its
# own feedback on ego speed (the gap target and the lead-speed estimate both depend on it), which
# roughly doubles the loop gain, so 0.5 was smooth at cruise but still jittered while following.
# At 0.3 the cruise throttle holds steady (0.39 to 0.41, speed within 0.01 m/s) and the worst
# tick-to-tick acceleration while following a cyclist halves (2.8 to 1.5 m/s^2). The cost is that
# cruise settles about 0.35 m/s under the target (7.98 for 8.33).
SPEED_PID = {"K_P": 0.3, "K_I": 0.05, "K_D": 0.0, "dt": 0.05}


class CarlaDriver:
    def __init__(self, ego_vehicle, destination=None):
        from agents.navigation.basic_agent import BasicAgent  # only exists on the CARLA machine

        self.vehicle = ego_vehicle
        self.agent = BasicAgent(ego_vehicle, opt_dict={"longitudinal_control_dict": dict(SPEED_PID)})

        # Our perception + decision layer handle obstacles. Turn off the agent's
        # built-in ground-truth checks so it never brakes for us.
        self.agent.ignore_vehicles(True)
        self.agent.ignore_traffic_lights(True)
        self.agent.ignore_stop_signs(True)

        if destination is not None:
            self.agent.set_destination(destination)

    def _start_lane_change(self, direction: str):
        """Plan a lane change: 2 s to move over, then 10 s of route in the new lane.

        BasicAgent.lane_change() sizes the route from the current speed, so from a standstill
        (stopped behind the obstacle) the route has zero length. This does the same thing with
        a floor on the speed used for planning.
        """
        speed = max(self.vehicle.get_velocity().length(), MIN_LANE_CHANGE_PLAN_SPEED)
        here = self.vehicle.get_world().get_map().get_waypoint(self.vehicle.get_location())
        path = self.agent._generate_lane_change_path(here, direction, 0.0, 10.0 * speed, 2.0 * speed, False, 1, 2.0)
        if not path:
            print("WARNING: no lane change path found, staying in lane")
            return
        self.agent.set_global_plan(path)

    def _resume_lane_following(self):
        from agents.navigation.local_planner import RoadOption

        here = self.vehicle.get_world().get_map().get_waypoint(self.vehicle.get_location())
        self.agent.set_global_plan([(here, RoadOption.LANEFOLLOW)], stop_waypoint_creation=False)

    def planned_route(self, max_points: int = 40):
        """World (x, y, z) of the next waypoints the agent plans to drive through, nearest first. For display."""
        plan = self.agent.get_local_planner().get_plan()
        return [(wp.transform.location.x, wp.transform.location.y, wp.transform.location.z)
                for wp, _ in islice(plan, max_points)]

    def apply(self, cmd: ControlCommand) -> carla.VehicleControl:
        if cmd.lane_change:
            self._start_lane_change(cmd.lane_change)

        self.agent.set_target_speed(cmd.target_speed * MS_TO_KMH)
        control = self.agent.run_step()  # steering from the route, throttle/brake from the PID

        if self.agent.done():
            # lane_change() installs a fixed route. When it runs out the agent brakes to a stop,
            # so hand it back to open-ended lane following from where the car is now.
            self._resume_lane_following()
            control = self.agent.run_step()

        if cmd.emergency_brake:
            control.throttle = 0.0
            control.brake = 1.0
        elif cmd.target_speed <= 0.0:
            control.throttle = 0.0
            control.brake = max(control.brake, 0.5)  # hold the car still

        self.vehicle.apply_control(control)
        return control