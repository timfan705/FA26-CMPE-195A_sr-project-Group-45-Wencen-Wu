r"""Apply ControlCommands to the ego vehicle with CARLA's BasicAgent.

Desktop only. Needs CARLA's `agents` package on PYTHONPATH:
    set PYTHONPATH=%PYTHONPATH%;C:\CARLA_0.9.16\PythonAPI\carla
Not unit tested; verify on the desktop.
"""

import carla

from control.controller import ControlCommand

MS_TO_KMH = 3.6


class CarlaDriver:
    def __init__(self, ego_vehicle, destination=None):
        from agents.navigation.basic_agent import BasicAgent  # only exists on the CARLA machine

        self.vehicle = ego_vehicle
        self.agent = BasicAgent(ego_vehicle)

        # Our perception + decision layer handle obstacles. Turn off the agent's
        # built-in ground-truth checks so it never brakes for us.
        self.agent.ignore_vehicles(True)
        self.agent.ignore_traffic_lights(True)
        self.agent.ignore_stop_signs(True)

        if destination is not None:
            self.agent.set_destination(destination)

    def apply(self, cmd: ControlCommand) -> carla.VehicleControl:
        if cmd.lane_change:
            # other_lane_time keeps the planned route going in the new lane for a while
            self.agent.lane_change(cmd.lane_change, other_lane_time=10)

        self.agent.set_target_speed(cmd.target_speed * MS_TO_KMH)
        control = self.agent.run_step()  # steering from the route, throttle/brake from the PID

        if cmd.emergency_brake:
            control.throttle = 0.0
            control.brake = 1.0
        elif cmd.target_speed <= 0.0:
            control.throttle = 0.0
            control.brake = max(control.brake, 0.5)  # hold the car still

        self.vehicle.apply_control(control)
        return control