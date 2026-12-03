"""Control layer: turn the decision layer's Action into a driving command.

Everything here is pure logic and unit tested. control/carla_driver.py applies
the commands to the ego vehicle in CARLA (desktop only).

Units: meters, m/s, seconds. Distances are measured from the ego vehicle center.
"""

from dataclasses import dataclass, replace
from typing import Optional

from decision.decision_layer import PRIORITY, Decision
from src.detection import Action


@dataclass(frozen=True)
class ControlConfig:
    cruise_speed: float = 8.33         # m/s (30 km/h), from the scenario specs
    yield_speed: float = 2.0           # m/s, crawl while a pedestrian is near the path
    brake_factor: float = 0.5          # BRAKE: aim for this fraction of current speed
    follow_time_gap: float = 2.0       # s, desired time gap to a lead object
    min_gap: float = 5.0               # m, never aim closer than this when following
    follow_gain: float = 0.5           # 1/s, how hard to correct gap error
    comfort_decel: float = 4.0         # m/s^2, normal braking
    stop_buffer: float = 4.5           # m, ego half length (~2.4) + 2 m pedestrian clearance
    release_frames: int = 3            # frames a calmer action must hold before we relax
    avoid_confirm_frames: int = 3      # frames AVOID must hold before starting a lane change
    avoid_min_speed: float = 4.0       # m/s, slowest speed commanded during a lane change


@dataclass(frozen=True)
class ControlCommand:
    action: Action
    target_speed: float                # m/s
    lane_change: Optional[str] = None  # "left" or None
    emergency_brake: bool = False      # full brake, skip the speed controller


# ---------- Pure helpers ----------

def stopping_distance(speed: float, decel: float) -> float:
    return speed ** 2 / (2.0 * decel)


def needs_emergency_brake(distance: float, ego_speed: float, cfg: ControlConfig) -> bool:
    """True if normal braking can't stop the car with the required buffer."""
    available = distance - cfg.stop_buffer
    return stopping_distance(ego_speed, cfg.comfort_decel) >= available


def follow_speed(gap: float, lead_speed: float, ego_speed: float, cfg: ControlConfig) -> float:
    """Match the lead object's speed and close or open the gap toward the desired gap."""
    desired = max(cfg.min_gap, cfg.follow_time_gap * ego_speed)
    v = lead_speed + cfg.follow_gain * (gap - desired)
    return float(min(cfg.cruise_speed, max(0.0, v)))


def compute_command(decision: Decision, ego_speed: float, cfg: ControlConfig = ControlConfig()) -> ControlCommand:
    """Map one decision to a command. No memory between frames."""
    a, t = decision.action, decision.target

    if a == Action.FOLLOW and t is not None:
        return ControlCommand(a, follow_speed(t.distance, t.speed, ego_speed, cfg))
    if a == Action.BRAKE:
        return ControlCommand(a, ego_speed * cfg.brake_factor)
    if a == Action.YIELD:
        return ControlCommand(a, min(cfg.yield_speed, cfg.cruise_speed))
    if a == Action.STOP:
        emergency = t is not None and needs_emergency_brake(t.distance, ego_speed, cfg)
        return ControlCommand(a, 0.0, emergency_brake=emergency)
    if a == Action.AVOID:
        # Hold the current speed through the lane change, but never ask for less than
        # avoid_min_speed: after stopping behind the obstacle, "current speed" is zero.
        speed = min(cfg.cruise_speed, max(ego_speed, cfg.avoid_min_speed))
        return ControlCommand(a, speed, lane_change="left")
    return ControlCommand(Action.CONTINUE, cfg.cruise_speed)


# ---------- Stateful pieces ----------

class ActionFilter:
    """Smooths the action stream from the decision layer.

    - More urgent actions apply immediately (safety first).
    - Calmer actions apply only after holding for release_frames in a row,
      so one noisy frame can't release a STOP.
    - AVOID must hold for avoid_confirm_frames in a row, since a lane change
      is hard to undo (also covers the tracker's first-frame speed = 0).
    """

    def __init__(self, release_frames: int = 3, avoid_confirm_frames: int = 3):
        self.release_frames = release_frames
        self.avoid_confirm_frames = avoid_confirm_frames
        self.current = Decision(Action.CONTINUE, None, "start")
        self._pending: Optional[Action] = None
        self._count = 0

    def update(self, decision: Decision) -> Decision:
        new, cur = decision.action, self.current.action

        if new == self._pending:
            self._count += 1
        else:
            self._pending, self._count = new, 1

        if new == cur:
            self.current = decision  # same action, refresh target and reason
        elif new == Action.AVOID:
            if self._count >= self.avoid_confirm_frames:
                self.current = decision
        elif PRIORITY[new] > PRIORITY[cur]:
            self.current = decision  # escalate right away
        elif self._count >= self.release_frames:
            self.current = decision  # relax once it has held

        return self.current


class Controller:
    """Per-tick entry point: Decision in, ControlCommand out."""

    def __init__(self, config: ControlConfig = ControlConfig()):
        self.cfg = config
        self.filter = ActionFilter(config.release_frames, config.avoid_confirm_frames)
        self._last_action: Optional[Action] = None

    def step(self, decision: Decision, ego_speed: float) -> ControlCommand:
        filtered = self.filter.update(decision)
        cmd = compute_command(filtered, ego_speed, self.cfg)

        # Only request the lane change on the first AVOID frame
        if cmd.lane_change and self._last_action == Action.AVOID:
            cmd = replace(cmd, lane_change=None)

        self._last_action = cmd.action
        return cmd