from control.controller import (
    ActionFilter,
    ControlConfig,
    Controller,
    compute_command,
    follow_speed,
    needs_emergency_brake,
)
from decision.decision_layer import Decision
from src.detection import Action, Detection, ObjectClass

CFG = ControlConfig()


def target(distance=20.0, speed=0.0, cls=ObjectClass.VEHICLE):
    return Detection(cls, 0.9, (0, 0, 10, 10), distance, 0.0, speed)


def decision(action, t=None):
    return Decision(action, t, "test")


# --- compute_command ---

def test_continue_drives_at_cruise():
    cmd = compute_command(decision(Action.CONTINUE), ego_speed=5.0)
    assert cmd.target_speed == CFG.cruise_speed


def test_follow_holds_speed_at_desired_gap():
    # ego and cyclist at 4 m/s, desired gap = max(5, 2 s * 4) = 8 m
    assert abs(follow_speed(8.0, 4.0, 4.0, CFG) - 4.0) < 1e-9


def test_follow_slows_when_too_close():
    assert abs(follow_speed(6.0, 4.0, 4.0, CFG) - 3.0) < 1e-9


def test_follow_capped_at_cruise():
    assert follow_speed(30.0, 4.0, 4.0, CFG) == CFG.cruise_speed


def test_follow_never_negative():
    assert follow_speed(0.0, 0.0, 4.0, CFG) == 0.0


def test_brake_halves_speed():
    cmd = compute_command(decision(Action.BRAKE, target(3.0)), ego_speed=8.0)
    assert cmd.target_speed == 4.0


def test_yield_crawls():
    cmd = compute_command(decision(Action.YIELD, target(15.0, cls=ObjectClass.PEDESTRIAN)), ego_speed=8.0)
    assert cmd.target_speed == CFG.yield_speed


def test_stop_far_away_uses_normal_braking():
    cmd = compute_command(decision(Action.STOP, target(30.0)), ego_speed=8.33)
    assert cmd.target_speed == 0.0
    assert not cmd.emergency_brake


def test_stop_close_triggers_emergency_brake():
    cmd = compute_command(decision(Action.STOP, target(10.0)), ego_speed=8.33)
    assert cmd.emergency_brake


def test_emergency_threshold():
    # stopping distance at 8.33 m/s and 4 m/s^2 is about 8.7 m, plus 4.5 m buffer
    assert not needs_emergency_brake(14.0, 8.33, CFG)
    assert needs_emergency_brake(13.0, 8.33, CFG)


def test_avoid_requests_left_lane_change():
    cmd = compute_command(decision(Action.AVOID, target(25.0)), ego_speed=8.0)
    assert cmd.lane_change == "left"
    assert cmd.target_speed == 8.0


def test_avoid_from_standstill_still_moves():
    cmd = compute_command(decision(Action.AVOID, target(25.0)), ego_speed=0.0)
    assert cmd.target_speed == ControlConfig().avoid_min_speed


def test_avoid_never_exceeds_cruise_speed():
    cmd = compute_command(decision(Action.AVOID, target(25.0)), ego_speed=20.0)
    assert cmd.target_speed == ControlConfig().cruise_speed


# --- ActionFilter ---

def run(filter_, actions):
    return [filter_.update(decision(a, target())).action for a in actions]


def test_filter_escalates_immediately():
    assert run(ActionFilter(), [Action.CONTINUE, Action.STOP]) == [Action.CONTINUE, Action.STOP]


def test_filter_waits_before_relaxing():
    out = run(ActionFilter(release_frames=3), [Action.STOP, Action.CONTINUE, Action.CONTINUE, Action.CONTINUE])
    assert out == [Action.STOP, Action.STOP, Action.STOP, Action.CONTINUE]


def test_filter_noisy_frame_does_not_release_stop():
    out = run(ActionFilter(release_frames=3),
              [Action.STOP, Action.CONTINUE, Action.STOP, Action.CONTINUE, Action.CONTINUE])
    assert out[-1] == Action.STOP


def test_filter_avoid_needs_confirmation():
    out = run(ActionFilter(avoid_confirm_frames=3), [Action.AVOID] * 3)
    assert out == [Action.CONTINUE, Action.CONTINUE, Action.AVOID]


# --- Controller ---

def test_lane_change_requested_only_once():
    ctrl = Controller()
    cmds = [ctrl.step(decision(Action.AVOID, target(25.0)), ego_speed=8.0) for _ in range(4)]
    assert [c.lane_change for c in cmds] == [None, None, "left", None]