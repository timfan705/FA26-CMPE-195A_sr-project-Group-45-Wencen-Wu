from types import SimpleNamespace

from scenarios import SCENARIOS
from scenarios.base import angle_diff_deg, is_straight
from scenarios.cyclist_in_lane import CyclistInLane
from scenarios.pedestrian_crosswalk import PedestrianCrosswalk
from scenarios.stopped_car_ahead import StoppedCarAhead


class FakeWaypoint:
    """Chain of waypoints 5 m apart with the given headings."""

    def __init__(self, yaws, i=0, junction_at=None):
        self.yaws, self.i, self.junction_at = yaws, i, junction_at
        self.transform = SimpleNamespace(rotation=SimpleNamespace(yaw=yaws[i]))
        self.is_junction = i == junction_at

    def next(self, distance):
        if self.i + 1 >= len(self.yaws):
            return []
        return [FakeWaypoint(self.yaws, self.i + 1, self.junction_at)]


# --- Geometry helpers ---

def test_angle_diff_simple():
    assert angle_diff_deg(90, 80) == 10


def test_angle_diff_wraps_around():
    assert angle_diff_deg(10, 350) == 20
    assert angle_diff_deg(-170, 170) == 20


def test_straight_road():
    assert is_straight(FakeWaypoint([90.0] * 25), length_m=100.0)


def test_curving_road_not_straight():
    yaws = [90.0 + i for i in range(25)]  # turns 1 degree every 5 m
    assert not is_straight(FakeWaypoint(yaws), length_m=100.0)


def test_road_ends_early_not_straight():
    assert not is_straight(FakeWaypoint([90.0] * 5), length_m=100.0)


def test_junction_not_straight():
    assert not is_straight(FakeWaypoint([90.0] * 25, junction_at=6), length_m=100.0)


# --- Configs match docs/scenarios specs ---

def test_registry_has_all_scenarios():
    assert set(SCENARIOS) == {
        "01-pedestrian-crosswalk",
        "02-stopped-car-ahead",
        "02b-stopped-car-adjacent-blocked",
        "03-cyclist-in-lane",
    }


def test_pedestrian_spec_values():
    assert PedestrianCrosswalk.config.ego_target_speed == 8.33
    assert PedestrianCrosswalk.crossing_distance_m == 50.0
    assert PedestrianCrosswalk.trigger_distance_m == 25.0
    assert PedestrianCrosswalk.walk_speed == 1.4


def test_stopped_car_spec_values():
    assert StoppedCarAhead.stopped_distance_m == 60.0
    assert not StoppedCarAhead.block_left_lane
    assert SCENARIOS["02b-stopped-car-adjacent-blocked"].block_left_lane


def test_cyclist_spec_values():
    assert CyclistInLane.cyclist_distance_m == 40.0
    assert CyclistInLane.cyclist_speed == 4.0