from decision.decision_layer import decide
from src.detection import Action, Detection, ObjectClass


def make(object_class, distance=20.0, lateral_offset=0.0, speed=0.0, confidence=0.9):
    return Detection(
        object_class=object_class,
        confidence=confidence,
        bbox=(0, 0, 10, 10),
        distance=distance,
        lateral_offset=lateral_offset,
        speed=speed,
    )


# --- Basics ---

def test_no_detections_continues():
    assert decide([]).action == Action.CONTINUE


def test_low_confidence_ignored():
    d = make(ObjectClass.PEDESTRIAN, confidence=0.2)
    assert decide([d]).action == Action.CONTINUE


def test_out_of_range_ignored():
    d = make(ObjectClass.PEDESTRIAN, distance=50.0)
    assert decide([d]).action == Action.CONTINUE


# --- Decision boundary cases ---

def test_confidence_cutoff_is_inclusive():
    at_cutoff = make(ObjectClass.PEDESTRIAN, confidence=0.5)
    below_cutoff = make(ObjectClass.PEDESTRIAN, confidence=0.49)

    assert decide([at_cutoff]).action == Action.STOP
    assert decide([below_cutoff]).action == Action.CONTINUE


def test_detection_range_cutoff_is_inclusive():
    at_cutoff = make(ObjectClass.PEDESTRIAN, distance=30.0)
    beyond_cutoff = make(ObjectClass.PEDESTRIAN, distance=30.01)

    assert decide([at_cutoff]).action == Action.STOP
    assert decide([beyond_cutoff]).action == Action.CONTINUE


def test_pedestrian_clearance_boundaries():
    stop_boundary = make(ObjectClass.PEDESTRIAN, lateral_offset=3.0)
    yield_boundary = make(ObjectClass.PEDESTRIAN, lateral_offset=5.0)
    outside_yield_zone = make(ObjectClass.PEDESTRIAN, lateral_offset=5.01)

    assert decide([stop_boundary]).action == Action.STOP
    assert decide([yield_boundary]).action == Action.YIELD
    assert decide([outside_yield_zone]).action == Action.CONTINUE


def test_cyclist_minimum_gap_boundary():
    at_gap = make(ObjectClass.CYCLIST, distance=5.0, speed=4.0)
    below_gap = make(ObjectClass.CYCLIST, distance=4.99, speed=4.0)

    assert decide([at_gap]).action == Action.FOLLOW
    assert decide([below_gap]).action == Action.BRAKE


def test_stopped_vehicle_minimum_gap_boundary():
    at_gap = make(ObjectClass.VEHICLE, distance=5.0, speed=0.0)
    below_gap = make(ObjectClass.VEHICLE, distance=4.99, speed=0.0)

    assert decide([at_gap], adjacent_lane_clear=True).action == Action.AVOID
    assert decide([below_gap], adjacent_lane_clear=True).action == Action.STOP


def test_moving_vehicle_minimum_gap_boundary():
    at_gap = make(ObjectClass.VEHICLE, distance=5.0, speed=8.0)
    below_gap = make(ObjectClass.VEHICLE, distance=4.99, speed=8.0)

    assert decide([at_gap]).action == Action.FOLLOW
    assert decide([below_gap]).action == Action.BRAKE


# --- Scenario 01: Pedestrian crosswalk ---

def test_pedestrian_in_path_stops():
    d = make(ObjectClass.PEDESTRIAN, lateral_offset=1.0)
    assert decide([d]).action == Action.STOP


def test_pedestrian_on_curb_yields():
    d = make(ObjectClass.PEDESTRIAN, lateral_offset=4.0)
    assert decide([d]).action == Action.YIELD


def test_pedestrian_far_from_path_continues():
    d = make(ObjectClass.PEDESTRIAN, lateral_offset=8.0)
    assert decide([d]).action == Action.CONTINUE


# --- Scenario 02: Stopped car ahead ---

def test_stopped_car_adjacent_clear_avoids():
    d = make(ObjectClass.VEHICLE, distance=25.0, speed=0.0)
    assert decide([d], adjacent_lane_clear=True).action == Action.AVOID


def test_stopped_car_adjacent_blocked_stops():
    d = make(ObjectClass.VEHICLE, distance=25.0, speed=0.0)
    assert decide([d], adjacent_lane_clear=False).action == Action.STOP


def test_stopped_car_too_close_to_change_lanes_stops():
    d = make(ObjectClass.VEHICLE, distance=3.0, speed=0.0)
    assert decide([d], adjacent_lane_clear=True).action == Action.STOP


def test_moving_car_ahead_follows():
    d = make(ObjectClass.VEHICLE, distance=20.0, speed=8.0)
    assert decide([d]).action == Action.FOLLOW


# --- Scenario 03: Cyclist in lane ---

def test_cyclist_ahead_follows():
    d = make(ObjectClass.CYCLIST, distance=15.0, speed=4.0)
    assert decide([d]).action == Action.FOLLOW


def test_cyclist_too_close_brakes():
    d = make(ObjectClass.CYCLIST, distance=3.0, speed=4.0)
    assert decide([d]).action == Action.BRAKE


def test_cyclist_outside_lane_continues():
    d = make(ObjectClass.CYCLIST, distance=15.0, lateral_offset=3.0, speed=4.0)
    assert decide([d]).action == Action.CONTINUE


# --- Multiple objects ---

def test_most_urgent_action_wins():
    car = make(ObjectClass.VEHICLE, distance=20.0, speed=8.0)       # FOLLOW
    ped = make(ObjectClass.PEDESTRIAN, distance=25.0)               # STOP
    assert decide([car, ped]).action == Action.STOP


def test_closest_object_wins_tie():
    far = make(ObjectClass.PEDESTRIAN, distance=25.0)
    near = make(ObjectClass.PEDESTRIAN, distance=10.0)
    result = decide([far, near])
    assert result.action == Action.STOP
    assert result.target.distance == 10.0