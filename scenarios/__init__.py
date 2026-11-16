"""Scripted test scenarios, looked up by name."""

from scenarios.cyclist_in_lane import CyclistInLane
from scenarios.pedestrian_crosswalk import PedestrianCrosswalk
from scenarios.stopped_car_ahead import StoppedCarAdjacentBlocked, StoppedCarAhead

SCENARIOS = {
    cls.config.name: cls
    for cls in [PedestrianCrosswalk, StoppedCarAhead, StoppedCarAdjacentBlocked, CyclistInLane]
}