"""Shared data types passed between perception and decision."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class ObjectClass(str, Enum):
    PEDESTRIAN = "pedestrian"
    CYCLIST = "cyclist"
    VEHICLE = "vehicle"


class Action(str, Enum):
    CONTINUE = "continue"  # path clear, drive at target speed
    FOLLOW = "follow"      # match speed of object ahead, hold gap
    BRAKE = "brake"        # slow down
    YIELD = "yield"        # slow and wait for object to clear
    STOP = "stop"          # full stop
    AVOID = "avoid"        # lane change around obstacle


# YOLO (COCO) class IDs mapped to our object classes
COCO_TO_CLASS = {
    0: ObjectClass.PEDESTRIAN,  # person
    1: ObjectClass.CYCLIST,     # bicycle
    2: ObjectClass.VEHICLE,     # car
    3: ObjectClass.VEHICLE,     # motorcycle
    5: ObjectClass.VEHICLE,     # bus
    7: ObjectClass.VEHICLE,     # truck
}

LANE_HALF_WIDTH_M = 1.75  # half of a standard 3.5 m lane


@dataclass(frozen=True)
class Detection:
    """One detected object in the ego vehicle's frame.

    Coordinates follow CARLA: x forward, y to the right.
    """

    object_class: ObjectClass
    confidence: float                   # 0.0 to 1.0, from YOLO
    bbox: Tuple[int, int, int, int]     # (x_min, y_min, x_max, y_max) in image pixels
    distance: float                     # meters ahead of ego, from LiDAR
    lateral_offset: float               # meters from ego centerline, + = right, - = left
    speed: float                        # object speed along ego heading in m/s, 0 = stopped
    track_id: Optional[int] = None      # same object across frames, if tracking is used

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.distance < 0:
            raise ValueError(f"distance must be >= 0, got {self.distance}")

    def in_ego_lane(self, half_width: float = LANE_HALF_WIDTH_M) -> bool:
        """True if the object is laterally inside the ego lane."""
        return abs(self.lateral_offset) <= half_width

    def is_stopped(self, threshold: float = 0.5) -> bool:
        """True if the object is effectively stationary."""
        return abs(self.speed) < threshold