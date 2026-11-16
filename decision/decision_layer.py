"""Class-aware rule-based decision layer.

Takes the list of detections for the current frame and returns one Action.
Each object gets a rule based on its class, and the most urgent action wins.
"""

from dataclasses import dataclass
from typing import List, Optional

from src.detection import Action, Detection, ObjectClass

# Higher number = more urgent. When objects call for different actions,
# the most urgent one wins. Ties go to the closest object.
PRIORITY = {
    Action.CONTINUE: 0,
    Action.FOLLOW: 1,
    Action.AVOID: 2,
    Action.YIELD: 3,
    Action.BRAKE: 4,
    Action.STOP: 5,
}


@dataclass(frozen=True)
class DecisionConfig:
    detection_range_m: float = 30.0         # ignore objects farther than this
    min_confidence: float = 0.5             # ignore low-confidence YOLO detections
    ego_half_width_m: float = 1.0           # half the ego vehicle width
    pedestrian_clearance_m: float = 2.0     # required clearance from report (2 m)
    pedestrian_yield_margin_m: float = 2.0  # extra zone where pedestrians trigger YIELD
    min_gap_m: float = 5.0                  # closer than this to a lead object = BRAKE


@dataclass(frozen=True)
class Decision:
    action: Action
    target: Optional[Detection]  # the object that caused this action
    reason: str                  # human-readable, for logs and evaluation


def decide(
    detections: List[Detection],
    adjacent_lane_clear: bool = False,
    config: DecisionConfig = DecisionConfig(),
) -> Decision:
    """Pick one action for this frame."""
    candidates = [
        _rule_for(d, adjacent_lane_clear, config)
        for d in detections
        if _is_relevant(d, config)
    ]
    candidates = [c for c in candidates if c.action != Action.CONTINUE]

    if not candidates:
        return Decision(Action.CONTINUE, None, "path clear")

    return max(candidates, key=lambda c: (PRIORITY[c.action], -c.target.distance))


def _is_relevant(d: Detection, cfg: DecisionConfig) -> bool:
    return d.confidence >= cfg.min_confidence and d.distance <= cfg.detection_range_m


def _rule_for(d: Detection, adjacent_lane_clear: bool, cfg: DecisionConfig) -> Decision:
    if d.object_class == ObjectClass.PEDESTRIAN:
        return _pedestrian_rule(d, cfg)
    if d.object_class == ObjectClass.CYCLIST:
        return _cyclist_rule(d, cfg)
    return _vehicle_rule(d, adjacent_lane_clear, cfg)


def _pedestrian_rule(d: Detection, cfg: DecisionConfig) -> Decision:
    stop_zone = cfg.ego_half_width_m + cfg.pedestrian_clearance_m
    yield_zone = stop_zone + cfg.pedestrian_yield_margin_m
    lateral = abs(d.lateral_offset)

    if lateral <= stop_zone:
        return Decision(Action.STOP, d, "pedestrian in path")
    if lateral <= yield_zone:
        return Decision(Action.YIELD, d, "pedestrian near path")
    return Decision(Action.CONTINUE, d, "pedestrian clear of path")


def _cyclist_rule(d: Detection, cfg: DecisionConfig) -> Decision:
    if not d.in_ego_lane():
        return Decision(Action.CONTINUE, d, "cyclist outside lane")
    if d.distance < cfg.min_gap_m:
        return Decision(Action.BRAKE, d, "cyclist too close")
    return Decision(Action.FOLLOW, d, "cyclist ahead in lane")


def _vehicle_rule(d: Detection, adjacent_lane_clear: bool, cfg: DecisionConfig) -> Decision:
    if not d.in_ego_lane():
        return Decision(Action.CONTINUE, d, "vehicle outside lane")

    if d.is_stopped():
        if adjacent_lane_clear and d.distance >= cfg.min_gap_m:
            return Decision(Action.AVOID, d, "stopped vehicle, adjacent lane clear")
        return Decision(Action.STOP, d, "stopped vehicle blocking lane")

    if d.distance < cfg.min_gap_m:
        return Decision(Action.BRAKE, d, "vehicle too close")
    return Decision(Action.FOLLOW, d, "vehicle ahead in lane")