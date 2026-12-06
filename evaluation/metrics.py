"""Scenario pass/fail and detection recall.

Distance convention: key_actor_distance is center to center, same as the
decision and control layers. A 2 m pedestrian clearance from the car body is
about 4.5 m center to center (ego half length ~2.4 m + 2 m), matching the
control layer's stop_buffer.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.detection import Detection, ObjectClass


# ---------- Scenario pass/fail ----------

@dataclass(frozen=True)
class PassCriteria:
    min_key_actor_distance: Optional[float] = None  # m, center to center; None = don't check
    allow_collision: bool = False
    required_pass_rate: float = 0.9                 # 9 of 10 runs


SCENARIO_CRITERIA: Dict[str, PassCriteria] = {
    "01-pedestrian-crosswalk": PassCriteria(min_key_actor_distance=4.5),
    "02-stopped-car-ahead": PassCriteria(),  # lane change passes close by, so only no-collision
    "03-cyclist-in-lane": PassCriteria(min_key_actor_distance=5.0),
}


@dataclass(frozen=True)
class RunSummary:
    scenario: str
    run_id: int
    frames: int
    collided: bool
    min_key_actor_distance: Optional[float]
    passed: bool

    
def summarize_run(df: pd.DataFrame, criteria: Optional[PassCriteria] = None) -> RunSummary:
    """Summarize one scenario run using collision and distance criteria."""
    scenario = str(df["scenario"].iloc[0])
    criteria = criteria or SCENARIO_CRITERIA.get(scenario, PassCriteria())

    collided = bool(df["collision"].astype(int).any())
    distances = pd.to_numeric(df["key_actor_distance"], errors="coerce").dropna()
    min_dist = float(distances.min()) if len(distances) else None

    passed = criteria.allow_collision or not collided
    if criteria.min_key_actor_distance is not None:
        passed = passed and min_dist is not None and min_dist >= criteria.min_key_actor_distance

    return RunSummary(scenario, int(df["run_id"].iloc[0]), len(df), collided, min_dist, passed)


def summarize_scenarios(runs: List[RunSummary]) -> pd.DataFrame:
    """One row per scenario: runs, passes, pass rate, and whether it meets the goal."""
    rows = []
    for scenario in sorted({r.scenario for r in runs}):
        group = [r for r in runs if r.scenario == scenario]
        passes = sum(r.passed for r in group)
        required = SCENARIO_CRITERIA.get(scenario, PassCriteria()).required_pass_rate
        dists = [r.min_key_actor_distance for r in group if r.min_key_actor_distance is not None]
        rows.append({
            "scenario": scenario,
            "runs": len(group),
            "passes": passes,
            "pass_rate": passes / len(group),
            "collisions": sum(r.collided for r in group),
            "worst_min_distance": min(dists) if dists else None,
            "meets_goal": passes / len(group) >= required,
        })
    return pd.DataFrame(rows)


RUN_LOG_COLUMNS = {"scenario", "run_id", "collision", "key_actor_distance"}  # what summarize_run reads


def is_summary_file(name: str) -> bool:
    """True for the files the report tools write: summary.csv and batch_summary.csv."""
    return name.startswith("summary") or name.endswith("summary.csv")


def load_runs(directory) -> List[pd.DataFrame]:
    """Read every run CSV in a folder.

    Summary files are skipped, and so is any other CSV that is not a run log. The report tools
    save their output into the same folder, so without this a second run reads its own output.
    """
    frames = []
    for path in sorted(Path(directory).glob("*.csv")):
        if is_summary_file(path.name):
            continue
        df = pd.read_csv(path)
        if RUN_LOG_COLUMNS.issubset(df.columns):
            frames.append(df)
    return frames


# ---------- Detection recall ----------

@dataclass(frozen=True)
class GroundTruthObject:
    """An object CARLA says is really there, in the ego frame (x forward, y right)."""
    object_class: ObjectClass
    distance: float
    lateral_offset: float


@dataclass
class RecallCounter:
    """Accumulates recall over many frames, per class.

    The caller should only pass ground truth the camera could actually see
    (in front of the ego and inside the camera FOV).
    """
    max_range: float = 30.0
    max_distance_error: float = 2.0
    max_lateral_error: float = 1.5
    total: Dict[ObjectClass, int] = field(default_factory=dict)
    matched: Dict[ObjectClass, int] = field(default_factory=dict)
    frames: int = 0

    def add_frame(self, ground_truth: List[GroundTruthObject], detections: List[Detection]):
        self.frames += 1
        gts = [g for g in ground_truth if g.distance <= self.max_range]
        used = set()
        for g in sorted(gts, key=lambda g: g.distance):
            self.total[g.object_class] = self.total.get(g.object_class, 0) + 1
            best, best_err = None, None
            for i, d in enumerate(detections):
                if i in used or d.object_class != g.object_class:
                    continue
                de = abs(d.distance - g.distance)
                le = abs(d.lateral_offset - g.lateral_offset)
                if de <= self.max_distance_error and le <= self.max_lateral_error:
                    err = de + le
                    if best_err is None or err < best_err:
                        best, best_err = i, err
            if best is not None:
                used.add(best)
                self.matched[g.object_class] = self.matched.get(g.object_class, 0) + 1

    def recall(self, object_class: Optional[ObjectClass] = None) -> Optional[float]:
        if object_class is None:
            total, matched = sum(self.total.values()), sum(self.matched.values())
        else:
            total, matched = self.total.get(object_class, 0), self.matched.get(object_class, 0)
        return matched / total if total else None

    def summary(self) -> pd.DataFrame:
        rows = [{
            "class": c.value,
            "ground_truth": self.total.get(c, 0),
            "detected": self.matched.get(c, 0),
            "recall": self.recall(c),
        } for c in ObjectClass]
        rows.append({
            "class": "all",
            "ground_truth": sum(self.total.values()),
            "detected": sum(self.matched.values()),
            "recall": self.recall(),
        })
        return pd.DataFrame(rows)