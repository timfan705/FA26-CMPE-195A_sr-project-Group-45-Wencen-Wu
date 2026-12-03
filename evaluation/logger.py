"""Write one CSV row per simulation tick for a single scenario run.

One file per run, e.g. results/runs/01-pedestrian-crosswalk_run03.csv
Ground-truth columns (key_actor_distance, collision) come from CARLA, not from
our perception, so the metrics measure what actually happened.
"""

import csv
from pathlib import Path
from typing import Optional

FIELDS = [
    "scenario",
    "run_id",
    "frame",
    "time_s",
    "ego_speed",
    "decision_action",
    "command_action",
    "target_speed",
    "reason",
    "target_class",
    "target_distance",
    "key_actor_distance",
    "collision",
    "collision_with",
    "lane_invasion",
]


class RunLogger:
    """Write per-tick CSV data for one scenario run."""

    def __init__(self, path, scenario: str, run_id: int):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.scenario = scenario
        self.run_id = run_id
        self._file = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(
        self,
        frame: int,
        time_s: float,
        ego_speed: float,
        decision,
        command,
        key_actor_distance: Optional[float] = None,
        collision_with: Optional[str] = None,
        lane_invasion: bool = False,
    ):
        """Append one simulation tick to the CSV file."""
        target = decision.target
        self._writer.writerow({
            "scenario": self.scenario,
            "run_id": self.run_id,
            "frame": frame,
            "time_s": round(time_s, 3),
            "ego_speed": round(ego_speed, 3),
            "decision_action": decision.action.value,
            "command_action": command.action.value,
            "target_speed": round(command.target_speed, 3),
            "reason": decision.reason,
            "target_class": target.object_class.value if target else "",
            "target_distance": round(target.distance, 3) if target else "",
            "key_actor_distance": (
                round(key_actor_distance, 3)
                if key_actor_distance is not None
                else ""
            ),
            "collision": int(collision_with is not None),
            "collision_with": collision_with or "",
            "lane_invasion": int(lane_invasion),
        })

    def close(self):
        """Close the run log file."""
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()