"""Track detections across frames to assign IDs and estimate speed.

Speed is the object's speed along the ego heading (m/s), estimated as:
    ego_speed + (change in distance) / (elapsed time)
"""

from dataclasses import dataclass, replace
from typing import List

import numpy as np

from src.detection import Detection


@dataclass
class _Track:
    track_id: int
    detection: Detection   # last matched detection
    speed: float
    hits: int = 1          # frames this track has been matched
    missed: int = 0        # consecutive frames without a match


class Tracker:
    def __init__(self, dt: float, max_match_dist: float = 2.0, max_missed: int = 3, smoothing: float = 0.5):
        """
        dt: seconds between frames (fixed_delta_seconds in sync mode)
        max_match_dist: max meters between predicted and detected position to count as the same object
        max_missed: frames a track survives without a match before it's dropped
        smoothing: weight of the newest speed estimate (1.0 = no smoothing)
        """
        self.dt = dt
        self.max_match_dist = max_match_dist
        self.max_missed = max_missed
        self.smoothing = smoothing
        self._tracks: List[_Track] = []
        self._next_id = 0

    def update(self, detections: List[Detection], ego_speed: float) -> List[Detection]:
        """Match this frame's detections to existing tracks. Returns detections with speed and track_id filled in."""
        # 1. Score every (track, detection) pair of the same class by distance from prediction
        pairs = []
        for ti, t in enumerate(self._tracks):
            elapsed = self.dt * (t.missed + 1)
            predicted = t.detection.distance + (t.speed - ego_speed) * elapsed
            for di, d in enumerate(detections):
                if d.object_class != t.detection.object_class:
                    continue
                gap = float(np.hypot(d.distance - predicted, d.lateral_offset - t.detection.lateral_offset))
                if gap <= self.max_match_dist:
                    pairs.append((gap, ti, di))

        # 2. Greedy matching: closest pairs first, each track and detection used once
        pairs.sort()
        used_tracks, used_dets = set(), set()
        out: List[Detection] = [None] * len(detections)

        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)

            t, d = self._tracks[ti], detections[di]
            elapsed = self.dt * (t.missed + 1)
            measured = ego_speed + (d.distance - t.detection.distance) / elapsed

            # First speed measurement is used directly; after that, smooth it
            t.speed = measured if t.hits == 1 else self.smoothing * measured + (1 - self.smoothing) * t.speed
            t.detection = d
            t.hits += 1
            t.missed = 0
            out[di] = replace(d, speed=t.speed, track_id=t.track_id)

        # 3. Age unmatched tracks and drop stale ones
        for ti, t in enumerate(self._tracks):
            if ti not in used_tracks:
                t.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]

        # 4. Unmatched detections start new tracks. Speed unknown, so assume stopped (conservative).
        for di, d in enumerate(detections):
            if di in used_dets:
                continue
            t = _Track(self._next_id, d, speed=0.0)
            self._next_id += 1
            self._tracks.append(t)
            out[di] = replace(d, speed=0.0, track_id=t.track_id)

        return out