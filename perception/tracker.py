"""Track detections across frames to assign IDs and estimate speed.

Speed is the object's speed along the ego heading (m/s), estimated as:
    ego_speed + (change in distance) / (elapsed time)
"""

from dataclasses import dataclass, replace
from typing import List

import numpy as np

from src.detection import Detection, ObjectClass

# A cyclist seen from behind is often just a 'person' to YOLO until the bicycle is
# visible, so a pedestrian and a cyclist detection may be the same object.
_VULNERABLE = (ObjectClass.PEDESTRIAN, ObjectClass.CYCLIST)


def same_kind(a: ObjectClass, b: ObjectClass) -> bool:
    """Classes that may belong to one track: identical, or both pedestrian/cyclist."""
    return a == b or (a in _VULNERABLE and b in _VULNERABLE)


@dataclass
class _Track:
    track_id: int
    detection: Detection   # last matched detection
    speed: float
    hits: int = 1          # frames this track has been matched
    missed: int = 0        # consecutive frames without a match
    cyclist_hits: int = 0  # frames this track was detected as a cyclist
    fast_frames: int = 0   # consecutive frames a pedestrian/cyclist track moved faster than walking pace
    is_cyclist: bool = False


class Tracker:
    def __init__(self, dt: float, max_match_dist: float = 2.0, max_missed: int = 3, smoothing: float = 0.5,
                 cyclist_confirm_frames: int = 2, fast_person_speed: float = 2.5, fast_person_frames: int = 5):
        """
        dt: seconds between frames (fixed_delta_seconds in sync mode)
        max_match_dist: max meters between predicted and detected position to count as the same object
        max_missed: frames a track survives without a match before it's dropped
        smoothing: weight of the newest speed estimate (1.0 = no smoothing)
        cyclist_confirm_frames: once a track has been seen as a cyclist this many times it stays
            a cyclist, even in frames where YOLO only finds the rider
        fast_person_speed, fast_person_frames: a 'person' moving along the ego heading faster than
            this (m/s; walking is about 1.4) for this many frames in a row is treated as a cyclist.
            YOLO11n does not see a bicycle from behind beyond about 25 m, so without this a cyclist
            ahead reads as a pedestrian in the path and the ego stops for it.
        """
        self.fast_person_speed = fast_person_speed
        self.fast_person_frames = fast_person_frames
        self.dt = dt
        self.max_match_dist = max_match_dist
        self.max_missed = max_missed
        self.smoothing = smoothing
        self.cyclist_confirm_frames = cyclist_confirm_frames
        self._tracks: List[_Track] = []
        self._next_id = 0

    def _label(self, t: _Track, d: Detection) -> ObjectClass:
        """Count cyclist sightings and return the class to report for this track."""
        if d.object_class not in _VULNERABLE:
            return d.object_class
        if d.object_class == ObjectClass.CYCLIST:
            t.cyclist_hits += 1
        moving_fast = t.hits > 1 and abs(t.speed) >= self.fast_person_speed  # hits == 1: speed not measured yet
        t.fast_frames = t.fast_frames + 1 if moving_fast else 0
        if t.cyclist_hits >= self.cyclist_confirm_frames or t.fast_frames >= self.fast_person_frames:
            t.is_cyclist = True
        return ObjectClass.CYCLIST if t.is_cyclist else d.object_class

    def update(self, detections: List[Detection], ego_speed: float) -> List[Detection]:
        """Match this frame's detections to existing tracks. Returns detections with speed and track_id filled in."""
        # 1. Score every (track, detection) pair of the same class by distance from prediction
        pairs = []
        for ti, t in enumerate(self._tracks):
            elapsed = self.dt * (t.missed + 1)
            predicted = t.detection.distance + (t.speed - ego_speed) * elapsed
            for di, d in enumerate(detections):
                if not same_kind(d.object_class, t.detection.object_class):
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
            out[di] = replace(d, object_class=self._label(t, d), speed=t.speed, track_id=t.track_id)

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
            out[di] = replace(d, object_class=self._label(t, d), speed=0.0, track_id=t.track_id)

        return out