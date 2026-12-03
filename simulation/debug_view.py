"""Draw what the pipeline sees and decides on top of a camera frame.

Used by run_scenario --save-frames to produce images for debugging and for slides.
"""

from typing import List, Optional, Tuple

import numpy as np

from src.detection import Detection, ObjectClass

# BGR colors
CLASS_COLORS = {
    ObjectClass.PEDESTRIAN: (60, 60, 230),   # red
    ObjectClass.CYCLIST: (0, 165, 255),      # orange
    ObjectClass.VEHICLE: (230, 160, 40),     # blue
}


def detection_label(d: Detection) -> str:
    """Text drawn above a box, for example 'cyclist 23.4 m 4.1 m/s'."""
    return f"{d.object_class.value} {d.distance:.1f} m {d.speed:.1f} m/s"


def hud_lines(action: str, reason: str, speed: float, target_speed: float, key_distance: Optional[float]) -> List[str]:
    """Status text for the top-left corner. Speeds in m/s in, km/h out."""
    lines = [
        f"{action.upper()}: {reason}",
        f"speed {speed * 3.6:.0f} km/h, target {target_speed * 3.6:.0f} km/h",
    ]
    if key_distance is not None:
        lines.append(f"ground truth distance {key_distance:.1f} m")
    return lines


def draw_overlay(image_bgr: np.ndarray, detections: List[Detection], lines: List[str],
                 target_bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """Return a copy of the frame with boxes, labels and the status text drawn on it."""
    import cv2  # comes with ultralytics; imported here so unit tests don't need it

    out = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        color = CLASS_COLORS[d.object_class]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if d.bbox == target_bbox else 1)
        # Label on a filled tab above the box, so it stays readable on any background
        text = detection_label(d)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(th + 8, y1)
        cv2.rectangle(out, (x1, top - th - 8), (x1 + tw + 8, top), color, -1)
        cv2.putText(out, text, (x1 + 4, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for i, text in enumerate(lines):
        y = 30 + 28 * i
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return out
