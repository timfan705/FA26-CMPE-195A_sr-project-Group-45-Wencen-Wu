"""YOLO object detection for the front camera.

Returns 2D boxes with our object classes. Distance, lateral offset and speed
are added later by LiDAR fusion to build full Detection objects.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.detection import COCO_TO_CLASS, ObjectClass


@dataclass(frozen=True)
class Box2D:
    object_class: ObjectClass
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max) in pixels


class Detector:
    def __init__(self, weights: str = "yolo11n.pt", min_confidence: float = 0.5, device: Optional[str] = None):
        """device=None lets Ultralytics pick (GPU if available, else CPU)."""
        from ultralytics import YOLO  # imported here so unit tests don't load the model

        self.model = YOLO(weights)
        self.min_confidence = min_confidence
        self.device = device

    def detect(self, image_bgr: np.ndarray) -> List[Box2D]:
        results = self.model.predict(
            image_bgr,
            classes=list(COCO_TO_CLASS),
            conf=self.min_confidence,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        return boxes_to_box2d(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), self.min_confidence
        )


def boxes_to_box2d(xyxy, confidences, class_ids, min_confidence: float = 0.5) -> List[Box2D]:
    """Convert raw YOLO outputs to Box2D, keeping only our classes."""
    out = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confidences, class_ids):
        object_class = COCO_TO_CLASS.get(int(cls))
        if object_class is None or conf < min_confidence:
            continue
        out.append(Box2D(object_class, float(conf), (int(x1), int(y1), int(x2), int(y2))))
    return out


def carla_image_to_bgr(image) -> np.ndarray:
    """Convert a carla.Image (BGRA bytes) to an HxWx3 BGR array for YOLO."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return arr[:, :, :3].copy()