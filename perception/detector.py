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
    def __init__(
        self,
        weights: str = "yolo11n.pt",
        min_confidence: float = 0.4,
        device: Optional[str] = None,
        imgsz: int = 1280,
        rider_bicycle_confidence: float = 0.15,
    ):
        """device=None lets Ultralytics pick (GPU if available, else CPU).

        min_confidence: 0.4, because on the live cyclist run the rider's confidence sat between
            0.4 and 0.5 in about 1 frame in 8 at 15 to 30 m.
        imgsz: YOLO input size. The default 640 shrinks a 1280 px wide camera image by half.
        rider_bicycle_confidence: a bicycle box this weak still counts when it overlaps a
            confident person box (see merge_riders).
        """
        from ultralytics import YOLO  # imported here so unit tests don't load the model

        self.model = YOLO(weights)
        self.min_confidence = min_confidence
        self.device = device
        self.imgsz = imgsz
        self.rider_bicycle_confidence = rider_bicycle_confidence

    def detect(self, image_bgr: np.ndarray) -> List[Box2D]:
        low = min(self.min_confidence, self.rider_bicycle_confidence)
        results = self.model.predict(
            image_bgr,
            classes=list(COCO_TO_CLASS),
            conf=low,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        raw = boxes_to_box2d(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), low)
        return merge_riders(raw, self.min_confidence)


def boxes_to_box2d(xyxy, confidences, class_ids, min_confidence: float = 0.5) -> List[Box2D]:
    """Convert raw YOLO outputs to Box2D, keeping only our classes."""
    out = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confidences, class_ids):
        object_class = COCO_TO_CLASS.get(int(cls))
        if object_class is None or conf < min_confidence:
            continue
        out.append(Box2D(object_class, float(conf), (int(x1), int(y1), int(x2), int(y2))))
    return out


def is_rider(person_bbox, bicycle_bbox) -> bool:
    """True if a person box and a bicycle box look like one cyclist.

    The boxes must line up horizontally (overlap at least half the narrower box),
    overlap vertically, and the bicycle must reach below the middle of the person.
    """
    px1, py1, px2, py2 = person_bbox
    bx1, by1, bx2, by2 = bicycle_bbox
    overlap_w = min(px2, bx2) - max(px1, bx1)
    overlap_h = min(py2, by2) - max(py1, by1)
    narrower = min(px2 - px1, bx2 - bx1)
    if narrower <= 0 or overlap_h <= 0:
        return False
    return overlap_w >= 0.5 * narrower and by2 >= (py1 + py2) / 2.0


def merge_riders(boxes: List[Box2D], min_confidence: float = 0.4) -> List[Box2D]:
    """Join each rider (person box) with their bicycle into one CYCLIST box.

    YOLO reports a cyclist as a 'person' plus a separate, often weak, 'bicycle'.
    A bicycle box below min_confidence only counts when it pairs with a person at
    or above min_confidence. Everything else below min_confidence is dropped.
    """
    people = sorted((b for b in boxes if b.object_class == ObjectClass.PEDESTRIAN and b.confidence >= min_confidence),
                    key=lambda b: -b.confidence)
    bikes = [b for b in boxes if b.object_class == ObjectClass.CYCLIST]
    out = [b for b in boxes if b.object_class == ObjectClass.VEHICLE and b.confidence >= min_confidence]

    used = set()
    for person in people:
        match = next((i for i, bike in sorted(enumerate(bikes), key=lambda ib: -ib[1].confidence)
                      if i not in used and is_rider(person.bbox, bike.bbox)), None)
        if match is None:
            out.append(person)
            continue
        used.add(match)
        bike = bikes[match]
        union = (min(person.bbox[0], bike.bbox[0]), min(person.bbox[1], bike.bbox[1]),
                 max(person.bbox[2], bike.bbox[2]), max(person.bbox[3], bike.bbox[3]))
        out.append(Box2D(ObjectClass.CYCLIST, max(person.confidence, bike.confidence), union))

    out.extend(b for i, b in enumerate(bikes) if i not in used and b.confidence >= min_confidence)
    return out


def carla_image_to_bgr(image) -> np.ndarray:
    """Convert a carla.Image (BGRA bytes) to an HxWx3 BGR array for YOLO."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return arr[:, :, :3].copy()