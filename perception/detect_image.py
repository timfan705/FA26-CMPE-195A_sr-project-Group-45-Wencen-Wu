"""Run the detector on an image and save a copy with boxes drawn.

Usage (from repo root): python -m perception.detect_image path/to/image.jpg
"""

import sys
from pathlib import Path

import cv2

from perception.detector import Detector


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m perception.detect_image path/to/image.jpg")

    path = Path(sys.argv[1])
    image = cv2.imread(str(path))
    if image is None:
        sys.exit(f"Could not read {path}")

    boxes = Detector().detect(image)

    for b in boxes:
        x1, y1, x2, y2 = b.bbox
        label = f"{b.object_class.value} {b.confidence:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        print(label, b.bbox)

    out = Path("results") / f"{path.stem}_detections.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), image)
    print(f"{len(boxes)} objects. Saved {out}")


if __name__ == "__main__":
    main()