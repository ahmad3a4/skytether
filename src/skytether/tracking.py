"""Box geometry and the choice of OpenCV object tracker."""

from __future__ import annotations

import cv2

from .recognition import Box

TRACKERS = ("auto", "csrt", "kcf", "detect")


def create_tracker(kind: str = "auto"):
    """Return an OpenCV tracker, or None to follow the target by face detection alone.

    CSRT and KCF only exist in opencv-contrib-python. "auto" falls back to detection
    when neither is available; asking for one by name raises instead.
    """
    if kind not in TRACKERS:
        raise ValueError(f"Unknown tracker {kind!r}; choose one of {', '.join(TRACKERS)}")
    if kind == "detect":
        return None
    names = {"csrt": ["TrackerCSRT_create"], "kcf": ["TrackerKCF_create"]}.get(
        kind, ["TrackerCSRT_create", "TrackerKCF_create"]
    )
    for name in names:
        for module in (cv2, getattr(cv2, "legacy", None)):
            factory = getattr(module, name, None)
            if factory is not None:
                return factory()
    if kind == "auto":
        return None
    raise RuntimeError(f"This OpenCV build has no {kind.upper()} tracker. "
                       "Run: pip install opencv-contrib-python")


def clip(box: Box, width: int, height: int) -> Box:
    """Trim a box to the image."""
    x, y, w, h = box
    x1, y1 = min(max(0, x), width - 1), min(max(0, y), height - 1)
    x2, y2 = max(x1 + 1, min(width, x + w)), max(y1 + 1, min(height, y + h))
    return x1, y1, x2 - x1, y2 - y1


def scale_around_center(box: Box, x_factor: float, y_factor: float) -> Box:
    x, y, w, h = box
    new_w, new_h = int(w * x_factor), int(h * y_factor)
    return x + w // 2 - new_w // 2, y + h // 2 - new_h // 2, new_w, new_h


def target_box(face_box: Box) -> Box:
    """Grow a face box to head and shoulders, so tracking survives the face turning away."""
    return scale_around_center(face_box, 1.5, 2.25)


def contains(box: Box, point: tuple[float, float]) -> bool:
    x, y, w, h = box
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def iou(a: Box, b: Box) -> float:
    """Overlap of two boxes, from 0 (apart) to 1 (identical)."""
    overlap_w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    overlap_h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    overlap = overlap_w * overlap_h
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)
