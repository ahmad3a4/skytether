"""Face detection (YuNet) and recognition (SFace) against a set of enrolled photos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from .models import DEFAULT_DIR, ensure_models

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

Box = Tuple[int, int, int, int]  # x, y, width, height


@dataclass
class Face:
    box: Box
    confidence: float
    raw: np.ndarray  # the detector row, which the recogniser needs for alignment

    @property
    def width(self) -> int:
        return self.box[2]

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


class FaceEngine:
    """Finds faces and scores how much each one looks like the enrolled person."""

    def __init__(self, models_dir: Path = DEFAULT_DIR, min_confidence: float = 0.6):
        detector_path, recognizer_path = ensure_models(models_dir)
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), min_confidence, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self._references = np.empty((0, 128), dtype=np.float32)

    @property
    def enrolled(self) -> int:
        return len(self._references)

    def detect(self, image: np.ndarray) -> list[Face]:
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, rows = self._detector.detect(image)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, w, h = (int(v) for v in row[:4])
            faces.append(Face((x, y, w, h), float(row[-1]), row))
        return faces

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Return a unit-length embedding, so a dot product is the cosine similarity."""
        aligned = self._recognizer.alignCrop(image, face.raw)
        vector = self._recognizer.feature(aligned).ravel()
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def score(self, image: np.ndarray, face: Face) -> float:
        """Similarity to the closest enrolled photo, from -1 to 1."""
        if not self.enrolled:
            return -1.0
        return float((self._references @ self.embed(image, face)).max())

    def enroll(self, image: np.ndarray) -> bool:
        """Add the largest face in `image` to the references. False if there is no face."""
        faces = self.detect(image)
        if not faces:
            return False
        embedding = self.embed(image, max(faces, key=lambda f: f.area))
        self._references = np.vstack([self._references, embedding])
        return True

    def enroll_folder(self, folder: Path) -> int:
        """Enrol every photo in `folder` and return how many contained a usable face."""
        added = 0
        for path in list_images(folder):
            image = cv2.imread(str(path))
            if image is not None and self.enroll(image):
                added += 1
            else:
                print(f"Skipped {path.name}: no face found")
        return added


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
