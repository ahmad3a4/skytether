from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from skytether.recognition import Face, FaceEngine

ROOT = Path(__file__).parent.parent
ASSETS = Path(__file__).parent / "assets"


class FakeEngine:
    """Stands in for FaceEngine. Each test sets which faces are visible and their scores."""

    def __init__(self):
        self.visible: list[tuple[tuple, float]] = []  # (box, score)
        self.zoomed_score: float | None = None  # score of any face in an enlarged crop

    def detect(self, image):
        if image.shape[:2] != (720, 1280):  # an enlarged crop: one face in the middle
            if self.zoomed_score is None:
                return []
            h, w = image.shape[:2]
            box = (w * 3 // 8, h * 3 // 8, w // 4, h // 4)
            return [Face(box, 0.9, np.array([self.zoomed_score]))]
        return [Face(box, 0.9, np.array([score])) for box, score in self.visible]

    def score(self, _image, face):
        return float(face.raw[0])


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def frame():
    return np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture(scope="session")
def real_engine():
    engine = FaceEngine(ROOT / "models")
    assert engine.enroll(cv2.imread(str(ASSETS / "portrait.jpg")))
    return engine


@pytest.fixture(scope="session")
def crew():
    return cv2.imread(str(ASSETS / "crew.jpg"))
