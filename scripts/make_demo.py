"""Renders docs/assets/demo.webp: the real pipeline on a virtual camera moving over a photo.

Needs Pillow and a large copy of the crew photo (see tests/assets/README.md for the source):

    python scripts/make_demo.py STS-114_crew_after_landing.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from skytether import Config, FaceEngine, FrameResult, TetherPipeline
from skytether.overlay import Overlay
from skytether.pipeline import ScoredFace, ZoomCheck
from skytether.recognition import Face

ROOT = Path(__file__).parent.parent
FPS = 15
SENSOR = (600, 338)  # what the pipeline sees
DISPLAY = 1.6  # the overlay is drawn on a sharper copy so the text stays readable

# time in seconds, centre x and y, and view width, as fractions of the photo width
PATH = [(0.0, 0.80, 0.30, 0.40), (1.6, 0.70, 0.30, 0.50), (3.2, 0.50, 0.32, 0.98),
        (4.6, 0.49, 0.32, 0.98), (6.8, 0.30, 0.32, 0.42), (8.6, 0.36, 0.31, 0.52),
        (9.6, 0.36, 0.31, 0.52)]


def camera(t: float) -> np.ndarray:
    keys = np.array(PATH)
    i = min(max(int(np.searchsorted(keys[:, 0], t, side="right")) - 1, 0), len(keys) - 2)
    u = np.clip((t - keys[i, 0]) / (keys[i + 1, 0] - keys[i, 0]), 0, 1)
    u = u * u * (3 - 2 * u)  # ease in and out
    sway = np.array([np.sin(t * 2.1), np.sin(t * 2.7 + 1), 0]) * 0.003
    return keys[i, 1:] * (1 - u) + keys[i + 1, 1:] * u + sway


def look(photo: np.ndarray, pose: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    full = photo.shape[1]
    width = min(pose[2], 1) * full
    height = width * size[1] / size[0]
    x = np.clip(pose[0] * full - width / 2, 0, full - width)
    y = np.clip(pose[1] * full - height / 2, 0, photo.shape[0] - height)
    crop = photo[int(y) : int(y + height), int(x) : int(x + width)]
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)


def enlarge(result: FrameResult, k: float) -> FrameResult:
    def box(b):
        return tuple(round(v * k) for v in b)

    return FrameResult(
        result.state, result.target and box(result.target),
        [ScoredFace(Face(box(s.face.box), s.face.confidence, s.face.raw), s.score)
         for s in result.faces],
        [ZoomCheck(box(z.region), z.preview, z.score) for z in result.zooms], result.event)


def main() -> None:
    photo = cv2.imread(sys.argv[1])
    engine = FaceEngine(ROOT / "models")
    engine.enroll(cv2.imread(str(ROOT / "tests/assets/portrait.jpg")))
    pipeline, overlay = TetherPipeline(engine), Overlay(Config())
    display = (round(SENSOR[0] * DISPLAY), round(SENSOR[1] * DISPLAY))

    frames = []
    for i in range(round(PATH[-1][0] * FPS)):
        pose = camera(i / FPS)
        result = pipeline.process(look(photo, pose, SENSOR), i / FPS)
        if result.event:
            print(f"{i / FPS:5.2f}s  {result.event}")
        view = overlay.draw(look(photo, pose, display), enlarge(result, DISPLAY))
        frames.append(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))

    out = ROOT / "docs/assets/demo.webp"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, quality=62, method=6)
    print(f"{out}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
