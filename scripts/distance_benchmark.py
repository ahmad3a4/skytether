"""How far away does recognition still work, with and without the zoom check?

Shrinks every Nth frame of a video of the enrolled person to imitate distance:

    python scripts/distance_benchmark.py data/videos/clip.mp4 --references data/references
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from skytether import Config, FaceEngine, FrameResult, State, TetherPipeline
from skytether.pipeline import ScoredFace
from skytether.sources import VideoSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--references", type=Path, default=Path("data/references"))
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--scales", type=float, nargs="+",
                        default=[1, 0.5, 0.35, 0.25, 0.18, 0.12])
    args = parser.parse_args()

    engine = FaceEngine()
    engine.enroll_folder(args.references)
    pipeline = TetherPipeline(engine)
    threshold = Config().match_threshold
    with VideoSource(args.video) as source:
        frames = [f for i, (f, _) in enumerate(source) if i % args.step == 0 and engine.detect(f)]

    print(f"{len(frames)} frames\n{'face':>6}  {'direct':>7}  {'with zoom':>9}")
    for scale in args.scales:
        widths, direct, zoomed = [], 0, 0
        for frame in frames:
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            faces = engine.detect(small)
            if not faces:
                continue
            face = max(faces, key=lambda f: f.area)
            widths.append(face.width)
            scored = ScoredFace(face, engine.score(small, face))
            direct += scored.score >= threshold
            if face.width < pipeline.config.zoom_max_face:
                pipeline._zoom(small, scored, FrameResult(State.SEARCHING))
            zoomed += scored.score >= threshold
        median = np.median(widths) if widths else 0
        print(f"{median:>4.0f}px  {direct / len(frames):>7.0%}  {zoomed / len(frames):>9.0%}")


if __name__ == "__main__":
    main()
