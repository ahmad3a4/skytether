"""Measures how well the enrolled person is accepted and everybody else is refused."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .overlay import FONT, GREEN, RED
from .recognition import FaceEngine, list_images
from .sources import CameraSource, VideoSource

THRESHOLDS = (0.25, 0.30, 0.363, 0.40, 0.45, 0.50)


@dataclass
class Confusion:
    """Scores collected for the enrolled person and for strangers."""

    genuine: list[float] = field(default_factory=list)
    impostor: list[float] = field(default_factory=list)

    def metrics(self, threshold: float) -> dict:
        genuine, impostor = np.array(self.genuine), np.array(self.impostor)
        tp, fp = int((genuine >= threshold).sum()), int((impostor >= threshold).sum())
        fn, tn = len(genuine) - tp, len(impostor) - fp

        def ratio(part, whole):
            return part / whole if whole else None

        return {
            "threshold": threshold,
            "true_positives": tp, "false_negatives": fn,
            "false_positives": fp, "true_negatives": tn,
            "accuracy": ratio(tp + tn, tp + tn + fp + fn),
            "precision": ratio(tp, tp + fp),
            "true_accept_rate": ratio(tp, tp + fn),
            # Accuracy alone hides this when most samples are of the enrolled person.
            "false_accept_rate": ratio(fp, fp + tn),
        }


def evaluate_video(engine: FaceEngine, path: Path, threshold: float,
                   max_frames: int | None = None, step: int = 1) -> dict:
    """Detection rate, match rate and speed on one video."""
    frames = with_faces = 0
    scores: list[float] = []
    busy = 0.0
    with VideoSource(path) as source:
        for index, (frame, _) in enumerate(source):
            if index % step:
                continue
            if max_frames is not None and frames >= max_frames:
                break
            start = time.perf_counter()
            found = [engine.score(frame, face) for face in engine.detect(frame)]
            busy += time.perf_counter() - start
            frames += 1
            with_faces += bool(found)
            scores += found
    values = np.array(scores) if scores else np.zeros(1)
    matched = int((np.array(scores) >= threshold).sum()) if scores else 0
    return {
        "frames": frames,
        "frames_with_faces": with_faces,
        "faces": len(scores),
        "matched": matched,
        "match_rate": matched / len(scores) if scores else 0.0,
        "ms_per_frame": 1000 * busy / frames if frames else 0.0,
        "score": {"mean": float(values.mean()), "std": float(values.std()),
                  "min": float(values.min()), "max": float(values.max())},
    }


def _scores(engine: FaceEngine, path: Path) -> list[float]:
    """Score the largest face in every image of a folder, or in every frame of a video."""

    def score_all(images) -> list[float]:
        scores = []
        for image in images:
            faces = engine.detect(image) if image is not None else []
            if faces:
                scores.append(engine.score(image, max(faces, key=lambda f: f.area)))
        return scores

    if Path(path).is_dir():
        return score_all(cv2.imread(str(p)) for p in list_images(path))
    with VideoSource(path) as source:
        return score_all(frame for frame, _ in source)


def benchmark(engine: FaceEngine, genuine: Path, impostors: Path) -> Confusion:
    """Compare footage of the enrolled person with photos of strangers."""
    return Confusion(_scores(engine, genuine), _scores(engine, impostors))


def live_test(engine: FaceEngine, threshold: float, camera: int | None = None) -> Confusion:
    """Label whoever is in front of the camera and collect scores."""
    data = Confusion()
    label = None
    print("A: the enrolled person is in view. U: somebody else is. P: pause. Q: finish.")
    with CameraSource(camera) as source:
        for frame, _ in source:
            faces = engine.detect(frame)
            for face in faces:
                score = engine.score(frame, face)
                # With two people in view one label would be wrong for one of them.
                if label is not None and len(faces) == 1:
                    getattr(data, label).append(score)
                x, y, w, h = face.box
                color = GREEN if score >= threshold else RED
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{score:.2f}", (x, y - 8), FONT, 0.7, color, 2, cv2.LINE_AA)
            status = {"genuine": "ENROLLED", "impostor": "STRANGER"}.get(label, "PAUSED")
            if label is not None and len(faces) > 1:
                status += " (not recording: one person at a time)"
            cv2.putText(frame, f"{status}   samples: {len(data.genuine)} + {len(data.impostor)}",
                        (20, 36), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("SkyTether: live test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            label = {ord("a"): "genuine", ord("u"): "impostor", ord("p"): None}.get(key, label)
    cv2.destroyAllWindows()
    return data


def format_table(data: Confusion, thresholds=THRESHOLDS) -> str:
    def percent(value):
        return "n/a" if value is None else f"{100 * value:.2f}%"

    lines = [f"Enrolled person: {len(data.genuine)} faces   Strangers: {len(data.impostor)} faces",
             "", f"{'threshold':>9}  {'accepted':>9}  {'false accepts':>13}"]
    for threshold in thresholds:
        m = data.metrics(threshold)
        lines.append(f"{threshold:>9.3f}  {percent(m['true_accept_rate']):>9}  "
                     f"{percent(m['false_accept_rate']):>13}")
    return "\n".join(lines)
