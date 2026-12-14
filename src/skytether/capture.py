"""Interactive webcam tools: enrol a face and record a test clip."""

from __future__ import annotations

from pathlib import Path

import cv2

from .overlay import AMBER, DARK, FONT, GREEN, RED
from .recognition import FaceEngine
from .sources import CameraSource

POSES = [
    ("front", "Look straight at the camera"),
    ("left", "Turn your head slightly left"),
    ("right", "Turn your head slightly right"),
    ("up", "Tilt your head slightly up"),
    ("down", "Tilt your head slightly down"),
]
MIN_FACE_FRACTION = 0.04  # of the frame area
WHITE = (255, 255, 255)


def _banner(frame, lines):
    """Draw (text, colour) lines on a dark strip along the top."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36 * len(lines) + 16), DARK, -1)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (20, 36 * (i + 1)), FONT, 0.8, color, 2, cv2.LINE_AA)


def _guidance(faces, frame_shape):
    """Return (ready, message) for the current view."""
    height, width = frame_shape[:2]
    if not faces:
        return False, "No face detected"
    if len(faces) > 1:
        return False, "Only one person should be in view"
    if faces[0].area < MIN_FACE_FRACTION * width * height:
        return False, "Move closer"
    if abs(faces[0].center[0] - width / 2) > width / 3:
        return False, "Move towards the centre"
    return True, "Ready: press SPACE"


def enroll(engine: FaceEngine, folder: Path, camera: int | None = None) -> int:
    """Photograph the enrolled person in five poses. Returns how many were saved."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    window = "SkyTether: enrol"
    print("SPACE captures, R redoes the previous pose, Q finishes.")

    with CameraSource(camera) as source:
        for frame, _ in source:
            faces = engine.detect(frame)
            ready, message = _guidance(faces, frame.shape)
            name, instruction = POSES[len(saved)]

            # Draw on a copy: the saved photo must not contain boxes or text.
            view = frame.copy()
            for face in faces:
                x, y, w, h = face.box
                cv2.rectangle(view, (x, y), (x + w, y + h), GREEN if ready else AMBER, 2)
            _banner(view, [(f"{len(saved) + 1}/{len(POSES)}  {instruction}", WHITE),
                           (message, GREEN if ready else AMBER)])
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and ready:
                path = folder / f"{len(saved) + 1}_{name}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved.append(path)
                print(f"Saved {path}")
                if len(saved) == len(POSES):
                    break
            elif key == ord("r") and saved:
                saved.pop().unlink()
            elif key == ord("q"):
                break
    cv2.destroyAllWindows()
    return len(saved)


def record(path: Path, seconds: float = 30, camera: int | None = None) -> int:
    """Record an unannotated clip for offline evaluation. Returns the number of frames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    writer, count, start = None, 0, None
    window = "SkyTether: record"

    with CameraSource(camera, mirror=False) as source:
        for frame, now in source:
            start = now if start is None else start
            elapsed = now - start
            if writer is None:
                # Cameras often misreport their frame rate, so measure it for a second first.
                frames.append(frame)
                if elapsed >= 1:
                    fps = (len(frames) - 1) / elapsed
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(
                        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    for buffered in frames:
                        writer.write(buffered)
                    count, frames = len(frames), []
            else:
                writer.write(frame)
                count += 1
            view = frame.copy()
            _banner(view, [(f"REC  {elapsed:.0f} / {seconds:.0f} s   (Q stops)", RED)])
            cv2.imshow(window, view)
            if cv2.waitKey(1) & 0xFF == ord("q") or elapsed >= seconds:
                break
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    return count
