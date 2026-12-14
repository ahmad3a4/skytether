"""Where frames come from: a webcam, a video file or an AirSim drone.

Each source is a context manager that yields (frame, timestamp in seconds).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

AUTO_INDICES = (1, 0, 2)  # an external camera first, then the built-in one
MAX_FAILED_READS = 30


class SourceError(RuntimeError):
    """The source could not be opened or stopped delivering frames."""


def _open_camera(index: int):
    # DirectShow opens far faster than the default backend on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if capture.isOpened() and capture.read()[0]:
        return capture
    capture.release()
    return None


def find_cameras(limit: int = 6) -> list[tuple[int, int, int]]:
    """Return (index, width, height) for every camera that delivers a frame."""
    found = []
    for index in range(limit):
        capture = _open_camera(index)
        if capture is not None:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append((index, width, height))
            capture.release()
    return found


class CameraSource:
    def __init__(self, index: int | None = None, mirror: bool = True, size=(1280, 720)):
        self.mirror = mirror
        self._capture = None
        for candidate in AUTO_INDICES if index is None else (index,):
            self._capture = _open_camera(candidate)
            if self._capture is not None:
                break
        if self._capture is None:
            which = "No camera found" if index is None else f"Camera {index} is not available"
            raise SourceError(f"{which}. Check that it is connected, that no other app is using "
                              "it, and that camera access is allowed in your system settings.")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()

    def __iter__(self):
        failures = 0
        while failures < MAX_FAILED_READS:
            ok, frame = self._capture.read()
            if not ok:
                failures += 1
                time.sleep(0.02)
                continue
            failures = 0
            yield (cv2.flip(frame, 1) if self.mirror else frame), time.monotonic()
        raise SourceError("The camera stopped delivering frames.")


class VideoSource:
    def __init__(self, path):
        if not Path(path).is_file():
            raise SourceError(f"Video not found: {path}")
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise SourceError(f"Could not open video: {path}")
        self.fps = self._capture.get(cv2.CAP_PROP_FPS) or 30.0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()

    def __iter__(self):
        index = 0
        while True:
            ok, frame = self._capture.read()
            if not ok:
                return
            yield frame, index / self.fps
            index += 1


class AirSimSource:
    """Front camera of a multirotor in Microsoft AirSim. Reads images; sends no commands."""

    def __init__(self, camera: str = "0", client=None):
        try:
            import airsim
        except ImportError as error:
            raise SourceError("The 'airsim' package is not installed. See docs/airsim.md, "
                              "or use a webcam or video file instead.") from error
        self._request = airsim.ImageRequest(camera, airsim.ImageType.Scene, False, False)
        self._client = client or airsim.MultirotorClient()
        try:
            self._client.confirmConnection()
        except Exception as error:  # msgpack-rpc raises several unrelated types
            raise SourceError(f"Could not connect to AirSim: {error}") from error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def __iter__(self):
        failures = 0
        while failures < MAX_FAILED_READS:
            response = self._client.simGetImages([self._request])[0]
            pixels = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            if pixels.size == 0 or pixels.size != response.height * response.width * 3:
                failures += 1
                time.sleep(0.05)
                continue
            failures = 0
            # frombuffer is read-only, and the overlay draws on the frame.
            yield pixels.reshape(response.height, response.width, 3).copy(), time.monotonic()
        raise SourceError("AirSim stopped delivering images.")


def open_writer(path: Path, fps: float, frame: np.ndarray):
    """Open an .mp4 for frames shaped like `frame`. OpenCV itself fails without an error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = (frame.shape[1], frame.shape[0])
    # MPEG-4 cannot store an arbitrary measured rate such as 1019.27.
    rate = min(max(round(fps), 1), 120)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
    if not writer.isOpened():
        raise SourceError(f"Could not write a video to {path}. Use a file name ending in .mp4.")
    return writer


def open_source(spec: str = "auto", mirror: bool = True):
    """Open "auto", a camera number, "airsim" or the path of a video file."""
    if spec == "auto":
        return CameraSource(mirror=mirror)
    if spec == "airsim":
        return AirSimSource()
    if spec.isdigit():
        return CameraSource(int(spec), mirror=mirror)
    return VideoSource(spec)
