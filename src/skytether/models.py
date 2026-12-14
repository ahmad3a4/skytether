"""Locates the two ONNX models, downloading and verifying them on first use."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

DEFAULT_DIR = Path("models")

_ZOO = "https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models"

# file name -> (URL, SHA-256)
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def ensure_models(directory: Path = DEFAULT_DIR) -> tuple[Path, Path]:
    """Return the (detector, recogniser) paths, downloading whichever is missing."""
    directory = Path(directory)
    paths = []
    for name, (url, sha256) in MODELS.items():
        path = directory / name
        if not path.exists():
            print(f"Downloading {name} ...")
            _download(url, sha256, path)
        paths.append(path)
    return paths[0], paths[1]


def _download(url: str, sha256: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {path.name}; the download was discarded.")
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
