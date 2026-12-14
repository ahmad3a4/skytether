"""Geometry, trackers, sources, metrics and the model downloader."""

import hashlib
import sys
import types

import cv2
import numpy as np
import pytest

from skytether import models, sources, tracking
from skytether.config import Config
from skytether.evaluation import Confusion, format_table
from skytether.overlay import Overlay
from skytether.pipeline import FrameResult, ScoredFace, State, ZoomCheck
from skytether.recognition import Face


def test_clip_keeps_boxes_inside_the_image():
    assert tracking.clip((-10, -10, 50, 50), 100, 100) == (0, 0, 40, 40)
    assert tracking.clip((90, 90, 50, 50), 100, 100) == (90, 90, 10, 10)
    x, y, w, h = tracking.clip((500, 500, 10, 10), 100, 100)
    assert w >= 1 and h >= 1 and x + w <= 100 and y + h <= 100


def test_iou():
    assert tracking.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert tracking.iou((0, 0, 10, 10), (20, 0, 10, 10)) == 0
    assert tracking.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_target_box_stays_centred_on_the_face():
    x, y, w, h = tracking.target_box((100, 100, 40, 40))
    assert (x + w / 2, y + h / 2) == (120, 120)
    assert (w, h) == (60, 90)


def test_csrt_and_kcf_are_installed():
    assert tracking.create_tracker("csrt") is not None
    assert tracking.create_tracker("kcf") is not None
    assert tracking.create_tracker("detect") is None
    with pytest.raises(ValueError):
        tracking.create_tracker("magic")


def test_video_source_timestamps(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    with sources.open_source(str(path)) as source:
        times = [now for _, now in source]
    assert times == pytest.approx([0, 0.1, 0.2, 0.3, 0.4])


def test_missing_video_is_reported():
    with pytest.raises(sources.SourceError, match="not found"):
        sources.open_source("nope.mp4")


def test_airsim_missing_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "airsim", None)
    with pytest.raises(sources.SourceError, match="not installed"):
        sources.open_source("airsim")


def test_airsim_frames(monkeypatch):
    image = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    good = types.SimpleNamespace(image_data_uint8=image.tobytes(), height=48, width=64)
    empty = types.SimpleNamespace(image_data_uint8=b"", height=0, width=0)
    replies = iter([empty, good])  # the simulator often starts with an empty image

    client = types.SimpleNamespace(
        confirmConnection=lambda: None, simGetImages=lambda _: [next(replies)])
    monkeypatch.setitem(sys.modules, "airsim", types.SimpleNamespace(
        ImageRequest=lambda *args: args, ImageType=types.SimpleNamespace(Scene=0),
        MultirotorClient=lambda: client))
    with sources.open_source("airsim") as source:
        frame, _ = next(iter(source))
    assert np.array_equal(frame, image)
    assert frame.flags.writeable


def test_metrics_expose_false_accepts():
    data = Confusion(genuine=[0.6] * 90, impostor=[0.1] * 5 + [0.5] * 5)
    m = data.metrics(0.363)
    assert m["accuracy"] == 0.95  # looks good
    assert m["false_accept_rate"] == 0.5  # is not
    assert "50.00%" in format_table(data)
    assert Confusion().metrics(0.363)["false_accept_rate"] is None


def test_download_rejects_a_bad_checksum(tmp_path):
    origin = tmp_path / "origin.bin"
    origin.write_bytes(b"weights")
    target = tmp_path / "models" / "model.onnx"
    with pytest.raises(RuntimeError, match="Checksum"):
        models._download(origin.as_uri(), "0" * 64, target)
    assert list(target.parent.iterdir()) == []

    models._download(origin.as_uri(), hashlib.sha256(b"weights").hexdigest(), target)
    assert target.read_bytes() == b"weights"


@pytest.mark.parametrize("size", [(360, 640), (720, 1280), (90, 120)])
def test_overlay_handles_any_frame_size(size):
    frame = np.zeros((*size, 3), np.uint8)
    face = Face((-5, -5, 30, 30), 0.9, np.zeros(15))
    zoom = ZoomCheck((0, 0, 40, 40), np.zeros((160, 160, 3), np.uint8), 0.5)
    overlay = Overlay(Config())
    overlay.draw(frame, FrameResult(State.SEARCHING, faces=[ScoredFace(face, 0.5)], zooms=[zoom]))
    overlay.draw(frame, FrameResult(State.LOCKED, target=(5, 5, 30, 30)), fps=30)
    assert frame.any()
