"""The interactive tools, with a simulated camera, keyboard and window."""

import cv2
import numpy as np
import pytest

from skytether import capture, cli, evaluation
from skytether.sources import CameraSource, SourceError, open_writer

RealCapture = cv2.VideoCapture  # the press fixture replaces it

FACE = (520, 220, 240, 280)  # large and centred


class Camera:
    """Replaces cv2.VideoCapture and delivers a flat grey image."""

    def __init__(self, *_):
        self.frame = np.full((720, 1280, 3), 100, np.uint8)

    def isOpened(self):
        return True

    def read(self):
        return True, self.frame.copy()

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}.get(prop, 0)

    def set(self, *_):
        return True

    def release(self):
        pass


@pytest.fixture
def press(monkeypatch):
    """Install the fakes; call it with the keys to press, one per frame ("." is no key)."""
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    def install(keys):
        queue = iter(keys)
        monkeypatch.setattr(
            cv2, "waitKey", lambda _: {".": 255}.get(key := next(queue), ord(key)))

    return install


def test_enrolled_photos_are_clean(press, engine, tmp_path):
    engine.visible = [(FACE, 0)]
    press("     ")
    assert capture.enroll(engine, tmp_path) == 5
    photos = sorted(tmp_path.glob("*.jpg"))
    assert [p.stem for p in photos] == ["1_front", "2_left", "3_right", "4_up", "5_down"]
    # The original tool saved its green box and instructions into the photo.
    assert np.ptp(cv2.imread(str(photos[0]))) <= 2


def test_enrolment_can_redo_a_pose(press, engine, tmp_path):
    engine.visible = [(FACE, 0)]
    press("  rq")
    assert capture.enroll(engine, tmp_path) == 1
    assert [p.stem for p in tmp_path.glob("*.jpg")] == ["1_front"]


def test_enrolment_refuses_two_people(press, engine, tmp_path):
    engine.visible = [(FACE, 0), ((100, 220, 240, 280), 0)]
    press("  q")
    assert capture.enroll(engine, tmp_path) == 0


def test_live_test_ignores_frames_with_two_people(press, engine):
    engine.visible = [(FACE, 0.6)]
    press("a..pu..q")
    data = evaluation.live_test(engine, 0.363)
    assert (len(data.genuine), len(data.impostor)) == (3, 3)

    engine.visible = [(FACE, 0.6), ((100, 220, 240, 280), 0.1)]
    press("u...q")
    data = evaluation.live_test(engine, 0.363)
    assert data.impostor == []


def test_recording_is_saved(press, tmp_path):
    press("." * 10_000)
    path = tmp_path / "clip.mp4"
    frames = capture.record(path, seconds=1.2)
    video = RealCapture(str(path))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == frames > 1
    video.release()


@pytest.mark.parametrize("fps", [0.2, 29.97, 1019.27])
def test_any_measured_frame_rate_can_be_written(fps, tmp_path):
    path = tmp_path / "new" / "clip.mp4"
    frame = np.zeros((48, 64, 3), np.uint8)
    writer = open_writer(path, fps, frame)
    writer.write(frame)
    writer.release()
    assert path.stat().st_size > 0


def test_an_unwritable_video_is_reported(tmp_path):
    with pytest.raises(SourceError, match="Could not write"):
        open_writer(tmp_path, 30, np.zeros((48, 64, 3), np.uint8))  # a folder, not a file


def test_run_uses_the_window_and_keys(press, engine, monkeypatch, capsys):
    engine.visible = [(FACE, 0.7)]
    monkeypatch.setattr(cli, "load_engine", lambda _: engine)
    press("....r....q")
    assert cli.main(["run", "--tracker", "detect"]) == 0
    out = capsys.readouterr().out
    assert out.count("Locked on") == 2
    assert "Lock released by hand" in out


def test_run_without_enrolment_explains_itself(tmp_path, capsys):
    assert cli.main(["run", "--references", str(tmp_path)]) == 1
    assert "skytether enroll" in capsys.readouterr().err


def test_missing_camera_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(Camera, "isOpened", lambda _: False)
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    with pytest.raises(RuntimeError, match="No camera found"):
        CameraSource()
    assert cli.main(["cameras"]) == 1
    assert "No camera found" in capsys.readouterr().out
