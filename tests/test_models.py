"""End to end with the real models and public domain NASA photos."""

import cv2
import numpy as np
import pytest

from skytether.config import Config
from skytether.pipeline import State, TetherPipeline
from skytether.tracking import contains

pytestmark = pytest.mark.models


def view(image, width):
    scale = width / image.shape[1]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def test_only_the_enrolled_person_matches(real_engine, crew):
    faces = real_engine.detect(crew)
    scores = sorted((real_engine.score(crew, f) for f in faces), reverse=True)
    assert len(scores) >= 7
    assert scores[0] > 0.5
    assert scores[1] < 0.3


def test_locks_on_the_enrolled_person_and_stays(real_engine, crew):
    pipeline = TetherPipeline(real_engine)
    image = view(crew, 1280)
    results = [pipeline.process(image, i / 20) for i in range(25)]
    assert [r.event is not None for r in results].count(True) == 1
    assert contains(results[-1].target, (320, 431))  # second from the left


def test_zoom_recognises_a_face_too_small_to_match_directly(real_engine, crew):
    image = view(crew, 560)  # the face is about 16 pixels wide
    direct = max(real_engine.score(image, f) for f in real_engine.detect(image))
    threshold = Config().match_threshold
    assert direct < threshold

    pipeline = TetherPipeline(real_engine)
    results = [pipeline.process(image, i / 20) for i in range(12)]
    assert results[-1].state is State.LOCKED
    assert max(z.score for r in results for z in r.zooms) >= threshold


def test_lets_go_when_a_stranger_takes_the_same_place(real_engine, crew):
    pipeline = TetherPipeline(real_engine)
    image = view(crew, 1280)
    for i in range(10):
        pipeline.process(image, i / 20)
    assert pipeline.state is State.LOCKED

    # Put the crew member at x=815 where the enrolled person was, and nobody else.
    swapped = np.full_like(image, 128)
    swapped[300:560, 240:400] = image[250:510, 735:895]
    events = [pipeline.process(swapped, 0.5 + i / 20).event for i in range(60)]
    assert "Lock released: different person" in events
    assert pipeline.state is State.SEARCHING
