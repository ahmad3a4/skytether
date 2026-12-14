"""The lock state machine, driven by a fake engine and an explicit clock."""

import pytest

from skytether.config import Config
from skytether.pipeline import State, TetherPipeline
from skytether.tracking import contains

NEAR = (600, 300, 100, 120)  # large enough to skip the zoom check
SMALL = (600, 300, 20, 24)
OWNER, UNSURE, STRANGER = 0.7, 0.28, 0.05


@pytest.fixture
def pipeline(engine):
    # "detect" keeps these tests independent of how CSRT behaves on blank frames.
    return TetherPipeline(engine, Config(tracker="detect"))


def run(pipeline, frame, seconds, start=0.0, fps=20):
    """Process `seconds` of identical frames; return the events and the end time."""
    events = []
    for i in range(round(seconds * fps)):
        result = pipeline.process(frame, start + i / fps)
        if result.event:
            events.append(result.event)
    return events, start + seconds


def lock(pipeline, engine, frame):
    engine.visible = [(NEAR, OWNER)]
    _, now = run(pipeline, frame, 0.5)
    assert pipeline.state is State.LOCKED
    return now


def test_one_matching_frame_is_not_enough(pipeline, engine, frame):
    engine.visible = [(NEAR, OWNER)]
    states = [pipeline.process(frame, i / 20).state for i in range(3)]
    assert states == [State.SEARCHING, State.SEARCHING, State.LOCKED]


def test_never_locks_on_a_stranger(pipeline, engine, frame):
    engine.visible = [(NEAR, STRANGER), ((200, 300, 100, 120), UNSURE)]
    events, _ = run(pipeline, frame, 5)
    assert events == []
    assert pipeline.state is State.SEARCHING


def test_locks_on_the_owner_among_strangers(pipeline, engine, frame):
    engine.visible = [((100, 300, 100, 120), STRANGER), (NEAR, OWNER)]
    run(pipeline, frame, 0.5)
    assert contains(pipeline.process(frame, 0.5).target, (650, 360))


def test_distant_owner_is_found_by_zooming(pipeline, engine, frame):
    engine.visible = [(SMALL, UNSURE)]
    engine.zoomed_score = OWNER
    events, _ = run(pipeline, frame, 0.5)
    assert len(events) == 1
    assert pipeline.state is State.LOCKED


def test_turning_away_briefly_keeps_the_lock(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    engine.visible = []
    events, now = run(pipeline, frame, 1.5, now)
    engine.visible = [(NEAR, OWNER)]
    more, _ = run(pipeline, frame, 3, now)
    assert events + more == []


def test_an_uncertain_score_keeps_the_lock(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    engine.visible = [(NEAR, UNSURE)]
    events, _ = run(pipeline, frame, 5, now)
    assert events == []


def test_a_stranger_taking_over_releases_the_lock(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    engine.visible = [(NEAR, STRANGER)]
    events, _ = run(pipeline, frame, 3, now)
    assert events == ["Lock released: different person"]


def test_lock_follows_the_owner_not_the_position(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    moved = (900, 300, 100, 120)
    engine.visible = [(NEAR, STRANGER), (moved, OWNER)]
    events, now = run(pipeline, frame, 2, now)
    assert events == []
    assert contains(pipeline.process(frame, now).target, (950, 360))


def test_leaving_the_frame_releases_the_lock(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    engine.visible = []
    events, _ = run(pipeline, frame, 4, now)
    assert events == ["Lock released: target lost"]


def test_a_lock_expires_without_confirmation(pipeline, engine, frame):
    now = lock(pipeline, engine, frame)
    engine.visible = [(NEAR, UNSURE)]
    events, _ = run(pipeline, frame, 12, now)
    assert events == ["Lock released: face not confirmed for 10s"]


def test_timing_does_not_depend_on_frame_rate(engine, frame):
    for fps in (10, 60):
        pipeline = TetherPipeline(engine, Config(tracker="detect"))
        now = lock(pipeline, engine, frame)
        engine.visible = []
        assert run(pipeline, frame, 1.8, now, fps)[0] == []
        assert run(pipeline, frame, 1.0, now + 1.8, fps)[0] == ["Lock released: target lost"]


def test_manual_release(pipeline, engine, frame):
    lock(pipeline, engine, frame)
    pipeline.release()
    assert pipeline.state is State.SEARCHING
