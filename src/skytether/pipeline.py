"""The search / lock / verify state machine. It knows nothing about cameras or windows."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from .config import Config
from .recognition import Box, Face, FaceEngine
from .tracking import clip, contains, create_tracker, iou, scale_around_center, target_box


class State(Enum):
    SEARCHING = "SEARCHING"
    LOCKED = "LOCKED"


@dataclass
class ScoredFace:
    face: Face
    score: float


@dataclass
class ZoomCheck:
    region: Box  # where the crop came from
    preview: np.ndarray  # the enlarged crop
    score: float


@dataclass
class FrameResult:
    state: State
    target: Box | None = None  # the locked person, when there is one
    faces: list[ScoredFace] = field(default_factory=list)  # faces examined in this frame
    zooms: list[ZoomCheck] = field(default_factory=list)
    event: str | None = None  # set on the frame where the lock is gained or lost
    confirmed: Face | None = None  # the enrolled person's face, if verified in this very frame


class TetherPipeline:
    """Feed it frames in order; it reports who is where and whether it is locked on.

    Searching: every face is scored against the enrolled photos, and faces too small to
    recognise are enlarged and tried again. Several matches in a row are needed to lock.

    Locked: an object tracker follows the head and shoulders, so turning away is fine.
    Twice a second any visible face is checked. Seeing no face is not evidence against
    the lock; repeatedly seeing somebody else's face is.
    """

    def __init__(self, engine: FaceEngine, config: Config | None = None):
        self.engine = engine
        self.config = config or Config()
        self._frame_index = 0
        self.release()

    def release(self) -> None:
        """Drop any lock and go back to searching."""
        self.state = State.SEARCHING
        self._votes: deque[bool] = deque(maxlen=self.config.confirm_window)
        self._target: Box | None = None
        self._tracker = None
        self._rejections = 0
        self._last_seen = self._last_identity = self._last_verify = 0.0

    def process(self, frame: np.ndarray, now: float) -> FrameResult:
        """Handle one frame. `now` is its time in seconds and must not go backwards."""
        self._frame_index += 1
        if self.state is State.LOCKED:
            return self._follow(frame, now)
        return self._search(frame, now)

    # Searching

    def _search(self, frame: np.ndarray, now: float) -> FrameResult:
        cfg = self.config
        result = FrameResult(State.SEARCHING)
        for face in self.engine.detect(frame):
            result.faces.append(ScoredFace(face, self.engine.score(frame, face)))
        result.faces.sort(key=lambda s: s.score, reverse=True)

        best = result.faces[0] if result.faces else None
        if best and best.score < cfg.match_threshold:
            # Once something has matched, zoom on every frame so it can be confirmed quickly.
            if any(self._votes) or self._frame_index % cfg.zoom_every == 0:
                small = [s for s in result.faces if s.face.width < cfg.zoom_max_face]
                for scored in small[: cfg.zoom_limit]:
                    self._zoom(frame, scored, result)
            best = max(result.faces, key=lambda s: s.score)

        matched = best is not None and best.score >= cfg.match_threshold
        self._votes.append(matched)
        if matched and sum(self._votes) >= cfg.confirm_hits:
            self.state = result.state = State.LOCKED
            self._last_identity = self._last_verify = now
            self._anchor(frame, best.face, now)
            result.target = self._target
            result.confirmed = best.face
            result.event = f"Locked on (score {best.score:.2f})"
        return result

    def _zoom(self, frame: np.ndarray, scored: ScoredFace, result: FrameResult) -> None:
        """Re-score a small face from an enlarged crop, keeping the better of the two scores."""
        cfg = self.config
        height, width = frame.shape[:2]
        region = clip(
            scale_around_center(scored.face.box, cfg.zoom_context, cfg.zoom_context), width, height
        )
        x, y, w, h = region
        enlarged = cv2.resize(
            frame[y : y + h, x : x + w], None,
            fx=cfg.zoom_scale, fy=cfg.zoom_scale, interpolation=cv2.INTER_CUBIC,
        )
        score = -1.0
        # The crop can include neighbours, so only accept a face sitting on the original one.
        fx, fy, fw, fh = scored.face.box
        original = ((fx - x) * cfg.zoom_scale, (fy - y) * cfg.zoom_scale,
                    fw * cfg.zoom_scale, fh * cfg.zoom_scale)
        candidates = [f for f in self.engine.detect(enlarged) if contains(original, f.center)]
        if candidates:
            same = max(candidates, key=lambda f: iou(f.box, original))
            score = self.engine.score(enlarged, same)
            scored.score = max(scored.score, score)
        result.zooms.append(ZoomCheck(region, enlarged, score))

    # Locked

    def _follow(self, frame: np.ndarray, now: float) -> FrameResult:
        cfg = self.config
        result = FrameResult(State.LOCKED)

        if self._tracker is not None:
            found, box = self._tracker.update(frame)
            if found:
                self._target = tuple(int(v) for v in box)
                self._last_seen = now

        # Without a tracker, face detection is also what moves the box, so run it more often.
        interval = cfg.verify_interval if self._tracker is not None else 0.1
        reason = None
        if now - self._last_verify >= interval:
            self._last_verify = now
            reason = self._verify(frame, now, result)
        if reason is None and now - self._last_seen > cfg.lost_timeout:
            reason = "target lost"
        if reason is None and now - self._last_identity > cfg.identity_timeout:
            reason = f"face not confirmed for {cfg.identity_timeout:g}s"

        if reason is not None:
            self.release()
            result.state = State.SEARCHING
            result.event = f"Lock released: {reason}"
        else:
            result.target = self._target
        return result

    def _verify(self, frame: np.ndarray, now: float, result: FrameResult) -> str | None:
        """Check visible faces against the enrolled person. Returns a reason to let go, or None."""
        cfg = self.config
        in_target = None
        for face in self.engine.detect(frame):
            scored = ScoredFace(face, self.engine.score(frame, face))
            if contains(self._target, face.center):
                if scored.score < cfg.match_threshold and face.width < cfg.zoom_max_face:
                    self._zoom(frame, scored, result)
                if in_target is None or scored.score > in_target.score:
                    in_target = scored
            result.faces.append(scored)

        best = max(result.faces, key=lambda s: s.score, default=None)
        if best is not None and best.score >= cfg.match_threshold:
            self._rejections = 0
            self._last_identity = now
            result.confirmed = best.face
            # Correct the tracker when it has drifted away from the confirmed face.
            if self._tracker is None or iou(self._target, target_box(best.face.box)) < 0.5:
                self._anchor(frame, best.face, now)
        elif in_target is not None:
            if in_target.score < cfg.reject_threshold:
                self._rejections += 1
                if self._rejections >= cfg.max_rejections:
                    return "different person"
            elif self._tracker is None:
                self._anchor(frame, in_target.face, now)
        return None

    def _anchor(self, frame: np.ndarray, face: Face, now: float) -> None:
        """(Re)start tracking from a face."""
        height, width = frame.shape[:2]
        self._target = clip(target_box(face.box), width, height)
        self._last_seen = now
        self._tracker = create_tracker(self.config.tracker)
        if self._tracker is not None:
            self._tracker.init(frame, self._target)
