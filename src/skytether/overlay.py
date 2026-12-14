"""Draws what the pipeline sees onto the frame."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .config import Config
from .pipeline import FrameResult, State

GREEN = (96, 214, 72)
RED = (72, 72, 235)
CYAN = (235, 214, 64)
AMBER = (48, 176, 250)
DARK = (28, 22, 18)
FONT = cv2.FONT_HERSHEY_SIMPLEX

PREVIEW_FRAMES = 10  # keep the last zoom on screen this long so it does not flicker


class Overlay:
    def __init__(self, config: Config | None = None):
        self._threshold = (config or Config()).match_threshold
        self._preview = None
        self._preview_color = CYAN
        self._preview_age = 0

    def draw(self, frame: np.ndarray, result: FrameResult, fps: float | None = None,
             status: str | None = None) -> np.ndarray:
        """Draw on `frame` in place and return it. `status` is shown along the bottom."""
        unit = max(frame.shape[0] / 720, 0.5)
        line = max(1, round(2 * unit))
        locked = result.state is State.LOCKED

        if locked and result.target is not None:
            self._corners(frame, result.target, GREEN, line + 1)
            self._label(frame, "LOCKED", result.target, GREEN, unit)
        else:
            for scored in result.faces:
                match = scored.score >= self._threshold
                color = GREEN if match else RED
                x, y, w, h = scored.face.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, line)
                name = "Match" if match else "Unknown"
                text = f"{name} {max(scored.score, 0):.2f}"
                self._label(frame, text, scored.face.box, color, unit)
            for zoom in result.zooms:
                self._corners(frame, zoom.region, CYAN, line)

        self._draw_preview(frame, result, unit)

        color = GREEN if locked else AMBER
        text = result.state.value + (f"   {fps:.0f} FPS" if fps else "")
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.7 * unit, line)
        pad = round(12 * unit)
        cv2.rectangle(frame, (0, 0), (tw + pad * 4, th + pad * 2), DARK, -1)
        cv2.circle(frame, (pad + pad // 2, pad + th // 2), pad // 2, color, -1, cv2.LINE_AA)
        cv2.putText(frame, text, (pad * 3, pad + th), FONT, 0.7 * unit, color, line, cv2.LINE_AA)
        if status:
            self._label(frame, status, (0, frame.shape[0], 0, 0), color, unit)
        return frame

    def _draw_preview(self, frame, result, unit):
        if result.zooms and result.state is State.SEARCHING:
            best = max(result.zooms, key=lambda z: z.score)
            size = round(180 * unit)
            scale = size / best.preview.shape[0]
            self._preview = cv2.resize(best.preview, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_AREA)
            self._preview_color = GREEN if best.score >= self._threshold else CYAN
            self._preview_age = 0
        if self._preview is None:
            return
        self._preview_age += 1
        h, w = self._preview.shape[:2]
        margin = round(16 * unit)
        x, y = frame.shape[1] - w - margin, margin
        if self._preview_age > PREVIEW_FRAMES or x < 0 or y + h > frame.shape[0]:
            self._preview = None
            return
        frame[y : y + h, x : x + w] = self._preview
        cv2.rectangle(frame, (x, y), (x + w, y + h), self._preview_color, max(1, round(2 * unit)))
        self._label(frame, "ZOOM", (x, y + h, w, 0), self._preview_color, unit * 0.8)

    @staticmethod
    def _label(frame, text, box, color, unit):
        scale, thickness = 0.55 * unit, max(1, round(1.5 * unit))
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
        pad = max(3, round(5 * unit))
        x = max(0, min(box[0], frame.shape[1] - tw - 2 * pad))
        y = max(th + 2 * pad, box[1] - pad)
        cv2.rectangle(frame, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
        cv2.putText(frame, text, (x + pad, y - pad), FONT, scale, DARK, thickness, cv2.LINE_AA)

    @staticmethod
    def _corners(frame, box, color, thickness):
        x, y, w, h = box
        arm = max(6, min(w, h) // 4)
        for cx, dx in ((x, arm), (x + w, -arm)):
            for cy, dy in ((y, arm), (y + h, -arm)):
                cv2.line(frame, (cx, cy), (cx + dx, cy), color, thickness, cv2.LINE_AA)
                cv2.line(frame, (cx, cy), (cx, cy + dy), color, thickness, cv2.LINE_AA)


class FpsMeter:
    """Smoothed frames per second."""

    def __init__(self):
        self._last = None
        self.value = None

    def tick(self) -> float | None:
        now = time.perf_counter()
        if self._last is not None:
            current = 1 / max(now - self._last, 1e-6)
            self.value = current if self.value is None else 0.9 * self.value + 0.1 * current
        self._last = now
        return self.value
