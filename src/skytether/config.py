"""Every tunable number in one place."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Identity. Scores are cosine similarities against the closest enrolled photo.
    match_threshold: float = 0.363  # at or above: this is the enrolled person (SFace default)
    reject_threshold: float = 0.20  # below: this is somebody else. In between: not sure.

    # Locking on: `confirm_hits` matches within the last `confirm_window` frames.
    confirm_hits: int = 3
    confirm_window: int = 5

    # Distant faces are cropped, upscaled and recognised again.
    zoom_max_face: int = 64  # only faces narrower than this many pixels
    zoom_context: float = 4.0  # crop this many face-widths around the face
    zoom_scale: int = 4  # then enlarge by this factor
    zoom_every: int = 3  # frames between zoom checks
    zoom_limit: int = 3  # faces per zoom check

    # Staying locked. All times are in seconds, so behaviour does not depend on frame rate.
    tracker: str = "auto"  # auto, csrt, kcf or detect
    verify_interval: float = 0.5  # how often to look for a face and check it
    max_rejections: int = 3  # consecutive "somebody else" results before letting go
    identity_timeout: float = 10.0  # let go if the face has not been confirmed for this long
    lost_timeout: float = 2.0  # let go if the tracker has lost the target for this long
