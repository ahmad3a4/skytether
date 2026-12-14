"""Turns a locked target into flight commands that keep the person centred, at a distance."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pipeline import FrameResult, State

# Height of the face box YuNet draws around an adult, in metres. Height is used rather than width
# because a face turned sideways looks narrower, which would make the person seem further away.
FACE_HEIGHT = 0.21
MIN_DISTANCE = 3.0  # the closest following distance that can be asked for


@dataclass(frozen=True)
class FollowConfig:
    distance: float = 5.0  # metres to keep from the person
    fov: float = 70.0  # horizontal field of view of the camera, in degrees
    min_altitude: float = 2.5  # metres above the take-off point
    max_altitude: float = 15.0

    max_approach: float = 2.0  # m/s towards the person
    max_retreat: float = 1.5  # m/s away from them, which is flying blind
    max_climb: float = 0.7  # m/s up or down
    max_yaw_rate: float = 45.0  # degrees per second

    distance_gain: float = 0.7  # m/s per metre of error
    climb_gain: float = 0.5
    yaw_gain: float = 1.2  # rad/s per radian of error
    distance_deadband: float = 0.4  # metres
    yaw_deadband: float = 2.0  # degrees

    face_timeout: float = 1.0  # seconds a confirmed face stays valid for moving
    max_bearing: float = 25.0  # degrees; turn towards the person before approaching

    def __post_init__(self):
        if self.distance < MIN_DISTANCE:
            raise ValueError(f"The following distance must be at least {MIN_DISTANCE:g} m")
        if not 20 <= self.fov <= 150:
            raise ValueError("The field of view must be between 20 and 150 degrees")
        if not 0 < self.min_altitude < self.max_altitude:
            raise ValueError("The minimum altitude must be above zero and below the maximum")


@dataclass(frozen=True)
class Command:
    """Body-frame velocity. All zero means hover."""

    forward: float = 0.0  # m/s
    down: float = 0.0  # m/s
    yaw_rate: float = 0.0  # rad/s, positive turns right
    note: str = "hover"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class Follower:
    """Proportional controller. Moves only while the person's identity is freshly confirmed."""

    def __init__(self, config: FollowConfig | None = None):
        self.config = config or FollowConfig()
        self._reset()

    def _reset(self) -> None:
        self._confirmed_at = -math.inf
        self.distance: float | None = None  # metres, smoothed
        self._height_error = 0.0  # metres the face is above the camera

    def update(self, result: FrameResult, frame_shape, now: float,
               altitude: float | None = None, pitch: float = 0.0) -> Command:
        """`altitude` is above take-off; `pitch` is the aircraft's, in radians, nose up positive."""
        cfg = self.config
        if result.state is not State.LOCKED or result.target is None:
            self._reset()
            return Command(note="hover: no lock")

        height, width = frame_shape[:2]
        focal = width / 2 / math.tan(math.radians(cfg.fov) / 2)

        if result.confirmed is not None:
            _, y, _, h = result.confirmed.box
            measured = focal * FACE_HEIGHT / max(h, 1)
            self.distance = measured if self.distance is None else (self.distance + measured) / 2
            # The camera tilts with the aircraft, so its pitch is part of the angle to the face.
            elevation = pitch + math.atan((height / 2 - (y + h / 2)) / focal)
            self._height_error = self.distance * math.sin(elevation)
            self._confirmed_at = now

        x, _, w, _ = result.target
        bearing = math.atan((x + w / 2 - width / 2) / focal)
        yaw_rate = 0.0
        if abs(bearing) > math.radians(cfg.yaw_deadband):
            limit = math.radians(cfg.max_yaw_rate)
            yaw_rate = _clamp(cfg.yaw_gain * bearing, -limit, limit)

        if now - self._confirmed_at > cfg.face_timeout or self.distance is None:
            return Command(yaw_rate=yaw_rate, note="turning only: face not visible")

        error = self.distance - cfg.distance
        forward = 0.0
        if abs(error) > cfg.distance_deadband:
            forward = _clamp(cfg.distance_gain * error, -cfg.max_retreat, cfg.max_approach)
        if abs(bearing) > math.radians(cfg.max_bearing):
            forward = min(forward, 0.0)

        climb = _clamp(cfg.climb_gain * self._height_error, -cfg.max_climb, cfg.max_climb)
        if altitude is None:
            climb = 0.0
        else:  # slow down towards the limits; climb back if already below the lower one
            climb = _clamp(climb, cfg.min_altitude - altitude, cfg.max_altitude - altitude)
            climb = _clamp(climb, -cfg.max_climb, cfg.max_climb)
        return Command(forward, -climb, yaw_rate, f"following at {self.distance:.1f} m")


class Pilot:
    """Decides whether SkyTether may fly the aircraft right now, and does so.

    It never arms, takes off or changes mode. The operator flies to a safe height and switches to
    GUIDED; switching to any other mode takes control back at once.
    """

    def __init__(self, vehicle, config: FollowConfig | None = None):
        self.vehicle = vehicle
        self.follower = Follower(config)
        self._engaged = False

    def step(self, result: FrameResult, frame_shape, now: float) -> str:
        """Process one frame and return a status line."""
        self.vehicle.poll(now)
        blocked = self.vehicle.blocked(now)
        if blocked:
            self._engaged = False
            return f"Not flying: {blocked}"
        if not self._engaged:
            # Send nothing until there is someone to follow, so a take-off is not interrupted.
            minimum = self.follower.config.min_altitude
            if self.vehicle.altitude is None or self.vehicle.altitude < minimum:
                return f"Not flying: climb above {minimum:g} m first"
            if result.confirmed is None:
                return "Ready: waiting for a lock"
            self._engaged = True
        command = self.follower.update(
            result, frame_shape, now, self.vehicle.altitude, self.vehicle.pitch)
        self.vehicle.send(command)
        return describe(command)

    def stop(self) -> None:
        """Hover, if SkyTether was flying."""
        if self._engaged:
            self.vehicle.send(Command())
            self._engaged = False


def describe(command: Command) -> str:
    def signed(value: float, digits: int) -> str:
        return f"{round(value, digits) + 0.0:+.{digits}f}"  # adding zero turns -0.0 into 0.0

    return (f"{command.note}   forward {signed(command.forward, 1)}   "
            f"up {signed(-command.down, 1)} m/s   "
            f"yaw {signed(math.degrees(command.yaw_rate), 0)} deg/s")
