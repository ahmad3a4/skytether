"""Closed-loop flight test without a simulator: the real pipeline flies a simple model copter.

A pinhole camera on the copter renders people standing in a field. The pipeline sees only those
images; its commands go through the MAVLink link to the copter, which moves the camera.

    python scripts/simulate_follow.py                                  # print a flight log
    python scripts/simulate_follow.py --save docs/assets/follow.webp   # also render it

The copter is a first-order model with no wind. It checks the logic, not flight performance.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from pymavlink import mavutil

from skytether import Config, FaceEngine, State, TetherPipeline
from skytether.follow import FACE_HEIGHT, FollowConfig, Pilot
from skytether.vehicle import Vehicle

ROOT = Path(__file__).parent.parent
ASSETS = ROOT / "tests" / "assets"
FPS = 15
SIZE = (1280, 720)
mavlink = mavutil.mavlink


class ModelCopter:
    """Stands in for a pymavlink connection and for the aircraft behind it."""

    def __init__(self, altitude=4.0, mode=4, armed=True):  # mode 4 is GUIDED in ArduCopter
        self.position = np.array([0.0, 0.0, altitude])  # north, east, up
        self.yaw = self.pitch = 0.0
        self.mode, self.armed = mode, armed
        self.sent: list = []
        self._velocity = np.zeros(3)  # forward, right, up
        self._wanted = np.zeros(3)
        self._yaw_rate = self._wanted_yaw_rate = 0.0
        self._inbox: deque = deque()
        self._since_command = 0.0
        self.mav = self  # pymavlink exposes the sending methods as connection.mav
        self._report()

    # What pymavlink offers

    def recv_match(self, type=None, blocking=False, timeout=None):
        while self._inbox:
            message = self._inbox.popleft()
            if type is None or message.get_type() == type:
                return message
        return None

    def command_long_send(self, *_):
        pass

    def set_position_target_local_ned_send(self, _time, _system, _component, frame, mask, *values):
        assert frame == mavlink.MAV_FRAME_BODY_OFFSET_NED
        vx, vy, vz, yaw_rate = values[3], values[4], values[5], values[10]
        self.sent.append((vx, vy, vz, yaw_rate))
        # Follow the type mask, as ArduPilot does: an ignored field has no effect.
        if not mask & mavlink.POSITION_TARGET_TYPEMASK_VX_IGNORE:
            self._wanted = np.array([vx, vy, -vz], float)
        ignore_yaw = mask & mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
        self._wanted_yaw_rate = 0.0 if ignore_yaw else yaw_rate
        self._since_command = 0.0

    def close(self):
        pass

    # The aircraft

    def advance(self, dt: float) -> None:
        self._since_command += dt
        if self._since_command > 3:  # ArduPilot stops when commands stop
            self._wanted, self._wanted_yaw_rate = np.zeros(3), 0.0
        acceleration = np.clip((self._wanted - self._velocity) / 0.4, -2.5, 2.5)
        self._velocity += acceleration * dt
        self._yaw_rate += (self._wanted_yaw_rate - self._yaw_rate) * min(1, dt / 0.2)
        self.yaw += self._yaw_rate * dt
        # Accelerating and air drag both tilt the nose down, and the camera with it.
        self.pitch = -math.atan((acceleration[0] + 0.3 * self._velocity[0]) / 9.81)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        forward, right, up = self._velocity * dt
        self.position += (c * forward - s * right, s * forward + c * right, up)
        self._report()

    def _report(self) -> None:
        base = mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        if self.armed:
            base |= mavlink.MAV_MODE_FLAG_SAFETY_ARMED
        north, east, up = self.position
        for message in (
            mavlink.MAVLink_heartbeat_message(
                mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA, base, self.mode,
                mavlink.MAV_STATE_ACTIVE, 3),
            mavlink.MAVLink_attitude_message(0, 0, self.pitch, self.yaw, 0, 0, 0),
            mavlink.MAVLink_global_position_int_message(
                0, 0, 0, 0, int(up * 1000), 0, 0, 0, 0),
        ):
            message._header = mavlink.MAVLink_header(message.get_msgId(), srcSystem=1,
                                                     srcComponent=1)
            self._inbox.append(message)


@dataclass
class Person:
    """An upright picture that always faces the camera."""

    image: np.ndarray  # BGRA
    scale: float  # metres per pixel
    face_center: float  # pixels from the top
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))  # north, east
    facing: bool = True


def cut_out(photo: np.ndarray, x: int, y: int, w: int, h: int, face: tuple) -> Person:
    """Separate one person, whose face box is `face`, from the background of the crew photo."""
    crop = photo[y : y + h, x : x + w].copy()
    fx, fy, fw, fh = face[0] - x, face[1] - y, face[2], face[3]
    mask = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
    cx = fx + fw // 2
    mask[max(fy - fh // 4, 0) : fy + fh, max(cx - fw, 0) : cx + fw] = cv2.GC_PR_FGD
    mask[fy : fy + fh, fx : fx + fw] = cv2.GC_FGD
    mask[fy + fh + fh // 3 :, max(cx - fw, 0) : cx + fw] = cv2.GC_PR_FGD
    mask[fy + fh + fh // 3 : fy + 4 * fh, cx - fw // 2 : cx + fw // 2] = cv2.GC_FGD
    mask[:, :2] = mask[:, -2:] = cv2.GC_BGD
    cv2.grabCut(crop, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(alpha)
    if count > 1:
        alpha[labels != 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = 0
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    return Person(np.dstack([crop, alpha]), FACE_HEIGHT / fh, fy + fh / 2)


def load_people(engine: FaceEngine) -> list[Person]:
    """The enrolled person first, then three crew mates."""
    photo = cv2.imread(str(ASSETS / "crew.jpg"))
    faces = sorted((f for f in engine.detect(photo) if f.box[3] > 45), key=lambda f: f.box[0])
    faces.sort(key=lambda f: engine.score(photo, f), reverse=True)
    people = []
    for face in faces[:1] + sorted(faces[1:], key=lambda f: f.box[0])[1:4]:
        x, y, w, h = face.box
        left, top = max(x - int(1.5 * w), 0), max(y - h // 2, 0)
        bottom = min(y + int(8.3 * h), photo.shape[0])
        people.append(cut_out(photo, left, top, 4 * w, bottom - top, face.box))
    return people


class VirtualCamera:
    """Renders the field as seen from the copter."""

    def __init__(self, people: list[Person], fov: float = 70):
        self.people = people
        self.focal = SIZE[0] / 2 / math.tan(math.radians(fov) / 2)

    def _project(self, copter: ModelCopter, points: np.ndarray) -> np.ndarray:
        """World points (north, east, up) to (x, y, depth)."""
        relative = points - copter.position
        c, s = math.cos(copter.yaw), math.sin(copter.yaw)
        ahead, right, up = (relative[:, 0] * c + relative[:, 1] * s,
                            -relative[:, 0] * s + relative[:, 1] * c, relative[:, 2])
        c, s = math.cos(copter.pitch), math.sin(copter.pitch)
        depth, up = ahead * c + up * s, -ahead * s + up * c
        safe = np.maximum(depth, 1e-3)
        return np.column_stack([SIZE[0] / 2 + self.focal * right / safe,
                                SIZE[1] / 2 - self.focal * up / safe, depth])

    def render(self, copter: ModelCopter) -> np.ndarray:
        width, height = SIZE
        horizon = int(height / 2 + self.focal * math.tan(copter.pitch))
        rows = np.arange(height)[:, None]
        sky = np.array([226, 190, 150]) + np.clip((rows - horizon + 300) / 300, 0, 1) * 22
        grass = np.array([86, 138, 112]) - np.clip((rows - horizon) / 400, 0, 1) * 26
        frame = np.repeat(np.where(rows < horizon, sky, grass)[:, None, :], width, axis=1)
        frame = frame.astype(np.uint8)
        self._grid(frame, copter)
        for person in sorted(self.people, reverse=True,
                             key=lambda p: np.hypot(*(p.position - copter.position[:2]))):
            self._draw(frame, copter, person)
        return frame

    def _grid(self, frame, copter) -> None:
        steps = np.linspace(-40, 40, 161)
        base = np.round(copter.position[:2] / 2) * 2
        for offset in range(-40, 41, 2):
            for line in (np.column_stack([steps + base[0], np.full(161, offset + base[1])]),
                         np.column_stack([np.full(161, offset + base[0]), steps + base[1]])):
                points = self._project(copter, np.column_stack([line, np.zeros(161)]))
                points = points[points[:, 2] > 0.5][:, :2]
                points = np.clip(points, -5000, 5000).astype(np.int32)
                cv2.polylines(frame, [points], False, (96, 150, 124), 1, cv2.LINE_AA)

    def _draw(self, frame, copter, person: Person) -> None:
        h, w = person.image.shape[:2]
        offset = person.position - copter.position[:2]
        distance = np.hypot(*offset)
        if distance < 0.3:
            return
        sideways = np.array([-offset[1], offset[0]]) / distance * w * person.scale / 2
        left, right = person.position - sideways, person.position + sideways
        top = h * person.scale
        corners = self._project(copter, np.array(
            [[*left, top], [*right, top], [*right, 0], [*left, 0]]))
        if (corners[:, 2] < 0.3).any():
            return
        image = person.image
        if not person.facing:  # turned away: no face to see
            image = image.copy()
            y, x = int(person.face_center), w * 3 // 8
            r = round(FACE_HEIGHT / person.scale * 0.6)
            cv2.ellipse(image, (x + w // 16 - 2, y), (round(r * 0.85), r), 0, 0, 360,
                        (44, 58, 78, 255), -1, cv2.LINE_AA)
        # Shrink first: warping straight to a much smaller size would alias the face.
        shrink = min(1.0, 1.5 * abs(corners[3, 1] - corners[0, 1]) / h)
        image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        matrix = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners[:, :2]))
        x1, y1 = np.clip(np.floor(corners[:, :2].min(axis=0)), 0, SIZE).astype(int)
        x2, y2 = np.clip(np.ceil(corners[:, :2].max(axis=0)), 0, SIZE).astype(int)
        if x1 >= x2 or y1 >= y2:
            return
        shift = np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]], float)
        warped = cv2.warpPerspective(image, shift @ matrix, (int(x2 - x1), int(y2 - y1)))
        alpha = warped[:, :, 3:] / 255
        view = frame[y1:y2, x1:x2]
        view[:] = (view * (1 - alpha) + warped[:, :, :3] * alpha).astype(np.uint8)


def walk(t: float) -> tuple[np.ndarray, bool]:
    """Where the enrolled person is at time `t`, and whether they face the camera."""
    keys = np.array([(0, 8, 2), (4, 8, 2), (12, 11, 9), (17, 11, 9),
                     (25, 7, 15), (28, 7, 15), (31, 7, 12.5), (36, 7, 12.5)], float)
    position = np.array([np.interp(t, keys[:, 0], keys[:, i]) for i in (1, 2)])
    return position, not 13 <= t < 16


@dataclass
class Sample:
    time: float
    distance: float
    altitude: float
    bearing: float  # degrees off the centre of the image
    state: State
    status: str


def fly(duration: float = 36.0, config: FollowConfig | None = None, route=walk, on_frame=None,
        engine: FaceEngine | None = None, copter: ModelCopter | None = None) -> list[Sample]:
    """Run the closed loop and return one sample per frame."""
    if engine is None:
        engine = FaceEngine(ROOT / "models")
        engine.enroll(cv2.imread(str(ASSETS / "portrait.jpg")))
    people = load_people(engine)
    for person, position in zip(people[1:], [(10, -1), (13, 4), (13, 13)]):
        person.position = np.array(position, float)
    owner = people[0]
    copter = copter or ModelCopter()
    camera = VirtualCamera(people)
    pilot = Pilot(Vehicle("model", connection=copter), config)
    pipeline = TetherPipeline(engine, Config(verify_interval=0.25))

    samples = []
    for i in range(round(duration * FPS)):
        now = i / FPS
        owner.position, owner.facing = route(now)
        frame = camera.render(copter)
        result = pipeline.process(frame, now)
        status = pilot.step(result, frame.shape, now)
        offset = owner.position - copter.position[:2]
        bearing = math.degrees(math.atan2(offset[1], offset[0]) - copter.yaw)
        samples.append(Sample(now, float(np.hypot(*offset)), float(copter.position[2]),
                              (bearing + 180) % 360 - 180, result.state, status))
        if on_frame:
            on_frame(frame, result, status, copter, people)
        copter.advance(1 / FPS)
    pilot.stop()
    return samples


class Recorder:
    """Annotates frames, adds a map seen from above, and saves an animated WebP."""

    def __init__(self):
        from skytether.overlay import Overlay
        self._overlay = Overlay()
        self._trail, self._frames = [], []

    def __call__(self, frame, result, status, copter, people) -> None:
        from PIL import Image
        self._overlay.draw(frame, result, status=status)
        self._map(frame, copter, people)
        if len(self._trail) % 2:  # 7.5 frames per second keeps the file small
            small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            self._frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

    def _map(self, frame, copter, people) -> None:
        size, scale = 250, 11.5
        x0, y0 = frame.shape[1] - size - 16, frame.shape[0] - size - 16
        panel = frame[y0 : y0 + size, x0 : x0 + size]
        panel[:] = (panel * 0.25 + np.array([28, 22, 18]) * 0.75).astype(np.uint8)

        def place(position):
            return int(20 + (position[1] + 2) * scale), int(size - 20 - (position[0] + 2) * scale)

        here = place(copter.position)
        self._trail.append(here)
        cv2.polylines(panel, [np.array(self._trail)], False, (235, 214, 64), 1, cv2.LINE_AA)
        for side in (-35, 35):
            angle = copter.yaw + math.radians(side)
            cv2.line(panel, here, (int(here[0] + 34 * math.sin(angle)),
                                   int(here[1] - 34 * math.cos(angle))), (235, 214, 64), 1,
                     cv2.LINE_AA)
        for index, person in enumerate(people):
            color = (96, 214, 72) if index == 0 else (72, 72, 235)
            cv2.circle(panel, place(person.position), 6, color, -1, cv2.LINE_AA)
        cv2.circle(panel, here, 6, (255, 255, 255), -1, cv2.LINE_AA)

    def save(self, path: Path) -> None:
        self._frames[0].save(path, save_all=True, append_images=self._frames[1:],
                             duration=round(2000 / FPS), loop=0, quality=55, method=6)
        print(f"{path}: {len(self._frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", type=Path, metavar="FILE.webp")
    args = parser.parse_args()
    recorder = Recorder() if args.save else None
    samples = fly(on_frame=recorder)
    print(f"{'time':>5}  {'distance':>8}  {'altitude':>8}  {'bearing':>7}  status")
    for sample in samples[:: 2 * FPS]:
        print(f"{sample.time:>4.0f}s  {sample.distance:>6.1f} m  {sample.altitude:>6.1f} m  "
              f"{sample.bearing:>+6.0f}°  {sample.status}")
    print(f"Closest approach: {min(s.distance for s in samples):.1f} m")
    if recorder:
        recorder.save(args.save)


if __name__ == "__main__":
    main()
