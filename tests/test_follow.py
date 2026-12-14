"""Following: the controller, the conditions for flying, and the MAVLink link."""

import math
import socket
import threading
import time

import numpy as np
import pytest
from pymavlink import mavutil
from simulate_follow import ModelCopter

from skytether import cli
from skytether.follow import FACE_HEIGHT, Command, FollowConfig, Follower, Pilot
from skytether.pipeline import FrameResult, State
from skytether.recognition import Face
from skytether.tracking import target_box
from skytether.vehicle import Vehicle, VehicleError

SHAPE = (720, 1280, 3)
FOCAL = 640 / math.tan(math.radians(35))  # for the default 70 degree lens
GUIDED, LOITER = 4, 5  # ArduCopter mode numbers


def seen(distance=5.0, bearing=0.0, elevation=0.0, confirmed=True, width_factor=1.0):
    """A locked result with the person at a distance (m) and direction (degrees)."""
    h = round(FOCAL * FACE_HEIGHT / distance)
    w = max(1, round(h * 0.76 * width_factor))
    x = 640 + FOCAL * math.tan(math.radians(bearing)) - w / 2
    y = 360 - FOCAL * math.tan(math.radians(elevation)) - h / 2
    face = Face((round(x), round(y), w, h), 0.9, np.zeros(15))
    return FrameResult(State.LOCKED, target=target_box(face.box),
                       confirmed=face if confirmed else None)


def command(result, config=None, altitude=5.0, pitch=0.0):
    return Follower(config).update(result, SHAPE, 0.0, altitude, pitch)


# The controller

def test_hovers_without_a_lock():
    c = command(FrameResult(State.SEARCHING))
    assert (c.forward, c.down, c.yaw_rate) == (0, 0, 0)


def test_holds_still_when_the_person_is_centred_at_the_right_distance():
    c = command(seen())
    assert (c.forward, c.yaw_rate) == (0, 0)
    assert c.down == pytest.approx(0, abs=0.02)


def test_turns_towards_the_person():
    assert command(seen(bearing=10)).yaw_rate > 0  # on the right: turn right
    assert command(seen(bearing=-10)).yaw_rate < 0


def test_keeps_its_distance():
    assert command(seen(distance=8)).forward > 0
    assert command(seen(distance=3)).forward < 0


def test_speeds_are_limited():
    cfg = FollowConfig()
    far = command(seen(distance=40, elevation=-30))
    assert far.forward == cfg.max_approach
    assert far.down == cfg.max_climb
    assert command(seen(distance=0.5)).forward == -cfg.max_retreat
    assert abs(command(seen(bearing=34)).yaw_rate) <= math.radians(cfg.max_yaw_rate)


def test_turns_before_approaching():
    c = command(seen(distance=10, bearing=30))
    assert c.forward == 0
    assert c.yaw_rate > 0


def test_a_face_turned_sideways_does_not_look_further_away():
    assert command(seen(width_factor=0.5)).forward == 0


def test_only_turns_when_the_face_is_not_confirmed():
    follower = Follower()
    assert follower.update(seen(distance=10), SHAPE, 0.0, 5).forward > 0
    hidden = seen(distance=10, bearing=10, confirmed=False)
    assert follower.update(hidden, SHAPE, 0.5, 5).forward > 0  # still fresh
    late = follower.update(hidden, SHAPE, 1.5, 5)
    assert late.forward == late.down == 0
    assert late.yaw_rate > 0


def test_distance_is_forgotten_with_the_lock():
    follower = Follower()
    follower.update(seen(distance=10), SHAPE, 0.0, 5)
    follower.update(FrameResult(State.SEARCHING), SHAPE, 0.1, 5)
    assert follower.update(seen(confirmed=False), SHAPE, 0.2, 5).forward == 0


def test_altitude_limits():
    cfg = FollowConfig(min_altitude=2.5, max_altitude=10)
    below, above = seen(elevation=-20), seen(elevation=20)
    assert command(below, cfg, altitude=5).down > 0
    assert command(below, cfg, altitude=2.5).down == 0
    assert command(below, cfg, altitude=2.0).down < 0  # already too low: climb
    assert command(above, cfg, altitude=10).down == 0
    assert command(below, cfg, altitude=None).down == 0


def test_camera_tilt_is_compensated():
    # Nose down by 10 degrees, a person level with the camera appears 10 degrees up.
    c = command(seen(elevation=10), pitch=math.radians(-10))
    assert c.down == pytest.approx(0, abs=0.02)


@pytest.mark.parametrize("bad", [{"distance": 1}, {"fov": 5}, {"min_altitude": 0},
                                 {"min_altitude": 20}])
def test_unsafe_settings_are_refused(bad):
    with pytest.raises(ValueError):
        FollowConfig(**bad)


# When it may fly

class Flight:
    """A pilot on a model copter, stepped by hand."""

    def __init__(self, **copter):
        self.copter = ModelCopter(**copter)
        self.pilot = Pilot(Vehicle("model", connection=self.copter))
        self.now = 0.0

    def step(self, result):
        self.copter.advance(0.05)
        self.now += 0.05
        return self.pilot.step(result, SHAPE, self.now)


def test_follows_in_guided():
    flight = Flight()
    assert flight.step(seen(distance=8)).startswith("following")
    assert flight.copter.sent[-1][0] > 0


@pytest.mark.parametrize(("copter", "reason"), [
    ({"mode": LOITER}, "LOITER"), ({"armed": False}, "not armed"), ({"altitude": 1.0}, "climb")])
def test_sends_nothing_unless_it_may_fly(copter, reason):
    flight = Flight(**copter)
    assert reason in flight.step(seen(distance=8))
    flight.pilot.stop()
    assert flight.copter.sent == []


def test_waits_for_a_confirmed_person_before_taking_control():
    flight = Flight()
    flight.step(FrameResult(State.SEARCHING))
    flight.step(seen(confirmed=False))
    assert flight.copter.sent == []


def test_changing_mode_takes_control_back():
    flight = Flight()
    flight.step(seen(distance=8))
    count = len(flight.copter.sent)
    flight.copter.mode = LOITER
    for _ in range(5):
        flight.step(seen(distance=8))
    flight.pilot.stop()
    assert len(flight.copter.sent) == count


def test_hovers_when_the_lock_is_lost_and_when_stopping():
    flight = Flight()
    flight.step(seen(distance=8))
    flight.step(FrameResult(State.SEARCHING))
    assert flight.copter.sent[-1] == (0, 0, 0, 0)
    flight.step(seen(distance=8))
    flight.pilot.stop()
    assert flight.copter.sent[-1] == (0, 0, 0, 0)


def test_stops_when_heartbeats_stop():
    flight = Flight()
    flight.step(seen(distance=8))
    count = len(flight.copter.sent)
    status = flight.pilot.step(seen(distance=8), SHAPE, flight.now + 5)
    assert "no heartbeat" in status
    assert len(flight.copter.sent) == count


# The MAVLink link

class Autopilot(threading.Thread):
    """The other end of a TCP link: sends heartbeats and collects what it receives."""

    def __init__(self):
        super().__init__(daemon=True)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.address = f"tcp:127.0.0.1:{port}"
        self.received = []
        self.running = True
        self._link = mavutil.mavlink_connection(f"tcpin:127.0.0.1:{port}", source_system=1)

    def run(self):
        mavlink = mavutil.mavlink
        mav = self._link.mav
        while self.running:
            message = self._link.recv_match(blocking=False)
            if message is not None:
                self.received.append(message)
                continue
            # A ground station shares the link. It must not be mistaken for the autopilot.
            mav.srcSystem = 255
            mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 4)
            mav.srcSystem = 1
            mav.heartbeat_send(mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
                               1 | mavlink.MAV_MODE_FLAG_SAFETY_ARMED, GUIDED, 4)
            mav.attitude_send(0, 0, -0.1, 0, 0, 0, 0)
            mav.global_position_int_send(0, 0, 0, 0, 5250, 0, 0, 0, 0)
            time.sleep(0.02)
        self._link.close()


def test_commands_over_a_real_link():
    autopilot = Autopilot()
    autopilot.start()
    vehicle = Vehicle(autopilot.address)
    kind = "SET_POSITION_TARGET_LOCAL_NED"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and (
            vehicle.blocked(time.monotonic()) or vehicle.altitude is None
            or not any(m.get_type() == kind for m in autopilot.received)):
        vehicle.poll(time.monotonic())
        vehicle.send(Command(forward=1.5, down=-0.5, yaw_rate=0.3))
        time.sleep(0.02)
    assert vehicle.blocked(time.monotonic()) is None
    assert vehicle.mode == "GUIDED"
    assert vehicle.altitude == 5.25
    assert vehicle.pitch == pytest.approx(-0.1)
    autopilot.running = False
    autopilot.join(5)
    vehicle.close()

    message = next(m for m in autopilot.received if m.get_type() == kind)
    assert (message.vx, message.vy, message.vz) == pytest.approx((1.5, 0, -0.5))
    assert message.yaw_rate == pytest.approx(0.3)
    assert message.target_system == 1
    mavlink = mavutil.mavlink
    assert message.coordinate_frame == mavlink.MAV_FRAME_BODY_OFFSET_NED
    # The first version of this project set the bit that makes ArduPilot ignore the yaw rate.
    for used in ("VX", "VY", "VZ", "YAW_RATE"):
        assert not message.type_mask & getattr(mavlink, f"POSITION_TARGET_TYPEMASK_{used}_IGNORE")
    assert not message.type_mask & mavlink.POSITION_TARGET_TYPEMASK_FORCE_SET


def test_no_flight_controller_is_reported():
    with pytest.raises(VehicleError, match="No ArduPilot heartbeat"):
        Vehicle("udpin:127.0.0.1:0", timeout=1)


def test_refuses_to_fly_from_a_recording(capsys):
    assert cli.main(["follow", "--vehicle", "udp:127.0.0.1:14550", "--source", "clip.mp4"]) == 1
    assert "recorded video" in capsys.readouterr().err
    assert cli.main(["follow", "--dry-run", "--distance", "1"]) == 1
    assert "at least 3 m" in capsys.readouterr().err


# The whole loop, with the real models

@pytest.mark.models
def test_follows_a_walking_person(real_engine):
    from simulate_follow import fly
    samples = fly(duration=14, engine=real_engine)
    assert min(s.distance for s in samples) > 4
    assert min(s.altitude for s in samples) > 2.3
    settled = [s for s in samples if s.time > 3]
    assert max(abs(s.bearing) for s in settled) < 12
    assert samples[-1].distance < 6.5  # the person walked about 8 m


@pytest.mark.models
def test_never_moves_for_strangers(real_engine):
    from simulate_follow import fly
    copter = ModelCopter()
    elsewhere = np.array([-50.0, 0.0]), True
    fly(duration=4, engine=real_engine, copter=copter, route=lambda _: elsewhere)
    assert copter.sent == []
    assert copter.position[:2].tolist() == [0, 0]
