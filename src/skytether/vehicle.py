"""MAVLink connection to an ArduPilot multicopter, real or simulated."""

from __future__ import annotations

from .follow import Command

LINK_TIMEOUT = 3.0  # seconds without a heartbeat before the link counts as lost


class VehicleError(RuntimeError):
    """The flight controller could not be reached."""


class Vehicle:
    """Reads mode, altitude and pitch, and sends velocity commands."""

    def __init__(self, address: str, baud: int = 921600, timeout: float = 30, connection=None):
        try:
            from pymavlink import mavutil
        except ImportError as error:
            raise VehicleError('Flying needs pymavlink. Run: pip install -e ".[fly]"') from error
        self._mavutil = mavutil
        mavlink = mavutil.mavlink
        # Use the velocity and the yaw rate; ignore every other field. Forgetting to leave
        # YAW_RATE_IGNORE out makes ArduPilot drop the yaw command without any error.
        self._mask = (
            mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
            | mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        )
        if connection is None:
            try:
                connection = mavutil.mavlink_connection(
                    address, baud=baud, source_system=1,
                    source_component=mavlink.MAV_COMP_ID_ONBOARD_COMPUTER)
            except Exception as error:  # socket and serial errors differ by platform
                raise VehicleError(f"Could not open {address}: {error}") from error
        self._link = connection
        self.mode: str | None = None
        self.armed = False
        self.altitude: float | None = None  # metres above the take-off point
        self.pitch = 0.0  # radians, nose up positive
        self._last_heartbeat: float | None = None

        heartbeat = self._wait_for_autopilot(timeout)
        if heartbeat is None:
            self.close()
            raise VehicleError(f"No ArduPilot heartbeat on {address} within {timeout:g} seconds")
        self._system = heartbeat.get_srcSystem()
        self._component = heartbeat.get_srcComponent()
        for message in (mavlink.MAVLINK_MSG_ID_ATTITUDE,
                        mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT):
            self._link.mav.command_long_send(
                self._system, self._component, mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0, message, 100_000, 0, 0, 0, 0, 0)  # every 100 ms

    def _is_autopilot(self, message) -> bool:
        # Ground stations and gimbals send heartbeats too.
        return message.autopilot == self._mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA

    def _wait_for_autopilot(self, timeout: float):
        for _ in range(max(1, round(timeout))):
            message = self._link.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            if message is not None and self._is_autopilot(message):
                return message
        return None

    def poll(self, now: float) -> None:
        """Read everything that has arrived."""
        while True:
            message = self._link.recv_match(blocking=False)
            if message is None:
                return
            if message.get_srcSystem() != self._system:
                continue
            kind = message.get_type()
            if kind == "HEARTBEAT" and self._is_autopilot(message):
                self.mode = self._mavutil.mode_string_v10(message)
                self.armed = bool(
                    message.base_mode & self._mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self._last_heartbeat = now
            elif kind == "ATTITUDE":
                self.pitch = message.pitch
            elif kind == "GLOBAL_POSITION_INT":
                self.altitude = message.relative_alt / 1000

    def blocked(self, now: float) -> str | None:
        """Why SkyTether may not fly right now, or None if it may."""
        if self._last_heartbeat is None or now - self._last_heartbeat > LINK_TIMEOUT:
            return "no heartbeat from the flight controller"
        if not self.armed:
            return "not armed"
        if self.mode != "GUIDED":
            return f"mode is {self.mode}, not GUIDED"
        return None

    def send(self, command: Command) -> None:
        self._link.mav.set_position_target_local_ned_send(
            0, self._system, self._component,
            self._mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED, self._mask,
            0, 0, 0,
            command.forward, 0, command.down,
            0, 0, 0,
            0, command.yaw_rate)

    def close(self) -> None:
        self._link.close()
