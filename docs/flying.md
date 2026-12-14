# Flying

`skytether follow` flies an ArduPilot multicopter so that the enrolled person stays in the centre of
the picture, at a set distance. It sends velocity and yaw-rate commands over MAVLink.

> [!CAUTION]
> This has been tested with a simple model copter only: **not** in ArduPilot's simulator and **not**
> on a real drone. Go through the steps below in order. Keep a pilot on the transmitter, stay away
> from bystanders, and follow your local drone laws.

## What it will and will not do

It never arms, takes off, lands or changes mode. It sends commands only while **all** of these hold:

- the aircraft is armed and in **GUIDED** mode
- it is above the minimum altitude
- heartbeats are arriving
- the enrolled person has been confirmed

**Switching to any other mode, such as LOITER, takes control back at once.** Set this up on a
transmitter switch before anything else.

| Situation | What the drone does |
|-----------|---------------------|
| Person confirmed | Turns towards them, keeps the distance, centres them vertically |
| Person more than 25° off centre | Turns first, then approaches |
| Face not confirmed for 1 second | Turns to keep them in view, but does not move |
| Lock lost | Hovers |
| Program or camera stops | Hovers; ArduPilot also stops by itself when commands stop arriving |

## Limits

| Setting | Default | Option |
|---------|---------|--------|
| Distance it aims for | 5 m; cannot be set below 3 m | `--distance` |
| Minimum altitude | 2.5 m above take-off | `--min-altitude` |
| Maximum altitude | 15 m | `--max-altitude` |
| Speed towards the person | 2 m/s | `FollowConfig` |
| Speed away from them | 1.5 m/s | `FollowConfig` |
| Climb and descent | 0.7 m/s | `FollowConfig` |
| Turning | 45°/s | `FollowConfig` |

The drone does not see obstacles, and when it backs away it flies blind. If someone walks towards it
faster than it can retreat, only the minimum altitude keeps it above their head, so do not lower
that. Also set up a geofence in ArduPilot: it keeps working if this program does not.

## Step 1: without a drone

Install the extra packages and watch the commands that would be sent:

```sh
pip install -e ".[fly]"
skytether follow --dry-run --source auto
```

Move to your left and right and check that the yaw value follows. Then calibrate the distance: stand
a measured 5 m from the camera and adjust `--fov` until the displayed distance matches. A wrong value
makes the drone keep the wrong distance.

## Step 2: in the simulator

Start [ArduPilot SITL](https://ardupilot.org/dev/docs/sitl-simulator-software-in-the-loop.html) with
an output to UDP port 14550, take off, and switch to GUIDED:

```sh
skytether follow --vehicle udp:127.0.0.1:14550
```

Your webcam now steers the simulated drone. Check that it turns towards you, backs off when you come
close, and stops when you leave the picture or change mode. The webcam does not move with the drone, so
it keeps turning for as long as you are off centre.

## Step 3: on the drone, propellers off

You need a companion computer, such as a Raspberry Pi 4 or 5, and a flight controller running
ArduPilot Copter. Wire the TELEM 2 port to the Pi:

| Flight controller | Raspberry Pi |
|-------------------|--------------|
| GND | Pin 6 (GND) |
| TX | Pin 10 (GPIO 15, RX) |
| RX | Pin 8 (GPIO 14, TX) |

**Do not connect the 5 V wire.** Power the Pi from its own regulator.

Set `SERIAL2_PROTOCOL` to `2` and `SERIAL2_BAUD` to `921` on the flight controller. On the Pi, run
`sudo raspi-config`, open Interface Options, then Serial Port, and answer *No* to the login shell and
*Yes* to the hardware port. Then:

```sh
skytether follow --vehicle /dev/serial0 --no-display --tracker kcf
```

The `kcf` tracker is less than half the work of the default one. Speed on a Pi has not been measured:
check it before relying on it.

The camera must face forward and be fixed to the frame, because the pitch of the aircraft is taken
into account. Do not use a stabilised gimbal without changing that.

## Step 4: in the air

Pick a large open space with no wind and no bystanders. Take off and climb in LOITER, hover at about
5 m, face the person, and switch to GUIDED. Keep your thumb on the mode switch.
