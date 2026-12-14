<p align="center">
  <img src="docs/assets/banner.svg" alt="SkyTether: a drone camera that knows one face and follows nobody else">
</p>

<p align="center">
  <a href="https://github.com/ahmad3a4/skytether/actions/workflows/ci.yml"><img src="https://github.com/ahmad3a4/skytether/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-3776ab?logo=python&logoColor=white" alt="Python 3.8 or newer">
  <img src="https://img.shields.io/badge/OpenCV-4.8%20to%205-5c3ee8?logo=opencv&logoColor=white" alt="OpenCV 4.8 to 5">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-48d660" alt="MIT license"></a>
</p>

SkyTether lets a drone follow one particular person. Show it your face once. It then picks you out of
a group, locks on, and flies an ArduPilot copter to keep you in the picture at a safe distance. The
vision runs in real time on an ordinary CPU, and works on its own with any webcam or video.

<p align="center">
  <img src="docs/assets/demo.webp" alt="The camera sweeps across seven astronauts, marks six as unknown and locks onto the one enrolled person">
</p>
<p align="center"><sub>Real output, enrolled from a single portrait. The camera movement is simulated over a NASA photo of the STS-114 crew.</sub></p>

## Highlights

- **Locks onto a person, not a position.** Three matches are needed to lock. After that, every
  visible face is checked twice a second, and the lock is released if a stranger has taken your place.
- **You can look away.** An object tracker follows your head and shoulders, so the lock can last up
  to 10 seconds without seeing your face.
- **Follows with care.** The drone moves only while your face is freshly confirmed, aims to stay
  5 metres away, backs off when you approach, and hovers when in doubt. The pilot takes over by
  switching mode.
- **Recognises distant faces.** Small faces are enlarged and checked again. At 15 pixels wide, that
  takes recognition from 56% to 89% of frames.
- **Webcam, video file or AirSim drone.** The same pipeline runs on all three.
- **Nothing leaves your computer.** Photos and video are processed locally and ignored by git.

## Quick start

You need Python 3.8 or newer and a webcam.

```sh
git clone https://github.com/ahmad3a4/skytether
cd skytether
pip install -e .

skytether enroll    # take five photos of yourself
skytether run       # start tracking
```

The two models (39 MB) are downloaded and checksum-verified the first time. In the tracking window,
press <kbd>R</kbd> to release the lock and <kbd>Q</kbd> to quit.

> [!NOTE]
> If `opencv-python` is already installed, remove it first with `pip uninstall opencv-python`.
> It conflicts with `opencv-contrib-python`, which has the trackers SkyTether needs.

## How it works

```mermaid
flowchart TD
    S["Frame from webcam, video or AirSim"] --> D["Detect faces (YuNet)"]
    D --> R{"Enrolled person?<br>(SFace)"}
    R -- "too small to tell" --> Z["Enlarge 4× and retry"]
    Z --> R
    R -- "no" --> D
    R -- "yes, 3 times" --> T["Locked: track head and shoulders (CSRT)"]
    T -- "twice a second" --> V{"Whose face<br>is visible?"}
    V -- "theirs, or none" --> T
    V -- "a stranger's, 3 times" --> D
```

The lock is also released if the target is lost for 2 seconds, or if the face has not been confirmed
for 10. [How it works](docs/how-it-works.md) explains each step and the settings behind it.

## Flying

<p align="center">
  <img src="docs/assets/follow.webp" alt="Simulated drone view: the drone turns and flies after the enrolled person, past three strangers, with a map of its path">
</p>
<p align="center"><sub>Simulated flight. The rendered view is all the pipeline sees; its MAVLink commands move a model copter. White is the drone, green the enrolled person, red the strangers.</sub></p>

```sh
pip install -e ".[fly]"
skytether follow --dry-run                           # show the commands, send nothing
skytether follow --vehicle udp:127.0.0.1:14550       # fly, in GUIDED mode
```

> [!CAUTION]
> Following has been tested with a model copter only, not in ArduPilot's simulator and not on a real
> drone. Read [Flying](docs/flying.md) before connecting anything with propellers.

## Results

**Telling people apart.** The enrolled person was filmed for 30 seconds moving around a room (588
frames with a face). The strangers are 4,307 photos of 1,680 people from
[Labeled Faces in the Wild](https://en.wikipedia.org/wiki/Labeled_Faces_in_the_Wild).

| Threshold | Enrolled person accepted | Strangers accepted |
|:---------:|:------------------------:|:------------------:|
| 0.300 | 96.9% | 1.16% |
| **0.363** (default) | **95.4%** | **0.07%** |
| 0.400 | 94.4% | 0.00% |
| 0.450 | 93.0% | 0.00% |

These are single frames. In the full pipeline, the same recording gave one lock after 0.15 seconds,
held to the end.

**Recognising at a distance.** The same recording, shrunk to imitate distance:

| Face width | Direct | With zoom |
|:----------:|:------:|:---------:|
| 32 px | 93% | 93% |
| 22 px | 91% | 95% |
| **15 px** | **56%** | **89%** |
| 10 px | 39% | 55% |

**Speed.** Time per 1280×720 frame while locked, on an Intel Core i5-13400 with no GPU:

| Tracker | Median | Lock on the test recording |
|---------|:------:|----------------------------|
| `csrt` (default) | 32 ms | Held throughout |
| `kcf` | 12 ms | Lost once, for about 2 seconds |

**Following.** In the 36-second simulated flight above, the estimated distance was off by 0.17 m on
average, the person stayed within 7° of the centre once the drone had turned to them, and the drone
never came closer than 3.8 m. The model has no wind and a person of known size, so expect worse
outdoors.

**Read these with care.** Only one person has been enrolled in these tests, in one room. The
strangers are from a different camera, which makes them easier to tell apart than people filmed in
the same place. Measure your own setup with `skytether benchmark`.

## Commands

| Command | What it does |
|---------|--------------|
| `skytether enroll` | Photographs you in five poses |
| `skytether run` | Tracks the enrolled person on screen |
| `skytether follow` | Flies an ArduPilot drone after them |
| `skytether cameras` | Lists the available cameras |
| `skytether record` | Records a clip for testing |
| `skytether test-video FILE` | Reports detection, matching and speed on a video |
| `skytether test-live` | Measures accuracy with people in front of the camera |
| `skytether benchmark` | Compares thresholds against photos of other people |

Useful options for `run`:

```sh
skytether run --source flight.mp4 --save tracked.mp4   # process a video and save the result
skytether run --source 1 --tracker kcf                 # second camera, faster tracker
skytether run --source airsim                          # AirSim drone, see docs/airsim.md
skytether run --threshold 0.40                         # stricter matching
```

Or use it from Python:

```python
import cv2
from skytether import FaceEngine, TetherPipeline
from skytether.sources import open_source

engine = FaceEngine()
engine.enroll(cv2.imread("me.jpg"))
pipeline = TetherPipeline(engine)

with open_source("flight.mp4") as source:
    for frame, timestamp in source:
        result = pipeline.process(frame, timestamp)
        print(result.state, result.target)  # target is (x, y, width, height) or None
```

## Project layout

```
src/skytether/
├── pipeline.py      search, lock and verify: the core logic
├── recognition.py   face detection and matching
├── tracking.py      object trackers and box geometry
├── follow.py        flight control: when to move, and how fast
├── vehicle.py       MAVLink link to ArduPilot
├── sources.py       webcam, video file and AirSim
├── overlay.py       on-screen display
├── capture.py       enrolment and recording
├── evaluation.py    accuracy measurements
├── models.py        model download and verification
├── config.py        every setting in one place
└── cli.py           the skytether command
tests/               state machine, flight safety, and end to end with real models
scripts/             flight simulation, demo and distance benchmark
docs/                design notes, flying guide and AirSim setup
```

## Limitations

- **It has not flown for real.** The follow controller has only been tested on a model copter.
- **It does not see obstacles.** It also flies backwards blind when you walk towards it.
- **It needs a clear view of your face.** At 1280×720, recognition gets unreliable beyond about 9 m.
- **It is not a security system.** There is no liveness check, so a photo of your face can fool it.
- **It tracks one enrolled person at a time.**
- **The AirSim source is untested in the simulator.** It is covered by tests with a simulated client.

## Roadmap

- [x] Follow controller for ArduPilot
- [ ] Test following in ArduPilot SITL, then on a real drone
- [ ] Measure speed on a Raspberry Pi
- [ ] Evaluate with more enrolled people, and with strangers filmed by the same camera

## Responsible use

Face recognition identifies people, so enrol only people who have agreed to it, and follow the
privacy and drone laws where you are. Enrolled photos and recordings stay in `data/`, which git
ignores. Delete that folder to remove them.

## Development

```sh
pip install -e ".[dev]"
ruff check .
pytest
```

## Credits

Built by [Ahmad Yaseen](https://github.com/ahmad3a4) as a graduation project.

It stands on [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(MIT) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
(Apache 2.0) from the OpenCV Zoo, and on [OpenCV](https://opencv.org). The photos in the demo and
tests are public domain works by NASA, which does not endorse this project.

Released under the [MIT License](LICENSE).
