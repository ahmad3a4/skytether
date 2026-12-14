# How it works

SkyTether is a small state machine ([`pipeline.py`](../src/skytether/pipeline.py)) on top of two
pretrained networks and a classical object tracker. It takes frames and timestamps and returns
where the enrolled person is. It knows nothing about cameras, windows or simulators.

## Searching

1. **Detect.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
   finds every face.
2. **Recognise.** [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
   turns each face into a 128-number embedding. Its score is the cosine similarity to the closest
   enrolled photo.
3. **Zoom.** Every third frame, faces narrower than 64 px that did not match are cropped with some
   surroundings, enlarged 4× and recognised again. The higher score counts. The crop may contain
   neighbours, so only a face at the original position is accepted.
4. **Confirm.** Three matches within five frames are needed to lock. A single lucky frame is not
   enough.

### Why the zoom does not sharpen

An earlier version also equalised the histogram and sharpened the enlarged crop. On the test
recording, plain enlargement did better: for faces about 16 px wide it recognised 90% of frames,
against 81% with the extra processing. Enlarging adds no detail, but it helps the detector place
the eyes, nose and mouth, and recognition depends on that alignment.

## Locked

An object tracker (CSRT, or KCF for speed) follows a box around the head and shoulders. It does
not need the face, so the person can turn around.

A tracker alone would follow whatever ends up inside its box, so twice a second SkyTether looks for
faces and compares them with the enrolled photos:

| What it sees | What it does |
|--------------|--------------|
| A face scoring **0.363 or more** | Identity confirmed. If the box has drifted, it is moved to that face. |
| A face in the box scoring **below 0.20** | Counts against the lock. Three in a row release it. |
| A face in the box scoring **in between** | Not sure: no effect. Blur and steep angles land here. |
| **No face** | No effect. Turning away is not evidence of being someone else. |

The lock is also released when the tracker loses its target for 2 seconds, or when the face has not
been confirmed for 10 seconds. The second rule covers the case where the person has left and the
tracker is stuck on the background.

Every timeout is in seconds of video time, not in frames, so behaviour is the same at 10 and 60 FPS.

## Tuning

All numbers live in [`config.py`](../src/skytether/config.py). The most useful ones:

| Setting | Default | Raise it to | Lower it to |
|---------|---------|-------------|-------------|
| `match_threshold` | 0.363 | accept fewer strangers | recognise in worse conditions |
| `confirm_hits` | 3 | be surer before locking | lock sooner |
| `identity_timeout` | 10 s | allow longer periods facing away | let go of a wrong target sooner |
| `zoom_max_face` | 64 px | zoom on larger faces too | save time |

Check any change of threshold against strangers as well as the enrolled person:

```sh
skytether benchmark --genuine my_clip.mp4 --impostors folder_of_other_faces/
```
