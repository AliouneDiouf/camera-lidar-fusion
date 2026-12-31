# Camera and Lidar Fusion

**Follow cars, cyclists and pedestrians in meters around a moving car, and keep following them when a sensor fails.** One extended Kalman filter per object, written from scratch, corrected in turn by a camera and a lidar. Tested on real recordings from KITTI.

![A cyclist and a van followed from the camera and from above. The lidar is switched off for 2 seconds and the tracking goes on](docs/demo.gif)

*The lidar is switched off for 2 seconds. The cyclist keeps the same number, and the ellipse, the doubt of the filter, grows along the distance, where the camera is weak.*

**On a drive kept for the final test, the median position error is 0.58 m with both sensors, against 1.40 m with the camera alone.** [Results and limits](#results).

## Why two sensors

| | Camera | Lidar |
|---|---|---|
| What is it? | Yes: car, cyclist, person | No: only points |
| In which direction? | Precise, about 0.7° | Precise |
| How far? | Rough: 10 to 25 % of the distance | Precise, a few tens of centimeters |

## How it works

```mermaid
flowchart LR
    A[Camera image] --> B[YOLO11m<br/>name, direction, rough distance]
    L[Lidar points] --> G[Groups of points<br/>precise position]
    P[Predict<br/>constant speed on the ground] --> C1[Correct with the camera<br/>curved measurement, EKF]
    B --> C1
    C1 --> C2[Correct with the lidar<br/>linear measurement]
    G --> C2
    C2 --> T[Position, speed and doubt<br/>of each object]
    T --> P
```

| Idea | What it does |
|---|---|
| **One filter, two corrections** | The correction is the same for both sensors. Only the measurement matrix `H` and its doubt `R` change. If a sensor is missing, its correction is skipped |
| **Fixed to the ground** | The GPS and inertial unit remove the motion of our own car, so a parked car has a speed of zero |
| **The lidar helps to decide who is who** | The points inside a camera box give its distance, which separates two cars in the same direction |
| **The lidar teaches the camera** | While both work, the filter learns the real size of each object. If the lidar fails, the camera guesses the distance better |
| **The camera keeps the lidar honest** | The lidar alone would happily follow a guardrail. A working camera must confirm each object from time to time |

## Results

Compared with the 3D positions labelled by KITTI, for the visible objects between 3 and 40 m.

| Drive | Its role | Sensors | Median error | 95 % below | Followed | Number changes |
|---|---|---|---|---|---|---|
| **0056** | **Final test, run once** | Camera | 1.40 m | 2.38 m | 82 % | 0 |
| | | **Both** | **0.58 m** | **1.03 m** | **91 %** | 8 |
| 0014 | Used to fix the design | Camera | 1.35 m | 2.57 m | 61 % | 0 |
| | | Both | 0.47 m | 1.38 m | 82 % | 13 |
| 0005 | Used to choose the settings | Camera | 0.68 m | 1.90 m | 62 % | 1 |
| | | Both | 0.19 m | 0.61 m | 98 % | 1 |

**When a sensor fails for 2 seconds** (the cyclist of drive 0005, mean of 6 failures)

| | Median error | Followed |
|---|---|---|
| No failure | 0.10 m | 100 % |
| Lidar off | 0.51 m | 100 % |
| Camera off | 0.08 m | 100 % |
| Both off | 0.28 m, during the first second only | 50 % |

### What went wrong first

The first version worked well on drive 0005 and failed on drive 0014: 69 % of the objects followed and 21 number changes. It followed the guardrail as if it were a car, and lost fast oncoming traffic. Those were design flaws, fixed as described above. Since drive 0014 was used to fix them, a third drive, 0056, was kept for the final test and run once, with the code frozen.

### Limits

- Three short drives, all from the same day. Drive 0056 is also an easy one: most of its labelled positions belong to a single car ahead. Its few distant cyclist positions are mostly missed, because the camera does not detect them.
- A few false objects still appear for a moment, and these scores do not count them.
- The lidar only touches the visible side of an object. Its center is deduced from a typical size, which costs a few tens of centimeters on vehicles.
- "Camera" still uses the GPS of our car, and guesses the distance from the height of the box.
- The program works on recordings, not in real time.

## Install

Python 3.10 or later.

```bash
git clone https://github.com/AliouneDiouf/camera-lidar-fusion.git
cd camera-lidar-fusion
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**The data.** Create a free account on the [KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php). For drives `2011_09_26_drive_0005`, `0014` and `0056`, download *synced+rectified data* and *tracklets*. Put the zip files in a folder named `kitti`, without unzipping them.

## Run

```bash
python first_look.py kitti 0005 40                  # the lidar points on one image
python run.py kitti --drive 0005 --lidar-off 60 80  # video, with a failure of the lidar
python evaluate.py kitti 0056                       # scores
```

The YOLO weights are downloaded at the first run, and the detections are cached.

![One image, the lidar seen from above, both together, and the resulting distances](docs/first_look.jpg)

## Files

| File | Role |
|---|---|
| `first_look.py` | From a lidar point to a pixel, and the distance of a detected object |
| `kitti.py` | Reads the recordings, the position of our car and the true positions |
| `sensors.py` | What each sensor measures, separately |
| `fusion.py` | The extended Kalman filter and the association |
| `run.py`, `evaluate.py` | The video and the scores |

## Credits and license

The recordings come from [KITTI](https://www.cvlibs.net/datasets/kitti/) (CC BY-NC-SA 3.0) and are not included here: A. Geiger, P. Lenz, C. Stiller and R. Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. The images above are derived from it, under the same license. Detection uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), so the code is released under [AGPL-3.0](LICENSE).

## Author

**Alioune Badara Diouf**, R&D engineer in robotics, computer vision and AI agents. [Website](https://aliounediouf.github.io) · [GitHub](https://github.com/AliouneDiouf)
