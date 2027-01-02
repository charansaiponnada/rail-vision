# 🚆 Rail Vision

**An AI front camera that watches the track ahead of a train.**

[![Camera picture, preprocessing, detection, and danger zone with alerts](docs/media/demo.webp)](docs/media/demo.mp4)

*Real cab footage. Click to watch the full 28 seconds with sound.*

> [!WARNING]
> This is a research prototype. It is not certified, and must never control or advise a real train.

## 🌟 Highlights

- **Finds the rails by geometry**, with no training data, and follows them around curves
- **Draws a 2.5 m danger zone** in real measurements, using the rail gauge as a ruler
- **Looks twice at the far track** to catch distant people, down to 15 pixels tall in tests with drawn
  figures
- **Never guesses green**: a signal it expects but cannot read counts as Red
- **Sounds different for every alert**, and logs each one with a snapshot
- **Runs on an ordinary laptop** with no GPU, live at about 3 frames per second

## ℹ️ Overview

A train at 160 km/h covers a kilometre in under 23 seconds, so a driver needs the earliest warning
possible. Rail Vision looks through a forward-facing camera, works out where the train is going, and
warns about people, vehicles and animals in its path. It also reads signals.

```mermaid
flowchart LR
    V[Video] --> T[Find rails] --> Z[Danger zone] --> A[Alerts]
    V --> D[Detect objects] --> Z
    D --> S[Read signals] --> A
```

It was built for Indian Railways challenge IC0000000170. Most of it is plain geometry and clear rules
that you can read and test. Only object detection uses a neural network, the pretrained
[YOLOX-s](https://github.com/Megvii-BaseDetection/YOLOX).

### 📊 How well does it work?

It is a promising start, not a finished system. All samples are small.

| | Result | Tested on |
|---|---|---|
| ✅ Danger zone | Within 0.85 m of lidar, out to 90 m | One real scene, rails marked by hand |
| ✅ Signals | 6 of 10 right, and no mistake on the unsafe side | Real photos from India, none showing Green |
| ⚠️ Speed | 233 ms per frame | Laptop without a GPU |
| ❌ False alarms | About 390 per hour, far too many | The clip above, where all three obstacle alarms are false |
| ❔ Missed obstacles | Not measured yet | Needs labelled railway images |

Night, real fog, thermal cameras and Indian cab footage are untested. The
[gap report](docs/phase-6.md#gap-report-against-the-specification) lists everything still missing.

### 🧊 The same track in 3D

[![Real cab camera on the left, its 3D reconstruction on the right, with the same detection run on both](docs/media/twin.webp)](docs/media/twin.mp4)

*Left: real camera. Right: a 3D Gaussian splat of the same place, built from that video. Click for the
full 12 seconds, at 40% speed.*

The aim is to test the system on views that were never filmed. So far that is realistic for the track
and danger zone: the rails were found in both pictures in all 120 frames, typically 1 pixel apart. It is
not for obstacles, which mostly disappear in the blur far away. [How it was made](docs/phase-7.md).

### ✍️ Author

Created by [Charan Sai Ponnada](https://github.com/charansaiponnada).

## 🚀 Usage

Watch it work live, in a window with sound (Windows only):

```bash
uv run python scripts/live.py configs/tosno.yaml
```

Or make a video like the one above:

```bash
uv run python scripts/demo.py configs/tosno.yaml --stages
```

The video, event log and alert snapshots are saved in `outputs/`. Every alert becomes one line in the
log, shortened here:

```json
{"t": 12.4, "frame": 310, "type": "signal", "class": "red", "speed_kmph": 190.0, "alert": "red"}
```

To use your own footage, copy [`configs/tosno.yaml`](configs/tosno.yaml) and describe your camera and
track gauge. Please don't go onto railway property to film.

## ⬇️ Installation

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/)
and, to make videos, [ffmpeg](https://ffmpeg.org/). uv installs the right Python version for you.

```bash
git clone https://github.com/charansaiponnada/rail-vision
cd rail-vision
uv sync
uv run python scripts/download.py
```

The last line downloads the model and sample media, about 75 MB. Developed and tested on Windows 11.

## 💭 Feedback and contributing

Found a problem or have an idea? [Open an issue](https://github.com/charansaiponnada/rail-vision/issues).
Two things would help most:

- **Cab footage from Indian railways** that you have permission to share
- **Experience training detectors** on railway scenes, to bring the false alarms down

Run the tests with `uv run pytest` before sending a change.

## 📖 Learn more

- [Plan](PLAN.md): design, risks and current status
- [Track and danger zone](docs/phase-2.md) · [Far-track detection](docs/phase-3.md) ·
  [Signals](docs/phase-4.md) · [Alerts](docs/phase-5.md) · [Speed, live mode and fog](docs/phase-6.md) ·
  [3D track](docs/phase-7.md)
- [Pipeline code](src/railvision/pipeline.py), the best place to start reading

## ⚖️ Licence

The code is free to use under the [Apache License 2.0](LICENSE). Keep the copyright notice and say what
you changed. The videos are not covered by it and stay under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

**Credits.** Both videos: modified from "ChS200-006 cab ride, Tosno station", Wikimedia Commons,
CC BY 3.0. Signal photos: Wikimedia Commons, CC BY-SA 3.0 and 4.0, [listed here](configs/downloads.yaml).
Lidar check: [OSDaR23](https://data.fid-move.de/dataset/osdar23) labels, CC0 1.0. Detector: YOLOX-s by
Megvii, Apache-2.0.
