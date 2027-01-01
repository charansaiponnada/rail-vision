# Rail Vision

Research prototype of an AI front camera for locomotives, for Indian Railways challenge
IC0000000170. It marks the danger zone around the track, looks for obstacles in it, reads signal
aspects and raises distinct alerts.

**It is not certified and must never be used to control or advise a real train.**

[![Four panels: camera picture, preprocessing, detection, danger zone](docs/media/demo.webp)](docs/media/demo.mp4)

Real cab footage, processed by this project. Click for the full 28 seconds with sound.

1. **Camera picture**, unchanged.
2. **Preprocessing**: the far track enlarged for the detector, and a map of how rail-like each pixel
   is, with the rails that were found in green.
3. **Detection**: everything the model reports.
4. **Danger zone and alerts**: 2.5 m either side of the rails, in red. White boxes are outside it.

Nobody enters the danger zone in this clip. The three obstacle alarms in the full video are false.

Video: "ChS200-006 cab ride, Tosno station", Wikimedia Commons, CC BY 3.0, modified.

See [PLAN.md](PLAN.md) for the design and status, and [docs/](docs/) for the results of each phase.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```
uv sync
uv run pytest
```

## Run the demo

[ffmpeg](https://ffmpeg.org/) must be installed. The download is about 75 MB.

```
uv run python scripts/download.py
uv run python scripts/demo.py configs/tosno.yaml --stages
```

This writes `outputs/stages.mp4` and `outputs/events.jsonl`. Without `--stages` the video shows only
the last panel, as `outputs/demo.mp4`. It takes a few minutes without a GPU.

## Run it live

```
uv run python scripts/live.py configs/tosno.yaml
```

This plays the clip at normal speed in a window and processes it as it plays, with sound (Windows
only). Add `--stages` for the four panels. Without a GPU it manages about 3 frames per second and
skips the rest. `--source` takes a camera number or network address instead of the clip. That has not
been tried yet, and it needs a settings file that describes the camera.

## Where it stands

- The danger zone matches lidar to within 0.85 m out to 90 m, on one real scene.
- On twelve photos of real Indian signals, none was read as less restrictive than it was.
- The demo clip gives about 390 false obstacle alarms per hour. That is far too many.
- Miss rates on real labelled images have not been measured yet.

The full list of gaps is in [docs/phase-6.md](docs/phase-6.md).

## Data and credits

No datasets are included, apart from one OSDaR23 label file used by the tests (CC0 1.0).
[docs/phase-0.md](docs/phase-0.md) explains how to get the OSDaR23 images.

- Demo clip: "ChS200-006 cab ride, Tosno station", Wikimedia Commons, CC BY 3.0.
- Signal photos: Wikimedia Commons, CC BY-SA 3.0 and 4.0, listed in `configs/downloads.yaml`.
- Detector: YOLOX-s, Megvii, Apache-2.0.
