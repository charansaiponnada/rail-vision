# Rail Vision

A front camera for locomotives that finds the track ahead, marks a danger zone around it, and warns
the driver about obstacles and signals. It is a research prototype for Indian Railways challenge
IC0000000170.

> [!WARNING]
> Not certified. Never use it to control or advise a real train.

[![Camera picture, preprocessing, detection, and danger zone with alerts](docs/media/demo.webp)](docs/media/demo.mp4)

*Real cab footage. Click for the full 28 seconds with sound. Nobody enters the danger zone in this
clip, so the three obstacle alarms you will hear are false.*

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Get started](#get-started) ·
[Use your own video](#use-your-own-video) · [Code](#code) · [Credits](#credits)

## How it works

```mermaid
flowchart LR
    V[Video frame] --> T[Find the rails]
    V --> D[Detect objects]
    T -->|enlarge the far track| D
    T --> Z[Danger zone]
    D --> F{Inside the zone?}
    Z --> F
    D --> S[Read signal aspect]
    F -->|yes| A[Alert rules]
    S --> A
    A --> O[Sound, overlay, event log]
```

1. **Find the rails.** A geometric search looks for two thin lines the right distance apart, then
   follows them around curves. No training is needed.
2. **Mark the danger zone.** The rail gauge is a known width, so the rails act as a ruler in every
   image row. The zone reaches 2.5 m beyond each rail.
3. **Detect obstacles.** A YOLOX-s model looks at the whole picture, then again at an enlarged view of
   the far track, where a person is only a few pixels tall.
4. **Read signals.** Lamp colour and position give Red, Yellow, Double Yellow or Green.
5. **Alert.** Each alert has its own sound, and the most urgent one plays first.

### Safety rules

| Situation | What happens |
|---|---|
| An expected signal cannot be read | Red. The system never guesses Green |
| Signal readings disagree | The more restrictive one is used |
| The train is standing still | Obstacle sounds are muted, but still logged |
| The speed is unknown | It counts as moving, so alerts stay on |
| The track is lost | The last known zone is kept and a fault is logged |

## Results

These come from small samples. They show what works so far, not how it would perform in service.

| What was measured | Result | Tested on |
|---|---|---|
| Danger zone edge | Within 0.85 m of lidar, out to 90 m | One real scene, 10 frames, rails marked by hand |
| Signal aspect | 6 of 10 right, none read as less restrictive than it was | Real photos of Indian signals, no Green among them |
| Smallest person found | 15 px tall with the enlarged view, 60 px without | Drawn figure in 19 real frames |
| False obstacle alarms | **About 390 per hour** (95% interval 80 to 1130) | The 28 s demo clip |
| Processing time | 233 ms per frame | Laptop CPU, no GPU |

**What is missing**

- There are far too many false alarms. The detector has not been trained on railway scenes yet.
- The miss rate on real labelled images is unknown.
- Thermal images, night, real fog and Indian cab footage are untested.
- In dense fog, the range the challenge asks for is beyond any ordinary camera.

The [gap report](docs/phase-6.md#gap-report-against-the-specification) compares every requirement
with the current state.

## Get started

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and, for the recorded demo,
[ffmpeg](https://ffmpeg.org/). No GPU is required.

```
git clone https://github.com/charansaiponnada/rail-vision
cd rail-vision
uv sync
uv run python scripts/download.py
```

The last step downloads about 75 MB: the model, the demo clip and twelve signal photos.

**Make the demo video.** This takes a few minutes and writes `outputs/stages.mp4`, an event log and a
snapshot of every alert.

```
uv run python scripts/demo.py configs/tosno.yaml --stages
```

**Run it live.** This plays the clip at normal speed and processes it as it plays, with sound. It
works on Windows only. Without a GPU it handles about 3 frames per second and skips the rest.

```
uv run python scripts/live.py configs/tosno.yaml
```

**Run the tests.**

```
uv run pytest
```

## Use your own video

Copy [`configs/tosno.yaml`](configs/tosno.yaml) and change it to match your camera. These settings
matter most:

| Setting | Meaning |
|---|---|
| `rail_spacing_m` | Gauge plus one rail head: 1.746 for Indian broad gauge, 1.505 for standard gauge |
| `mount` | Where the rails meet in the picture, and how they spread towards the train |
| `focal_px` | Focal length in pixels. Distances are only as good as this number |
| `signals_expected_s` | When a signal is expected, in seconds |

For a camera or network stream, add `--source 0` or `--source rtsp://...` to the live command. This has
not been tried with a real camera yet.

Do not go onto railway property to record video.

## Code

| Path | Contents |
|---|---|
| [`src/railvision/`](src/railvision) | The library. [`pipeline.py`](src/railvision/pipeline.py) joins the stages, [`alerts.py`](src/railvision/alerts.py) holds the alert rules |
| [`scripts/`](scripts) | Demo, live mode, and the checks behind the results above |
| [`configs/`](configs) | Camera settings and the download list |
| [`docs/`](docs) | Decisions, results and limits, one page per phase |
| [`PLAN.md`](PLAN.md) | Design, risks and current status |

Each result can be reproduced: [zone](docs/phase-2.md), [far-track view](docs/phase-3.md),
[signals](docs/phase-4.md), [alerts](docs/phase-5.md), [speed and fog](docs/phase-6.md).

## Credits

- **Demo clip:** "ChS200-006 cab ride, Tosno station", Wikimedia Commons, CC BY 3.0. The video on this
  page is a modified version.
- **Signal photos:** Wikimedia Commons, CC BY-SA 3.0 and 4.0, listed in
  [`configs/downloads.yaml`](configs/downloads.yaml). Not included here.
- **Zone check and tests:** one label file from [OSDaR23](https://data.fid-move.de/dataset/osdar23),
  CC0 1.0.
- **Detector:** [YOLOX-s](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii, Apache-2.0.
