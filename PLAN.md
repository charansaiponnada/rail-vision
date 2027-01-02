# Rail Vision: plan

AI front camera prototype for locomotives, Indian Railways challenge IC0000000170.

**Research prototype. Not certified hardware. Never use it to control or advise a real train.**

Status, 2027-01-01: every phase has been taken as far as the available data and hardware allow.

| Phase | State |
|---|---|
| 0. Data and scorer | Scorer and loader done. **Images not downloaded** |
| 1. Baseline | Detector running. **No metrics table, needs the images** |
| 2. Track and zone | Done. Rail finding on a real curve untested |
| 3. Improve detection | Crops and fusion done. **Fine-tuning blocked: no images, no GPU** |
| 4. Signals | Done on a small sample. No real green tested |
| 5. Alerts and demo | Done. **Too many false alarms** |
| 6. Latency and fog | Done on a laptop. GPU latency untested |
| 7. Digital twin | Real cab clip rebuilt as a splat. Rails agree with the real video, **obstacles mostly do not**. Lidar version needs an OSDaR23 download |

Results are in [docs/](docs/). Start with the gap report in [docs/phase-6.md](docs/phase-6.md).

## 1. How it works

```mermaid
flowchart TD
    RGB[RGB video] --> IN[Ingest, sync, anti-glare]
    TH[Thermal video, optional] --> IN
    IN --> TR[Track segmentation]
    IN --> OD[Obstacle detector]
    IN --> SD[Signal detector]
    TR --> DZ[Danger zone: 2.5 m outside each rail]
    DZ --> ZF[Zone filter and tracker]
    OD --> ZF
    SD --> AC[Aspect classifier]
    SP[Speed and expected-signal file] --> AL[Alert engine]
    ZF --> AL
    AC --> AL
    AL --> AU[Distinct sounds]
    AL --> OV[Overlay video]
    AL --> LG[Event log and snapshots]
```

1. **Ingest** pairs each RGB frame with the thermal frame nearest in time.
2. **Track** finds the two rails of the train's own track.
3. **Zone** uses the rails as a ruler. The gauge is a known width, so at each image row
   `pixels per metre = rail spacing in pixels / gauge`. The zone extends 2.5 m outside each rail.
   Working row by row means it follows curves.
4. **Detect** finds people, two-wheelers, vehicles and animals, in RGB and thermal separately, then
   merges the results.
5. **Track objects** gives each one an ID, so one person causes one alert, not one per frame.
   An object is in the zone if its ground-contact point is inside the polygon.
6. **Signal** finds the signal that applies to our track and reads its aspect, or returns `unknown`.
7. **Alert** applies the rules below, plays a sound and writes the log.

### Signal fail-safe

```mermaid
flowchart TD
    E{Signal expected here?} -->|No| N[No fail-safe alert]
    E -->|Yes| R{Aspect readable?}
    R -->|No, or not found| RED[RED alert]
    R -->|Yes| C{Readings conflict?}
    C -->|Yes| M[Use the more restrictive]
    C -->|No| Q{Red?}
    M --> Q
    Q -->|Yes| RED
    Q -->|No| A{Same for 3 frames?}
    A -->|Yes| S[Announce that aspect]
    A -->|Not yet| RED
```

A signal seen where none was expected is still classified and announced under the same rules.

### Alert rules

- Priority: Red, in-zone obstacle, Yellow, Double Yellow, Green.
- 0 km/h mutes obstacle audio only. Logging and signal audio continue.
- Missing or invalid speed counts as moving, so a broken speed feed cannot mute alerts.
- A failed input or model raises an alarm that must be acknowledged.

## 2. Findings that shape the plan

| Finding | Effect |
|---|---|
| This laptop has Intel UHD graphics, no NVIDIA GPU, 16 GB RAM | Small-scale inference runs here on CPU. Phase 3 training needs a cloud GPU. The 200 ms desktop-GPU target cannot be tested here. |
| 62 GB disk free | Download only the sequences and cameras needed. Size is checked first. |
| OSDaR23 has 1,534 annotated multi-sensor frames at 10 Hz, about 2.5 minutes | Far too short for a firm false-alarm rate. Even zero false alarms in all of it only shows, at 95% confidence, fewer than about 70 per hour. Long obstacle-free footage is needed. |
| OSDaR23 labels signals but not their aspect | It cannot train or test the aspect classifier. |
| OSDaR23 has 14 motorcycle labels (1,779 bicycle, 3,288 animal, 12,669 road vehicle, 73,421 person) | No meaningful motorcycle result is possible. Counts are labels, not distinct objects. |
| OSDaR23 was recorded in Hamburg, on what should be 1.435 m standard gauge | Gauge is set per dataset: 1.435 m there, 1.676 m for India. Using 1.676 m on German video would make the zone about 14% too narrow. |
| OSDaR23 rail lines follow the *outer* rail edges, while gauge is measured between inner faces | The scale needs a rail-head width correction. |
| A 1.7 m person at 1000 m is 10 px tall only if the focal length is about 5,900 px | The 1000 m range depends mainly on lens choice. OSDaR23 focal lengths must be read from its calibration. |
| At 160 km/h a train covers 1000 m in 22.5 s, and 8.9 m in 200 ms | Detection range matters far more than latency. |

"False negatives must be zero" cannot be promised by this or any camera system. We report the
miss rate and its uncertainty instead.

## 3. Data and licences

| Source | Use | Licence | Status |
|---|---|---|---|
| OSDaR23 | Obstacles, track, RGB and thermal | Labels CC0 1.0, sensor data CC BY-SA 3.0 DE, stated in every label file: credit it, share derivatives alike | Licence confirmed. Images must be downloaded by hand in a browser, see docs/phase-0.md. |
| RailSem19 (8,500 images) | Track segmentation | Terms are bundled with the download | **Not verified** |
| GERALD (5,000 images, German signals) | Signal detection | Not found | **Not verified**. Images come from YouTube cab-view videos. |
| FRSign (100,000+ images, French signals) | Signal lights | Site says open source, no licence named | **Not verified** |
| Indian cab-view footage | Aspects, local obstacles, false alarms | Owner's permission needed | **None available yet** |
| Synthetic fog | Robustness | Ours | Not a substitute for real fog |

No dataset found so far is confirmed to contain Indian Double Yellow. Without Indian footage it can
only be tested on synthetic images, and will be reported that way.

**Storage.** Skip radar and raw lidar files, since labels already contain 3D boxes (to be
confirmed). Start with one RGB and one thermal camera. Delete archives after extraction. Data,
models and outputs are never committed.

## 4. Technical choices

- Python 3.12 through `uv`, ONNX Runtime, OpenCV, YAML config, pytest.
- Detector: **YOLOX-s**, Apache 2.0, through ONNX Runtime, so PyTorch is not needed yet. RF-DETR
  (Apache 2.0) is the candidate for fine-tuning. Ultralytics YOLO is avoided because AGPL-3.0 would
  bind the project.
- Labels read with `raillabel`, Apache 2.0.
- Late fusion first. Feature fusion only if late fusion falls short.
- Modules are created in the phase that needs them, with no empty scaffolding.

## 5. Phases

Each phase ends with test results and a list of what is untested.

| Phase | Work | Done when |
|---|---|---|
| **0. Data and scorer** | Confirm licence and size, ask, download a small subset, split by sequence, build the scorer | Scorer passes hand-calculated tests, no sequence is in two splits |
| **1. Baseline** | Pretrained detector on RGB and thermal separately | Validation metrics table for each |
| **2. Track and zone** | Rail segmentation, zone polygon, curves | Zone error in metres on straight and curved clips |
| **3. Improve detection** | Fine-tuning, far-track crops, fusion, one change at a time | Measured gain over baseline, or an honest "no gain" |
| **4. Signals** | Detection, aspect classifier, fail-safe | Confusion matrix, fail-safe tests pass |
| **5. Alerts and demo** | Alert engine, sounds, log, overlay | End-to-end video with correct sounds |
| **6. Latency and fog** | Per-stage timing, synthetic fog | Gap report against the specification |
| **7. Digital twin (optional)** | Synthetic signals, placed obstacles and depth-based fog, built from real track geometry. Gaussian splatting only if that is too unrealistic | Synthetic results reported apart from real ones |

**Order: 0, 1, 2, 5a, 3, 4, 5b, 6, then 7 if wanted.** 5a is an obstacle-only demo, matching the PRD's
first demo. It needs no GPU training. 5b adds signals after Phase 4.

### Scorer (Phase 0)

- **Miss rate** per frame and per object, in bins 0–100, 100–250, 250–500 and over 500 m.
  Objects with no distance go in an `unknown` bin and are never dropped.
- **Per object:** missed if never detected. The distance of first detection is also reported, since
  spotting someone only at 20 m is not a success.
- **False alarms per hour**, counted per alert event, with hours of footage and a 95% interval.
- Every rate shows its sample count. Empty bins read "no data", not 0%.
- Results by class and by occlusion where labels allow.
- The test split stays untouched until a phase is finished. Tuning uses validation only.

### Key tests

- Zone width on synthetic straight and curved rails, for both gauges.
- Unreadable, missing or conflicting signal never gives Green.
- 0 km/h mutes obstacle audio but still logs. Missing speed does not mute.
- One object across many frames gives one alert.

## 6. Main risks

| Risk | Response |
|---|---|
| Distant objects are a few pixels | Far-track crops, report real range by bin |
| Dense fog defeats cameras, possibly thermal too | Report the limit, recommend radar or lidar |
| Wrong signal chosen at junctions | Expected-signal position, otherwise Red |
| Red fail-safe sounds too often for distant signals | Measure nuisance Reds, then agree a decision distance with you |
| German data does not transfer to India | Small Indian test set, no claims about India before that |

Out of scope: IEC compliance, enclosures, real FogPass, braking control.

## 7. Decisions needed

1. ~~Approve this plan and order?~~ Approved 2027-01-01.
2. **Phase 3 GPU:** free Colab or Kaggle, a rented GPU, or another machine? Not needed before then.
3. **Indian footage:** can you get permission for any? This most limits Phase 4.
4. **Portfolio piece or formal proposal?** A formal one needs stricter licence checks.

## Sources

[OSDaR23 paper](https://arxiv.org/html/2305.03001v2) ·
[OSDaR23 catalogue record](https://b2find.eudat.eu/dataset/c33e30db-3be6-536d-8089-dee457f63e9b) ·
[raillabel](https://github.com/dbinfrago/raillabel) ·
[RailSem19](https://wilddash.cc/railsem19) ·
[GERALD](https://publications.rwth-aachen.de/record/980030) ·
[FRSign](https://frsign.irt-systemx.fr/) ·
[RF-DETR](https://github.com/roboflow/rf-detr) ·
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) ·
[Ultralytics](https://github.com/ultralytics/ultralytics)
