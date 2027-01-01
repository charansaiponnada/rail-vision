# Phase 6: latency, fog and gap report

## Latency

Median over 700 frames of 1280 x 720 video, on the development laptop (Core i5-12450H, no GPU):

| Stage | Median | 95th percentile |
|---|---|---|
| Find track | 38 ms | 48 ms |
| Detect, whole image | 95 ms | 104 ms |
| Detect, far crop | 100 ms | 110 ms |
| Signals, tracking, alerts | under 1 ms | 2 ms |
| **Total** | **233 ms** | **260 ms** |

This is processing time only. It leaves out the camera, video decoding and the sound output, and the
rule that an object must be seen in three frames. The 200 ms target is for a desktop GPU, which was
not available, so **it is untested**. At about 4 frames per second the laptop cannot
process every frame of live video.

## Live mode

`scripts/live.py` processes video while it plays, always taking the newest frame. Same laptop, on
battery, 28 s clip:

| | |
|---|---|
| Frames processed | 82 of 700, or 2.9 per second |
| Delay from frame to screen | median 348 ms, 95th percentile 394 ms |
| Frames more than 1 s late | 1, the first |

- **Other programs can spoil this.** Earlier runs on the busy laptop managed 4 to 8 frames in 28 s,
  with delays of several seconds. The window now shows the delay, and a fault is logged above 1 s.
- **Skipping frames weakens detection.** An object must be seen in three processed frames, which takes
  about a second, or 55 m at 190 km/h. The three false obstacle alarms of the recorded demo did not
  occur in this run. A real obstacle seen just as briefly would have been missed too.
- A camera and a network stream use the same code but have not been tried.

## Synthetic fog

Artificial figure and artificial fog in 10 real frames, whole image plus far crop. Distances depend
on an assumed focal length of 1100 px.

| Visibility | Track found | 20 m | 40 m | 60 m | 80 m | 110 m |
|---|---|---|---|---|---|---|
| Clear | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| 300 m | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 2/10 |
| 100 m | 7/10 | 10/10 | 10/10 | 10/10 | 1/10 | 0/10 |
| 50 m | 1/10 | 10/10 | 10/10 | 0/10 | 0/10 | 0/10 |

The track is lost before nearby people are. Real fog will be harder than this model: it has no lamp
glare, lens droplets or darkness.

## What fog physics allows

Contrast falls to 5% at the visibility distance, by definition. At the ranges the specification asks
for, this much is left:

| Condition | Visibility | Obstacle range required | Contrast left |
|---|---|---|---|
| Mild fog | 300 m | 500 m | 0.7% |
| Dense fog | 100 m | 250 m | 0.06% |
| Extreme fog | 5 m | 30 m | 0.000002% |

One step of an 8-bit camera is 0.4%. **In dense and extreme fog the required obstacle range is out of
reach for an ordinary camera, whatever the software.** In mild fog it is at the very edge. Lit signals
carry further than this, because they are light sources.

Thermal cameras were not assessed: no thermal images were available. Radar works through fog and
should be part of any real proposal.

## Gap report against the specification

| Requirement | Status |
|---|---|
| Obstacles at 1000 m, clear | Not shown. An artificial figure is found at 15 px, which a 7268 px lens reaches at about 820 m. 1000 m needs about 8800 px |
| Obstacles in mild, dense, extreme fog | Not met. See above |
| Signal aspect at 1000 m | Not shown. A head must be about 24 px tall. No distance was measured |
| People, two-wheelers, vehicles, animals | Supported by the detector. Only people were seen in tests |
| "Any other obstacle" | Not built. Unknown objects are missed |
| Red, Yellow, Double Yellow | Each read correctly in at least one real photo. Small sample |
| Green | Drawn signals only. No real photo tested |
| All curvatures | Zone checked on one real gentle curve and on drawn curves to 800 m radius |
| 2.5 m danger zone | Within 0.85 m of lidar to 90 m, one real scene |
| Unreadable signal gives Red | Met, by test |
| Distinct sounds | Built. Not tried with users |
| No obstacle sound at 0 km/h | Met, by test |
| Up to 25% hidden | Not tested |
| Few false alarms | **Not met.** About 390 per hour in a 28 s clip |
| Zero false negatives | Cannot be promised. Misses on real labelled images are not measured yet |
| Anti-blooming, stabilisation, 15-day storage | Not built |
| Hardware, FogPass, IEC standards | Out of scope |

## What would move this forward most

1. OSDaR23 images, downloaded by hand in a browser. This gives the first real miss rates.
2. A GPU, to fine-tune the detector on railway scenes. This is the remedy for the false alarms.
3. Indian cab-view footage, with the owner's permission.
