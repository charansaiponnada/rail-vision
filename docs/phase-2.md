# Phase 2: track and danger zone

## What was built

- `track.py` finds the two rails of the train's own track. It fits a straight track first, then
  follows curves row by row.
- `zone.py` builds the zone 2.5 m outside each rail, tests whether an object stands in it, and
  estimates distance.
- `scripts/check_zone.py` compares the zone with lidar, using OSDaR23 labels.

## Decision: geometry instead of a trained segmentation model

No rail segmentation model with a confirmed licence was available, and none can be trained without a
GPU and data. The track has strong geometry: fixed gauge, fixed camera height, and the train always
stands on it. Searching for that shape needs no training data. A trained model can replace
`find_track` later without changing the zone.

The search takes the *weaker* of the two rails as its score. An earlier version averaged them and
locked onto one clear rail with the other side on plain ground.

## Result 1: zone geometry against lidar, real data

Sequence `1_calibration_1.1`, a gentle curve, 10 frames. The zone is built from the rails labelled in
the image. The reference is the same zone built from rails labelled in the lidar points.

| Distance | RGB centre: mean (largest) edge error | RGB high-res | Thermal |
|---|---|---|---|
| 30 m | -0.04 m (0.09 m) | +0.02 m (0.07 m) | -0.03 m (0.07 m) |
| 50 m | -0.16 m (0.32 m) | -0.06 m (0.27 m) | -0.02 m (0.23 m) |
| 70 m | -0.22 m (0.48 m) | -0.12 m (0.45 m) | -0.06 m (0.40 m) |
| 90 m | -0.19 m (0.85 m) | -0.12 m (0.46 m) | -0.05 m (0.42 m) |

Negative means the zone is slightly too narrow. The lidar rails end at about 97 m.

Distance from the rail gauge reads too long: 30.9 m at 30 m and 97.1 m at 90 m in RGB centre, about
3% and 8%.

**Read this with care.** The train stands still, so the ten frames show one scene. It is one
measurement repeated, not ten.

## Result 2: finding the rails

- Drawn scenes with known geometry (straight, 1500 m right, 800 m left, both gauges): every zone edge
  within 0.33 m out to 80 m. Synthetic.
- Real cab video, 700 frames at up to 190 km/h in snow: the rails were right in all 8 frames checked
  by eye, including one over a switch. In 15 of 700 frames contrast fell below 6, the level now
  treated as unreliable. There is no labelled ground truth for this clip.
- Median time 33 ms per frame.

## Not tested

- Finding rails on a real curve. The curve above uses labelled rails.
- Night, rain, vegetation, Indian track, and switches where the train takes the diverging route.
- Ground that is not level with the rails.
