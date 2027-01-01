# Phase 3: better detection

## What was built

- `fusion.py` adds an enlarged look at the far end of the track, and merges detections from several
  looks or cameras. Everything any look finds is kept.
- `camera.py` moves a box from one camera to another, using the point where the object touches the
  ground.

## Result 1: far-track crop, synthetic figure

An artificial figure was drawn between the rails of 19 real cab-view frames (1280 x 720), at known
sizes. Share of figures detected at confidence 0.25:

| Figure height | Whole image | With 640 px crop | With 320 px crop |
|---|---|---|---|
| 10 px | 0/19 | 0/19 | 11/19 |
| 15 px | 0/19 | 0/19 | 19/19 |
| 20 px | 0/19 | 4/19 | 19/19 |
| 30 px | 0/19 | 19/19 | 19/19 |
| 45 px | 6/19 | 19/19 | 19/19 |
| 60 px | 19/19 | 19/19 | 19/19 |
| Extra detections with no figure present | 0 | 18 | 12 |

The crop lowers the size needed from about 60 px to 15 px, which is four times the distance for the
same lens. The cost is a second detector run per frame and more detections to filter.

What 15 px means for range depends on the lens. A 1.7 m person is 15 px tall at:

| Camera | Focal length | Distance |
|---|---|---|
| OSDaR23 `rgb_center` | 4609 px | 522 m |
| OSDaR23 `rgb_highres_center` | 7268 px | 824 m |
| OSDaR23 `ir_center` | 3535 px | 401 m |

These are calculations, not measured detection ranges. **The figure is one clean drawing against
snow, always upright and unobstructed. Real people will be harder.** The comparison between columns
is the useful part.

## Result 2: lining up thermal and RGB, real labels

For 40 pairs of labels of the same person or vehicle in both cameras, the thermal box moved into the
RGB image overlapped the RGB label with IoU between 0.63 and 0.97, median about 0.8. That is enough
to merge the two cameras. All pairs come from one standing scene.

## Not done

- **Fine-tuning.** It needs the OSDaR23 images and a GPU. Neither is available here.
- **Any gain from thermal.** The fusion code is ready, but no thermal images have been run.
- Flat ground is assumed when moving boxes between cameras.
