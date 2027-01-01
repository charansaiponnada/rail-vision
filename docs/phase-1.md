# Phase 1: detector baseline

## What was built

- `detector.py` runs YOLOX-s (Apache-2.0, trained on COCO) through ONNX Runtime on the CPU.
- `tracker.py` gives each object an id, so that one person causes one alert.
- `scripts/evaluate.py` scores any OSDaR23 camera, RGB (`rgb_center`) or thermal (`ir_center`).

YOLOX replaces RF-DETR, the first choice in the plan. Its official ONNX file is 36 MB and runs
without PyTorch. Revisit this if a GPU becomes available.

## Result

**There is no metrics table yet, for RGB or thermal.** Both need the OSDaR23 images, which have to be
downloaded by hand (see [phase-0.md](phase-0.md)). `evaluate.py` has not been run on real images.

What could be checked is the first 19 seconds of a cab-view clip, by eye, on a sample of frames. The
clip has no labels, so these are observations and not measurements:

- A group of track workers beside the line is detected from frame 20, 0.8 s in. They are already
  visible to a person at frame 10.
- Two people near the line are found around frames 415 and 450 to 462.
- A mast is reported as a person around frame 300.
- At confidence 0.25, 34 tracks appear, of which 8 last three frames or more. At 0.10 it is 98 and
  24. Requiring a few consecutive hits will matter more than the threshold.

One frame takes about 95 ms on the development laptop (Core i5-12450H, no GPU).

## Decision: tracking by distance, not overlap

The first tracker matched boxes by overlap and lost people beside the track. The train in the clip
runs at about 190 km/h, and a person's box moves by more than its own width between frames. Matching
by centre distance in object heights fixed this.

## Footage

"ChS200-006 cab ride, Tosno station", Wikimedia Commons, CC BY 3.0. Russian broad gauge, 1.520 m.
