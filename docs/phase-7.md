# Phase 7: digital twin of the track

A 3D scene of railway track that can be viewed from the cab, built from lidar as flat Gaussians. It is
meant to help test the camera system later. It does not replace the detector or real footage.

**State: one real scene exists, built from the cab clip with a camera only.** The lidar route works on
synthetic data and waits for the OSDaR23 sensor files, which must be downloaded by hand.

## What was built

- `twin/surfels.py` turns points into Gaussians, writes a splat `.ply` and measures the error.
- `twin/scan.py` merges the scans of a moving train into one cloud.
- `twin/osdar_scans.py` reads OSDaR23 points, positions and pictures. Not yet run on real files.
- `twin/overlay.py` draws the rails, the 2.5 m zone and a line every 10 m as a second splat file.
- `twin/simulate.py` makes synthetic lidar scans for the tests.
- `scripts/build_twin.py` runs all of it. `scripts/view_twin.html` shows the result in a browser.

- `tools/splat_render` is a small Rust program that draws a splat from given camera positions.
- `scripts/compare_twin.py` makes the side-by-side video of a real clip and its splat.

No new Python dependency was needed.

## Feasibility

**Has it been done for rail?** Yes, once that we found.
[RailGauss-SLAM](https://github.com/Cenvoil/semantic-railgauss-slam) (BSD-3-Clause) trains Gaussian
splats on OSDaR23 sequences 1.2, 3.1 and 5.1. Its README reports a picture match of 16.5 dB PSNR on
5.1, which is low, and about 22.6 GB of GPU memory. With the recorded train positions its path error on
5.1 was about 3 cm. Without them it failed, by 23 m. These are its authors' figures, not ours.

**Does lidar without camera matching make sense?** Yes. [SurfFill](https://arxiv.org/abs/2512.03010)
also starts flat Gaussians from a lidar scan. Its authors then train on photos, which we cannot do here.

**What one forward drive can rebuild:**

| Can | Cannot |
|---|---|
| Ground, rails, platforms and masts near the track | The far side of anything. Each object is seen from one direction |
| Views from the recorded path, at other positions along it | Views well to the side |
| Distances, when they come from lidar | Distances straight ahead from the camera alone |
| Things that stand still | People and vehicles, which smear along their path |

- **Sideways views.** On nuScenes road scenes, moving the camera 3 m sideways worsened the image error
  (FID, lower is better) of Street Gaussians from 26.9 to 95.3
  ([ExtraGS, table 2](https://arxiv.org/html/2508.15529v2)). A train stays on its rails, so this matters
  less here than for cars.
- **Camera only.** Driving 10 m forward with the 4609 px OSDaR23 lens, one pixel of matching error on a
  point 3.6 m off the line of travel gives a depth error of about 0.3 m at 50 m, 2.6 m at 100 m and 22 m
  at 200 m. On the line of travel itself there is no depth information at all. This is calculated, not
  measured.

### Tools

Licences were read from each repository on 2027-01-02.

| Tool | Licence | Needs CUDA | Use here |
|---|---|---|---|
| [Original 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | Non-commercial research only | Yes | Avoid |
| [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) | Non-commercial research only | Yes | Avoid |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | Apache 2.0 | Yes | **First choice for training.** Has flat Gaussians. Avoid its two `inria_wrapper` functions, which call the code above |
| [SplatAD](https://github.com/carlinds/splatad) | Apache 2.0 | Yes, built on gsplat | Renders lidar as well as camera |
| [Brush](https://github.com/ArthurBrussee/brush) | Apache 2.0 | No | **Used** to train on the laptop's Intel graphics |
| [OpenSplat](https://github.com/WebODM/OpenSplat) | AGPL-3.0 | No, but about 100 times slower on CPU | Avoid, for the licence |
| [Spark](https://github.com/sparkjsdev/spark) | MIT | No | **Used** in the viewer |
| [SuperSplat](https://github.com/playcanvas/supersplat) | MIT | No | Editing splats. Opening our file in it was not tested |

## Data

**Chosen: OSDaR23 sequence `5_station_bergedorf_5.1`.** It has 100 frames over about 101 m, roughly 1 m
per frame, on nearly straight track through a station. The movement fills the gaps between lidar lines.
It belongs to the training split, both in the dataset's own suggestion and in ours, so using it does not
touch test data.

| | |
|---|---|
| Where | <https://data.fid-move.de/dataset/osdar23>, in a browser. The site has a bot check and this project does not work around it |
| File | The zip for `5_station_bergedorf_5.1`. It cannot be downloaded in parts |
| Size | 8.69 GB zipped, about 9.1 GB unpacked, **as reported by RailGauss-SLAM**. We could not check it |
| Keep | `lidar/`, `novatel_oem7_inspva/`, `rgb_center/` and the `*_labels.json` file, in `data/osdar23/5_station_bergedorf_5.1/` |
| Delete | The zip and every other folder |
| Licence | Sensor data CC BY-SA 3.0 DE. A twin made from it must credit OSDaR23 and carry the same licence if shared. Labels CC0 1.0 |

**Also used: the cab clip `tosno.webm`**, for the camera-only scene below. It was first rejected for
having one camera, no lidar, an unknown lens and no scale. It turned out good enough for views along the
recorded path. It still gives no trustworthy distances.

**File layouts** come from the RailGauss-SLAM scripts and from
[a segmentation project](https://github.com/nmuenger/Railway-3D-semantic-segmentation) that reads the
same point files. Only the facts were used, no code.

## Decisions

- **Position, size and direction from the 12 nearest points.** The direction of least spread is the
  surface normal. Each Gaussian is 5 mm thick, so it is flat but valid in ordinary 3D viewers.
- **Error is measured to a disc with an edge**, not to an endless plane, so a hole counts as an error.
- **Whole frames are held out**, every tenth one. Leaving out random points would hide position errors,
  because their neighbours from the same scan share the same error.
- **Labelled people, vehicles and animals are removed.** Trains are kept, so a moving one will smear.
- **The overlay is a separate file**, so it never mixes with measured geometry. It uses the rails
  labelled in the first frame, which end at about 97 m in the label file we have.
- **Videos use real recordings only.** The synthetic scene is for tests and is not shown in any video.

## Result 1: a real clip rebuilt from the camera alone

[![Real cab camera and its Gaussian splat, with the same detection run on both](media/twin.webp)](media/twin.mp4)

[Video](media/twin.mp4), 12 seconds at 40% speed. Top: the real camera and the splat from the same
position. Bottom: the same program on each. Real footage only, modified from "ChS200-006 cab ride, Tosno
station", Wikimedia Commons, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

120 frames (60 to 179, 4.8 s) of the cab clip, every tenth one kept out of training.

1. COLMAP 4.2.1 found the camera path. All 120 frames joined, with a mean error of 0.68 px, on a nearly
   straight line. Its default limits reject straight-ahead motion and had to be relaxed.
2. Brush 0.3.0, written in Rust, trained for 7,000 steps in 30.5 minutes on the Intel graphics. The
   scene has 78,872 Gaussians and takes 4.4 MB.
3. The track finder and detector ran on the real frames and on the splat drawn from the same positions.

| | Result |
|---|---|
| Picture match on the 12 held-out frames | 27.6 dB PSNR |
| Rails found in both pictures | 120 of 120 frames |
| Difference in rail position | median 1.1 px, largest 4.0 px |
| Obstacle detections | 74 on the real frames, 4 on the splat, 2 in the same place |

**The splat can stand in for the real picture when testing the track and danger zone. It cannot for
obstacles.** The detector's finds in this clip are small and far away, and the splat is blurred there.
Not all 74 are real obstacles: at least one is a trackside post reported as a person.

- Nothing was trained on the splat. It only tests the existing system.
- The held-out frames lie between training frames 2 m apart. This says nothing about views away from
  the path.
- At 1,000 steps the rails were found in both pictures in only 29 of 120 frames, so an undertrained
  splat is misleading.
- The scene has no real scale. Distances in it should not be used.

**Renderer.** Brush has no command to draw a chosen camera path, so `tools/splat_render` does it on the
CPU, and also gives depth. On 12 frames of an early splat it matched Brush's own pictures at 51 dB, which
is rounding error. It follows Brush 0.3 and may not suit splats from other trainers.

## Result 2: lidar converter, synthetic only

Flat ground with box-shaped rails, a platform and masts. 20 mm of range noise, exact positions, points
every 50 mm. 50 frames, 1 m apart: 45 to build 854,519 surfels, 5 held out.

| Range | Points | Median error | 95th percentile | Over 0.2 m |
|---|---|---|---|---|
| 0–25 m | 83,116 | 1 mm | 11 mm | 0.0% |
| 25–50 m | 32,955 | 0 mm | 3 mm | 0.0% |
| 50–100 m | 14,071 | 0 mm | 20 mm | 0.2% |

**This shows the conversion is right, not that a real scene will be this good.** The figures are small
because range noise slides along flat ground instead of lifting off it. Real ballast, plants and position
errors are all missing. Moving the held-out frame up by 100 mm raises the median error above 70 mm, so a
wrong position does show.

**Rails come out in the right place but facing the wrong way.** In a 30-frame run the median error on
rail tops was 3 mm (418 points), but their surfels were tilted by a median of 63°, against 3° on open
ground. A rail head is 70 mm wide, narrower than the patch of 12 neighbours. Settings tried, 27 frames to
50 m:

| Spacing, neighbours | Rail tilt | Ground tilt | 95th percentile error |
|---|---|---|---|
| **50 mm, 12 (used)** | 63° | 2.6° | 14 mm |
| 50 mm, 6 | 33° | 6.2° | 44 mm |
| 30 mm, 12 | 45° | 3.6° | 16 mm |
| 30 mm, 8 | 19° | 5.8° | 33 mm |

Fewer neighbours follow the rail better but leave more gaps. Training on images is the proper remedy.

**Viewer.** The 58 MB scene loaded in a browser on the laptop with the axes, rails, zone and distance
lines in the right places, and the distance slider and overlay switch worked. Gaps between scan lines are
visible on the ground close to the start. Frame rate was not measured.

## Not tested

- **Real lidar.** No lidar, position or picture file from OSDaR23 has been read.
- The camera-only splat away from the recorded path, on a curve, at night, or from any second clip.
- Whether the position receiver's axes match the vehicle's, and where its antenna sits. Check this first:
  an error would show as doubled rails and a large held-out error.
- Time and memory on a real sequence, which has several times more points per frame than the synthetic one.
- Colours from real pictures. Everything else here used plain colours.
- Curved track in the viewer, whose slider moves in a straight line.
- Using the twin for signals or fog. The renderer gives depth, but nothing uses it yet.

## What a GPU would add

Training on OSDaR23 with gsplat would start from the lidar surfels and adjust them to match the camera pictures, with
the lidar depth as a check. That should sharpen colours, close small gaps and straighten the rails. It
would not reveal surfaces the train never saw, or make distant objects sharp. The one published rail
result above needed about 23 GB of GPU memory, so a free 16 GB cloud GPU may be too small without
reducing the scene. gsplat needs PyTorch and a CUDA GPU, and both need the owner's approval. Brush is the
fallback without either.

## Blockers

1. **Data.** The owner must download sequence 5.1 in a browser, about 8.7 GB.
2. **GPU.** Useful for larger scenes and sharper distant detail. Small scenes train on the laptop.

## How to run

```
uv run python scripts/build_twin.py data/osdar23/5_station_bergedorf_5.1
uv run python -m http.server --bind 127.0.0.1
```

Then open <http://127.0.0.1:8000/scripts/view_twin.html?scene=5_station_bergedorf_5.1>.

The camera-only scene and its video, with `colmap` and `brush_app` from their release pages and the
chosen frames in `images/`:

```
colmap feature_extractor --database_path db.db --image_path images --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.camera_params 1100,640,360,0 --FeatureExtraction.use_gpu 0 --SiftExtraction.max_num_features 4000
colmap sequential_matcher --database_path db.db --FeatureMatching.use_gpu 0 --SequentialMatching.overlap 12 --SequentialMatching.quadratic_overlap 0
colmap mapper --database_path db.db --image_path images --output_path sparse --Mapper.init_max_forward_motion 1.0 --Mapper.init_min_tri_angle 4 --Mapper.tri_min_angle 0.5 --Mapper.ba_refine_extra_params 0
colmap image_undistorter --image_path images --input_path sparse/<largest model> --output_path flat
colmap model_converter --input_path flat/sparse --output_path flat/sparse --output_type TXT
brush_app flat --total-steps 7000 --sh-degree 0 --max-resolution 1280 --max-splats 400000 --growth-stop-iter 4500 --eval-split-every 10
cargo build --release --manifest-path tools/splat_render/Cargo.toml
uv run python scripts/compare_twin.py configs/tosno.yaml <exported .ply> flat
```
