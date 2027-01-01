# Phase 0: labels, split and scorer

## What was built

- `osdar.py` reads OSDaR23 label files into obstacle boxes with a distance and occlusion, and splits
  sequences so that no recording lands in two splits.
- `scorer.py` computes miss rate by distance and false alarms per hour.

## Decisions

- **Distance** is the horizontal distance to the object's lidar box in the same frame. Objects
  without one go to an `unknown` bin, so they still count.
- **Matching uses location only.** A misnamed obstacle still warns the driver. Wrong names are
  reported separately.
- **IoU threshold is 0.3.** At long range objects are a few pixels wide and a one-pixel error moves
  IoU a lot.
- **Per-object misses are judged in each distance bin**, so spotting someone at 80 m does not hide
  that they were missed at 200 m.
- **Crowds and bicycle groups** have one outline for several objects, so they are neither hits nor
  false alarms.

## Result

The tests compare the scorer with values worked out by hand and with standard statistical tables.
The loader is checked against one real label file, `1_calibration_1.1`.

In the ten frames of that file no label lies beyond 246 m. Whether other sequences reach the
250 m and 500 m bins is unknown until they are downloaded.

## Not done

**The image data is not here.** The dataset page returned HTTP 500 on 2027-01-01 and the file server
asks automated clients to pass a bot check, which this project does not work around. To continue,
open <https://data.fid-move.de/dataset/osdar23> in a browser, download one or more sequences and
unpack each into `data/osdar23/<sequence>/`. Check the size first. It was not shown anywhere we
could read.

The train, validation and test lists will be fixed once the sequence names are on disk.
