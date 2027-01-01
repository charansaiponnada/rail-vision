"""Measure how much an enlarged far-track crop helps with small people.

    uv run python scripts/compare_crops.py

Draws an artificial figure between the rails of real cab-view frames at several sizes, then runs
the detector on the whole image, alone and together with crops of two widths. Synthetic test: use
it to compare the methods, not to predict results on real people.
"""

from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from railvision.detector import Detector, RawDetection
from railvision.fusion import detect_in_window, far_crop, merge
from railvision.scorer import Rate
from railvision.synthetic import PERSON_HEIGHT_M, draw_person
from railvision.track import CameraMount, find_track
from railvision.types import iou

ROOT = Path(__file__).resolve().parents[1]
FRAMES = range(20, 700, 34)
HEIGHTS_PX = (10, 15, 20, 30, 45, 60)
CROP_WIDTHS = (640, 320)
PERSON = 0


def main() -> None:
    clip = yaml.safe_load((ROOT / "configs/tosno.yaml").read_text(encoding="utf-8"))
    mount = CameraMount(**clip["mount"])
    spacing = clip["rail_spacing_m"]
    detector = Detector(ROOT / "models/yolox_s.onnx")
    video = cv2.VideoCapture(str(ROOT / clip["video"]))

    hits: dict[tuple[str, int], list[bool]] = defaultdict(list)
    extra: dict[str, int] = defaultdict(int)
    used = 0
    for number in range(max(FRAMES) + 1):
        ok, image = video.read()
        if not ok:
            raise SystemExit(f"The video ends at frame {number}")
        if number not in FRAMES:
            continue
        track = find_track(image, mount, spacing)
        if track is None or track.contrast < clip["min_contrast"]:
            continue
        used += 1
        windows = {width: far_crop(image.shape, track, width) for width in CROP_WIDTHS}

        empty = looks(detector, image, windows)
        for name, found in empty.items():
            extra[name] += len(found) - len(empty["whole image"])

        slope = mount.right_slope - mount.left_slope
        for height in HEIGHTS_PX:
            # The figure's height fixes its distance, and so the row where its feet stand.
            row = track.horizon_row + height / PERSON_HEIGHT_M * spacing / slope
            column = track.vanishing_column + (mount.left_slope + mount.right_slope) / 2 * (
                row - track.horizon_row
            )
            scene = image.copy()
            target = draw_person(scene, column, row, height)
            for name, found in looks(detector, scene, windows).items():
                hits[name, height].append(
                    any(d.coco_class == PERSON and iou(d.box, target) >= 0.3 for d in found)
                )

    names = list(extra)
    print(f"Synthetic figure in {used} real frames. Share of figures detected:\n")
    print("| Figure height | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for height in HEIGHTS_PX:
        cells = [str(Rate(sum(hits[n, height]), len(hits[n, height]))) for n in names]
        print(f"| {height} px | " + " | ".join(cells) + " |")
    print("| Extra detections without a figure | " + " | ".join(str(extra[n]) for n in names) + " |")


def looks(
    detector: Detector, image, windows: dict[int, tuple[int, int, int, int]]
) -> dict[str, list[RawDetection]]:
    whole = detector.run(image)
    crops = {width: detect_in_window(detector, image, w) for width, w in windows.items()}
    return {
        "whole image": whole,
        **{f"with {width} px crop": merge(whole, crop) for width, crop in crops.items()},
        "with both crops": merge(whole, *crops.values()),
    }


if __name__ == "__main__":
    main()
