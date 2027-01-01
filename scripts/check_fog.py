"""Test obstacle and track detection in synthetic fog.

    uv run python scripts/check_fog.py

Both the fog and the figure are artificial, and distances rest on the assumed focal length of the
clip. Use the result to see how quickly fog takes detection away, not as a promise of range.
"""

from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from railvision.detector import Detector
from railvision.fog import add_fog, ground_depth, set_depth, transmission
from railvision.fusion import detect_in_window, far_crop, merge
from railvision.synthetic import PERSON_HEIGHT_M, draw_person
from railvision.track import CameraMount, find_track
from railvision.types import iou

ROOT = Path(__file__).resolve().parents[1]
FRAMES = range(60, 700, 64)
VISIBILITIES_M = (None, 300, 100, 50)
DISTANCES_M = (20, 40, 60, 80, 110)

# From the challenge specification: condition, visibility, obstacle range, signal range.
REQUIREMENTS = (
    ("Mild fog", 300, 500, 550),
    ("Dense fog", 100, 250, 280),
    ("Extreme fog", 5, 30, 40),
)


def main() -> None:
    clip = yaml.safe_load((ROOT / "configs/tosno.yaml").read_text(encoding="utf-8"))
    mount, spacing, focal = CameraMount(**clip["mount"]), clip["rail_spacing_m"], clip["focal_px"]
    camera_height = spacing / (mount.right_slope - mount.left_slope)
    detector = Detector(ROOT / "models/yolox_s.onnx")
    video = cv2.VideoCapture(str(ROOT / clip["video"]))

    found, tracks, frames = defaultdict(int), defaultdict(int), 0
    for number in range(max(FRAMES) + 1):
        ok, image = video.read()
        if not ok:
            raise SystemExit(f"The video ends at frame {number}")
        if number not in FRAMES:
            continue
        clear = find_track(image, mount, spacing)
        if clear is None or clear.contrast < clip["min_contrast"]:
            continue
        frames += 1
        window = far_crop(image.shape, clear, 320)
        for visibility in VISIBILITIES_M:
            for index, distance in enumerate(DISTANCES_M):
                scene = image.copy()
                scale = focal / distance
                row = clear.horizon_row + camera_height * scale
                column = (
                    clear.vanishing_column
                    + (mount.left_slope + mount.right_slope) / 2 * camera_height * scale
                )
                box = draw_person(scene, column, row, PERSON_HEIGHT_M * scale)
                if visibility:
                    depth = ground_depth(scene.shape, clear.horizon_row, focal, camera_height)
                    set_depth(depth, box, distance)
                    scene = add_fog(scene, depth, visibility)
                if index == 0:
                    track = find_track(scene, mount, spacing)
                    tracks[visibility] += (
                        track is not None and track.contrast >= clip["min_contrast"]
                    )
                looks = merge(detector.run(scene), detect_in_window(detector, scene, window))
                found[visibility, distance] += any(
                    d.coco_class == 0 and iou(d.box, box) >= 0.3 for d in looks
                )

    print(f"Synthetic figure and synthetic fog in {frames} real frames\n")
    print("| Visibility | Track found | " + " | ".join(f"{d} m" for d in DISTANCES_M) + " |")
    print("|---" * (len(DISTANCES_M) + 2) + "|")
    for v in VISIBILITIES_M:
        cells = " | ".join(f"{found[v, d]}/{frames}" for d in DISTANCES_M)
        print(f"| {f'{v} m' if v else 'clear'} | {tracks[v]}/{frames} | {cells} |")

    print("\nContrast left at the distances the specification asks for (calculated)\n")
    print("| Condition | Visibility | Obstacle range | Contrast left |")
    print("|---|---|---|---|")
    for name, visibility, obstacle_m, _ in REQUIREMENTS:
        left = float(transmission(obstacle_m, visibility))
        print(f"| {name} | {visibility} m | {obstacle_m} m | {left:.2g} |")


if __name__ == "__main__":
    main()
