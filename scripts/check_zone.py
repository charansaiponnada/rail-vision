"""Compare the image-based danger zone with the same zone measured by lidar.

    uv run python scripts/check_zone.py <label file> --camera rgb_center

Only the labels are needed. The zone is built from the rails labelled in the image, as the system
would do. The reference takes the rails labelled in the lidar point cloud, moves them 2.5 m outwards
on the ground and projects them into the image. Differences are given in metres on the ground.

This tests the zone geometry. It does not test how well the rails are found.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import raillabel
from raillabel.format import Poly2d, Poly3d

from railvision.camera import CameraModel
from railvision.track import track_from_labels
from railvision.zone import ZONE_MARGIN_M, DangerZone

# OSDaR23 image labels follow the outer rail edges: 1.435 m gauge plus two rail heads.
SPACING_M = 1.435 + 2 * 0.07
DISTANCES_M = (20, 30, 40, 50, 60, 70, 80, 90)


def own_rails(frame, scene, kind: type, sensor: str) -> dict[str, np.ndarray]:
    """Return the labelled left and right rail of the train's own track, which has number 0."""
    names = "xyz" if kind is Poly3d else "xy"
    return {
        a.attributes["railSide"]: np.array([[getattr(p, n) for n in names] for p in a.points])
        for a in frame.annotations.values()
        if isinstance(a, kind)
        and a.sensor_id == sensor
        and scene.objects[a.object_id].type == "track"
        and int(a.attributes["trackID"]) == 0
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("--camera", default="rgb_center")
    arguments = parser.parse_args()
    scene = raillabel.load(arguments.labels)
    camera = scene.sensors[arguments.camera]
    model = CameraModel.from_osdar(camera)
    focal = model.focal_px

    errors = defaultdict(list)
    for frame in scene.frames.values():
        image = own_rails(frame, scene, Poly2d, arguments.camera)
        lidar = own_rails(frame, scene, Poly3d, "lidar")
        if len(image) < 2 or len(lidar) < 2:
            continue
        zone = DangerZone(track_from_labels(image["leftRail"], image["rightRail"]), SPACING_M)
        for distance in DISTANCES_M:
            for side, sign, edge in (("leftRail", 1, 0), ("rightRail", -1, 1)):
                rail = lidar[side]
                if distance > rail[-1, 0]:
                    continue
                y = np.interp(distance, rail[:, 0], rail[:, 1]) + sign * ZONE_MARGIN_M
                pixels, depth = model.project(np.array([distance, y, 0.0]))
                column, row = pixels[0]
                if row >= camera.intrinsics.height_px:
                    continue
                shift = (zone.edges(row)[edge] - column) * depth[0] / focal
                # Positive means the zone is wider than the lidar reference.
                errors[distance].append((shift * (-sign), zone.distance_m(row, focal), depth[0]))

    print(f"{scene.metadata.tagged_file}, {arguments.camera}")
    print("| Distance | Edges | Zone edge error, mean | Largest | Gauge-based distance, mean |")
    print("|---|---|---|---|---|")
    for distance, rows in errors.items():
        offsets = np.array([r[0] for r in rows])
        estimates = [r[1] for r in rows if r[1] is not None]
        estimate = f"{np.mean(estimates):.1f} m" if estimates else "no rails visible"
        print(
            f"| {distance} m | {len(rows)} | {offsets.mean():+.2f} m "
            f"| {abs(offsets).max():.2f} m | {estimate} |"
        )


if __name__ == "__main__":
    main()
