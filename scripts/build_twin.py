"""Build a digital twin of a stretch of track from an unpacked OSDaR23 sequence.

    uv run python scripts/build_twin.py data/osdar23/5_station_bergedorf_5.1
    uv run python scripts/build_twin.py --synthetic

Writes two splat files to outputs/twin: the scene, and an overlay with the rails, the danger zone
and a line every 10 m. Every tenth frame is left out and used to measure the error.

--synthetic uses a made-up scene and is only for checking the program.
"""

import argparse
from pathlib import Path

import numpy as np

from railvision.twin import osdar_scans, simulate, surfels
from railvision.twin.overlay import draw_zone
from railvision.twin.scan import merge

HOLD_OUT_EVERY = 10
RANGE_BINS_M = ((0, 25), (25, 50), (50, 100), (100, np.inf))
GAP_M = 0.2
GAUGE_M = 1.435


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("sequence", type=Path, nargs="?")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--camera", default="rgb_center")
    parser.add_argument("--voxel", type=float, default=0.05, help="point spacing in metres")
    parser.add_argument("--range", type=float, default=100.0, help="ignore points beyond, metres")
    parser.add_argument("--out", type=Path, default=Path("outputs/twin"))
    arguments = parser.parse_args()

    if arguments.synthetic:
        name = "SYNTHETIC"
        track = simulate.StraightTrack(GAUGE_M)
        scans = simulate.drive(track, 50, 1.0, noise_m=0.02, max_range_m=arguments.range)
        rails = track.rails
    else:
        name = arguments.sequence.name
        scans = list(osdar_scans.load_scans(arguments.sequence, arguments.camera, arguments.range))
        rails = osdar_scans.own_rails(next(arguments.sequence.glob("*_labels.json")))
    if len(scans) < HOLD_OUT_EVERY:
        parser.error(f"{name} has {len(scans)} frames, too few to leave any out")

    first = HOLD_OUT_EVERY // 2
    held_out = scans[first::HOLD_OUT_EVERY]
    used = [scan for i, scan in enumerate(scans) if i % HOLD_OUT_EVERY != first]
    scene = surfels.from_points(*merge(used, arguments.voxel))

    arguments.out.mkdir(parents=True, exist_ok=True)
    scene_path = arguments.out / f"{name}.ply"
    surfels.write_ply(scene_path, scene)
    surfels.write_ply(arguments.out / f"{name}_overlay.ply", draw_zone(*rails))

    size_mb = scene_path.stat().st_size / 1e6
    print(f"{name}: {len(used)} frames, {len(scene.centres)} surfels, {size_mb:.0f} MB")
    print_errors(scene, held_out)


def print_errors(scene: surfels.Surfels, held_out: list) -> None:
    """Print how far the points of unused frames lie from the scene, by distance from the lidar."""
    errors = [surfels.distance_to_surfels(scene, scan.to_map(scan.points)) for scan in held_out]
    ranges = [np.linalg.norm(scan.points - scan.sensor, axis=1) for scan in held_out]
    error, distance = np.concatenate(errors), np.concatenate(ranges)
    print(f"Held out: {len(held_out)} frames")
    print(f"| Range | Points | Median error | 95th percentile | Over {GAP_M} m |")
    print("|---|---|---|---|---|")
    for low, high in RANGE_BINS_M:
        chosen = error[(distance >= low) & (distance < high)]
        label = f"{low}-{high} m" if np.isfinite(high) else f"over {low} m"
        if not len(chosen):
            print(f"| {label} | 0 | no data | no data | no data |")
            continue
        middle, worst = np.percentile(chosen, [50, 95]) * 1000
        gaps = (chosen > GAP_M).mean()
        print(f"| {label} | {len(chosen)} | {middle:.0f} mm | {worst:.0f} mm | {gaps:.1%} |")


if __name__ == "__main__":
    main()
