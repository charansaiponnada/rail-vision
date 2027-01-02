"""Show a real recording beside its Gaussian splat, with the same detection run on both.

    cargo build --release --manifest-path tools/splat_render/Cargo.toml
    uv run python scripts/compare_twin.py configs/tosno.yaml <splat.ply> <COLMAP folder>

The COLMAP folder is the output of its image_undistorter, with the model in sparse/ also saved as
text. The splat is rendered from the position of every real frame, so the two sides should match.
Writes outputs/twin_compare.mp4 and prints how well they do.

Nothing is trained on the splat. It is used to check whether the system behaves the same on a
rendered view as on the real one, which has to hold before rendered views can test anything.
"""

import argparse
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml
from demo import ROOT, draw, write

from railvision.detector import Detector, as_obstacles
from railvision.pipeline import FrameResult, Pipeline, Settings
from railvision.track import CameraMount
from railvision.types import iou

RENDERER = ROOT / "tools/splat_render/target/release/splat_render"
PANEL, TITLE = (960, 540), 36
# Every tenth frame is kept out of training, so the match there is not learned by heart.
HOLD_OUT_EVERY = 10
# The clip has 25 frames per second. It is played slower, because 120 frames last under 5 seconds.
RATE, PLAYBACK_RATE = 25, 10


def read_cameras(model: Path) -> tuple[list[str], list[str], tuple[int, int]]:
    """Return file names, renderer camera lines and picture size from a COLMAP text model."""
    (camera,) = _lines(model / "cameras.txt")
    _, kind, width, height, *intrinsics = camera.split()
    if kind == "SIMPLE_RADIAL" and float(intrinsics[3]) == 0:
        focal, *centre, _ = intrinsics
        intrinsics = [focal, focal, *centre]
    elif kind != "PINHOLE":
        raise ValueError(f"Expected pictures without lens distortion, got {kind}")
    # Each picture takes two lines. The second lists its points and may be empty.
    images = [line.split() for line in _lines(model / "images.txt")[::2]]
    images.sort(key=lambda row: row[9])
    poses = [" ".join(intrinsics + row[1:8]) for row in images]
    return [row[9] for row in images], poses, (int(width), int(height))


def _lines(path: Path) -> list[str]:
    """Return the lines of a COLMAP text file without its comments. Empty lines carry meaning."""
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]


def render(splat: Path, cameras: list[str], size: tuple[int, int], work: Path) -> Iterator:
    """Yield the rendered picture (BGR) and depth of each camera."""
    width, height = size
    camera_file = work / "cameras.txt"
    camera_file.write_text("\n".join(cameras))
    command = [RENDERER, splat, camera_file, str(width), str(height)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for _ in cameras:
            colour = process.stdout.read(width * height * 3)
            depth = process.stdout.read(width * height * 4)
            if len(depth) < width * height * 4:
                raise RuntimeError("The renderer stopped early")
            picture = np.frombuffer(colour, np.uint8).reshape(height, width, 3)[..., ::-1]
            yield picture.copy(), np.frombuffer(depth, "<f4").reshape(height, width)
    camera_file.unlink()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Return picture similarity in decibels. Higher is closer."""
    return float(10 * np.log10(255**2 / np.mean((a.astype(float) - b) ** 2)))


def rail_gap_px(real: FrameResult, splat: FrameResult) -> float | None:
    """Return the mean sideways distance between the rails found in the two pictures."""
    if not (real.track_found and splat.track_found):
        return None
    a, b = real.zone.track, splat.zone.track
    rows = np.arange(max(a.rows[0], b.rows[0]), min(a.rows[-1], b.rows[-1]))
    gaps = [
        np.abs(np.interp(rows, a.rows, x) - np.interp(rows, b.rows, y))
        for x, y in ((a.left, b.left), (a.right, b.right))
    ]
    return float(np.mean(gaps))


def matched(real: FrameResult, splat: FrameResult) -> tuple[int, int, int]:
    """Count obstacles seen in the real picture, in the splat, and in both at the same place."""
    a, b = as_obstacles(real.raw, 0), as_obstacles(splat.raw, 0)
    both = sum(any(x.group == y.group and iou(x.box, y.box) > 0.3 for y in b) for x in a)
    return len(a), len(b), both


def titled(title: str, picture: np.ndarray) -> np.ndarray:
    cell = np.full((PANEL[1] + TITLE, PANEL[0], 3), 25, np.uint8)
    cell[TITLE:] = cv2.resize(picture, PANEL, interpolation=cv2.INTER_AREA)
    write(cell, title, 12, 25, size=0.7)
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("splat", type=Path)
    parser.add_argument("colmap", type=Path)
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    names, cameras, size = read_cameras(arguments.colmap / "sparse")

    settings = Settings(
        CameraMount(**config["mount"]),
        config["rail_spacing_m"],
        config["min_contrast"],
        config["focal_px"],
    )
    detector = Detector(ROOT / "models/yolox_s.onnx")
    pipelines = Pipeline(settings, detector), Pipeline(settings, detector)
    speed = float(config["speed_kmph"])

    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    silent = output / "twin_silent.mp4"
    frame_size = (2 * PANEL[0], 2 * (PANEL[1] + TITLE))
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent), codec, PLAYBACK_RATE, frame_size)
    rows = []
    for i, (name, (splat, _)) in enumerate(
        zip(names, render(arguments.splat, cameras, size, output), strict=True)
    ):
        real = cv2.imread(str(arguments.colmap / "images" / name))
        found = [p.process(x, i, i / RATE, speed, False) for p, x in zip(pipelines, (real, splat))]
        held_out = i % HOLD_OUT_EVERY == 0
        rows.append((held_out, psnr(real, splat), rail_gap_px(*found), *matched(*found)))
        marked = [
            draw(x.copy(), r, "", speed, config["credit"])
            for x, r in zip((real, splat), found)
        ]
        kind = "not used in training" if held_out else "used in training"
        top = [
            titled(f"1. Real camera ({PLAYBACK_RATE / RATE:.0%} speed)", real),
            titled(f"2. Gaussian splat, same position (frame {kind})", splat),
        ]
        bottom = [
            titled("3. Rails, danger zone and detections on the real picture", marked[0]),
            titled("4. The same program on the splat", marked[1]),
        ]
        writer.write(np.vstack([np.hstack(top), np.hstack(bottom)]))
    writer.release()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", silent, "-c:v", "libx264", "-crf", "23",
         "-pix_fmt", "yuv420p", output / "twin_compare.mp4"],
        check=True,
    )  # fmt: skip
    silent.unlink()
    report(rows)


def report(rows: list[tuple]) -> None:
    for label, kept in (("used in training", False), ("held out", True)):
        values = [row[1] for row in rows if row[0] is kept]
        print(f"PSNR, frames {label}: mean {np.mean(values):.1f} dB over {len(values)} frames")
    gaps = [row[2] for row in rows if row[2] is not None]
    print(f"Rails found in both pictures: {len(gaps)} of {len(rows)} frames")
    if gaps:
        middle, worst = np.median(gaps), max(gaps)
        print(f"Rail position difference: median {middle:.1f} px, largest {worst:.1f} px")
    real, splat, both = np.sum([row[3:] for row in rows], axis=0)
    print(f"Obstacle detections: {real} real, {splat} on the splat, {both} at the same place")


if __name__ == "__main__":
    main()
