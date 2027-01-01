"""Make the demonstration video with overlay, alert sounds and event log.

    uv run python scripts/demo.py configs/tosno.yaml
    uv run python scripts/demo.py configs/tosno.yaml --stages

Writes demo.mp4, events.jsonl and snapshots into outputs/. With --stages the video is stages.mp4 and
shows four panels: camera picture, preprocessing, raw detections, and zone with alerts.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from railvision.audio import write_track
from railvision.detector import GROUP_OF_COCO_CLASS, TRAFFIC_LIGHT, Detector
from railvision.pipeline import FrameResult, Pipeline, Settings, self_check
from railvision.signals import Aspect
from railvision.track import CameraMount, contrast_map
from railvision.types import Box

ROOT = Path(__file__).resolve().parents[1]
RED, GREEN, YELLOW, WHITE = (60, 60, 230), (90, 200, 90), (40, 200, 250), (255, 255, 255)
ASPECT_COLOURS = {
    Aspect.RED: RED,
    Aspect.YELLOW: YELLOW,
    Aspect.DOUBLE_YELLOW: YELLOW,
    Aspect.GREEN: GREEN,
}
# Size of one panel in the stage view, and the height of the title above it.
PANEL, TITLE = (960, 540), 36


def write(image: np.ndarray, text: str, x: float, y: float, colour=WHITE, size=0.5) -> None:
    """Write text with a dark outline."""
    # The outline is the same text shifted by a pixel. Thicker text would come out wider in some
    # OpenCV builds and no longer line up.
    shifts = [(dx, dy, (0, 0, 0)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for dx, dy, shade in [*shifts, (0, 0, colour)]:
        position = (round(x) + dx, round(y) + dy)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, shade, 1, cv2.LINE_AA)


def rectangle(image: np.ndarray, box: Box, colour, thickness: int = 2) -> None:
    left, top, right, bottom = (round(v) for v in box)
    cv2.rectangle(image, (left, top), (right, bottom), colour, thickness)


def draw(
    image: np.ndarray,
    result: FrameResult,
    banner: str,
    speed: float | None,
    credit: str,
) -> np.ndarray:
    if result.zone:
        shade = image.copy()
        cv2.fillPoly(shade, [result.zone.polygon()], RED)
        image = cv2.addWeighted(shade, 0.25, image, 0.75, 0)
    for obstacle in result.obstacles:
        d = obstacle.detection
        colour = RED if obstacle.in_zone else WHITE
        rectangle(image, d.box, colour)
        where = "" if obstacle.distance_m is None else f" ~{obstacle.distance_m:.0f} m"
        write(image, f"{d.group}{where}", d.box[0], d.box[1] - 6, colour)
    for box, aspect in result.signals:
        name = "unreadable" if aspect is None else aspect.name.lower()
        rectangle(image, box, YELLOW, 1)
        write(image, f"signal: {name}", box[0], box[1] - 6, YELLOW, 0.4)

    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (25, 25, 25), -1)
    write(image, "speed unknown" if speed is None else f"{speed:.0f} km/h (assumed)", 12, 23)
    write(image, "track found" if result.track_found else "track lost, using last zone", 210, 23)
    if result.aspect is not None:
        name = result.aspect.name.replace("_", " ").lower()
        write(image, f"signal alert: {name}", 480, 23, ASPECT_COLOURS[result.aspect])
    if banner:
        write(image, banner, 760, 23, RED, 0.6)
    height = image.shape[0]
    write(image, "Research prototype. Not for train operation.", 12, height - 32, size=0.55)
    write(image, credit, 12, height - 10, size=0.55)
    return image


def draw_preprocessing(image: np.ndarray, result: FrameResult, spacing_m: float) -> np.ndarray:
    """Show the two inputs made from the picture: the rail contrast map and the enlarged crop."""
    if result.zone is None or result.window is None:
        return np.zeros_like(image)
    track = result.zone.track
    strength = np.uint8(contrast_map(image, track, spacing_m) * 255 / 30)
    picture = cv2.applyColorMap(strength, cv2.COLORMAP_INFERNO)
    for rail in (track.left, track.right):
        line = np.stack([rail, track.rows], axis=1).round().astype(np.int32)
        cv2.polylines(picture, [line], False, GREEN, 2, cv2.LINE_AA)
    # Nothing is measured above the horizon, so the crop fits there without hiding anything.
    left, top, right, bottom = result.window
    height = min(400, int(track.rows[0]) - 20)
    crop = cv2.resize(
        image[top:bottom, left:right], (height * (right - left) // (bottom - top), height)
    )
    picture[10 : 10 + height, 10 : 10 + crop.shape[1]] = crop
    rectangle(picture, (10, 10, 10 + crop.shape[1], 10 + height), YELLOW)
    x = crop.shape[1] + 30
    write(picture, "Left: far track, enlarged for the detector", x, 40, YELLOW, 0.8)
    write(picture, "Below: how rail-like each pixel is", x, 80, size=0.8)
    write(picture, "Green: rails found", x, 120, GREEN, 0.8)
    return picture


def draw_detections(image: np.ndarray, result: FrameResult) -> np.ndarray:
    """Show everything the detector reported, before the zone is applied."""
    picture = image.copy()
    if result.window:
        rectangle(picture, result.window, YELLOW, 1)
    for found in result.raw:
        if found.coco_class == TRAFFIC_LIGHT:
            name = "signal head"
        else:
            name = GROUP_OF_COCO_CLASS.get(found.coco_class, "not an obstacle class")
        colour = WHITE if name == "not an obstacle class" else GREEN
        rectangle(picture, found.box, colour)
        write(picture, f"{name} {found.confidence:.0%}", found.box[0], found.box[1] - 6, colour, 0.6)
    return picture


def stage_view(
    image: np.ndarray, result: FrameResult, final: np.ndarray, spacing_m: float
) -> np.ndarray:
    """Show every stage in two rows of two titled panels. `final` is the picture made by `draw`."""
    cells = []
    for title, picture in (
        ("1. Camera picture", image),
        ("2. Preprocessing", draw_preprocessing(image, result, spacing_m)),
        ("3. Detection: everything the model reports", draw_detections(image, result)),
        ("4. Danger zone and alerts", final),
    ):
        cell = np.full((PANEL[1] + TITLE, PANEL[0], 3), 25, np.uint8)
        cell[TITLE:] = cv2.resize(picture, PANEL, interpolation=cv2.INTER_AREA)
        write(cell, title, 12, 25, size=0.7)
        cells.append(cell)
    return np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--acknowledge-faults", action="store_true", help="start despite faults")
    parser.add_argument("--stages", action="store_true", help="show every stage in four panels")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    video_path, model = ROOT / config["video"], ROOT / "models/yolox_s.onnx"

    faults = self_check(model, video_path)
    for fault in faults:
        print(f"FAULT: {fault}")
    if faults and not arguments.acknowledge_faults:
        raise SystemExit("Self-check failed. Use --acknowledge-faults to start anyway.")

    mount = CameraMount(**config["mount"])
    pipeline = Pipeline(
        Settings(mount, config["rail_spacing_m"], config["min_contrast"], config["focal_px"]),
        Detector(model),
    )
    video = cv2.VideoCapture(str(video_path))
    rate = video.get(cv2.CAP_PROP_FPS)
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if arguments.stages:
        size = (2 * PANEL[0], 2 * (PANEL[1] + TITLE))
    output = ROOT / "outputs"
    (output / "snapshots").mkdir(parents=True, exist_ok=True)
    silent = output / "silent.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)

    first, last = config["frames"]
    if arguments.frames:
        last = min(last, first + arguments.frames)
    speed = float(config["speed_kmph"])
    events, banner, banner_until = [], "", 0.0
    for frame in range(last):
        ok, image = video.read()
        if not ok:
            break
        if frame < first:
            continue
        t = (frame - first) / rate
        expected = any(start <= t <= end for start, end in config["signals_expected_s"])

        result = pipeline.process(image, frame, t, speed, expected)
        for event in result.events:
            if event.type == "obstacle" and event.alert:
                banner, banner_until = f"OBSTACLE: {event.label}", t + 1.5
        picture = draw(
            image.copy(), result, banner if t < banner_until else "", speed, config["credit"]
        )
        for event in result.events:
            record = event.as_record()
            if event.type != "signal" or event.alert:
                name = f"{frame:06d}_{event.type}_{event.label}.jpg"
                cv2.imwrite(str(output / "snapshots" / name), picture)
                record["snapshot"] = f"snapshots/{name}"
            events.append((event, record))
        if arguments.stages:
            picture = stage_view(image, result, picture, config["rail_spacing_m"])
        writer.write(picture)
    writer.release()
    duration = (frame - first + 1) / rate

    with (output / "events.jsonl").open("w", encoding="utf-8") as log:
        for _, record in events:
            log.write(json.dumps(record) + "\n")
            print(record)
    sound = output / "alerts.wav"
    write_track(sound, [(e.t, e.alert) for e, _ in events if e.alert], duration)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", silent, "-i", sound, "-c:v", "libx264", "-crf", "23",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", output / ("stages.mp4" if arguments.stages else "demo.mp4")],
        check=True,
    )  # fmt: skip
    silent.unlink()
    sound.unlink()

    print(f"\n{frame - first + 1} frames, {duration:.1f} s. Processing time per frame, milliseconds:")
    total = np.zeros(1)
    for stage, values in pipeline.timings_ms.items():
        print(f"  {stage:28} median {np.median(values):6.1f}   95th {np.percentile(values, 95):6.1f}")
        if len(values) == frame - first + 1:
            total = total + np.array(values)
    if len(total) > 1:
        print(f"  {'total':28} median {np.median(total):6.1f}   95th {np.percentile(total, 95):6.1f}")


if __name__ == "__main__":
    main()
