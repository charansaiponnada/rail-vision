"""Make the demonstration video with overlay, alert sounds and event log.

    uv run python scripts/demo.py configs/tosno.yaml

Writes demo.mp4, events.jsonl and snapshots into outputs/. The danger-zone alerts in this demo are
caused by artificial figures, which are marked as such in the picture.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from railvision.audio import write_track
from railvision.detector import Detector
from railvision.pipeline import FrameResult, Pipeline, Settings, self_check
from railvision.signals import Aspect
from railvision.synthetic import PERSON_HEIGHT_M, draw_person
from railvision.track import CameraMount, RailTrack, find_track
from railvision.types import Box

ROOT = Path(__file__).resolve().parents[1]
RED, GREEN, YELLOW, WHITE = (60, 60, 230), (90, 200, 90), (40, 200, 250), (255, 255, 255)
ASPECT_COLOURS = {
    Aspect.RED: RED,
    Aspect.YELLOW: YELLOW,
    Aspect.DOUBLE_YELLOW: YELLOW,
    Aspect.GREEN: GREEN,
}
# A figure is removed before the train reaches it.
CLOSEST_M = 12


def add_figures(image: np.ndarray, t: float, config: dict, track: RailTrack) -> list[Box]:
    """Draw the artificial figures that are in view at time `t`."""
    mount = config["mount"]
    slope = mount["right_slope"] - mount["left_slope"]
    camera_height = config["rail_spacing_m"] / slope
    boxes = []
    for figure in config["synthetic_figures"]:
        distance = figure["distance_m"] - (t - figure["from_s"]) * config["speed_kmph"] / 3.6
        if t < figure["from_s"] or distance < CLOSEST_M:
            continue
        scale = config["focal_px"] / distance
        row = track.horizon_row + camera_height * scale
        centre = np.interp(row, track.rows, (track.left + track.right) / 2)
        try:
            boxes.append(
                draw_person(
                    image, centre + figure["lateral_m"] * scale, row, PERSON_HEIGHT_M * scale
                )
            )
        except ValueError:
            continue  # Partly outside the picture.
    return boxes


def write(image: np.ndarray, text: str, x: float, y: float, colour=WHITE, size=0.5) -> None:
    position = (round(x), round(y))
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def rectangle(image: np.ndarray, box: Box, colour, thickness: int = 2) -> None:
    left, top, right, bottom = (round(v) for v in box)
    cv2.rectangle(image, (left, top), (right, bottom), colour, thickness)


def draw(
    image: np.ndarray, result: FrameResult, figures: list[Box], banner: str, speed: float, config: dict
) -> np.ndarray:
    if result.zone:
        shade = image.copy()
        cv2.fillPoly(shade, [result.zone.polygon()], RED)
        image = cv2.addWeighted(shade, 0.25, image, 0.75, 0)
    for figure in figures:
        write(image, "synthetic figure", figure[2] + 6, figure[1] + 10, size=0.4)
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
    write(image, f"{speed:.0f} km/h (assumed)", 12, 23)
    write(image, "track found" if result.track_found else "track lost, using last zone", 210, 23)
    if result.aspect is not None:
        name = result.aspect.name.replace("_", " ").lower()
        write(image, f"signal alert: {name}", 480, 23, ASPECT_COLOURS[result.aspect])
    if banner:
        write(image, banner, 760, 23, RED, 0.6)
    height = image.shape[0]
    write(image, "Research prototype. Not for train operation.", 12, height - 28, size=0.42)
    write(image, config["credit"], 12, height - 10, size=0.42)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--acknowledge-faults", action="store_true", help="start despite faults")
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
    output = ROOT / "outputs"
    (output / "snapshots").mkdir(parents=True, exist_ok=True)
    silent = output / "silent.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)

    first, last = config["frames"]
    if arguments.frames:
        last = min(last, first + arguments.frames)
    speed = float(config["speed_kmph"])
    events, scene_track, banner, banner_until = [], None, "", 0.0
    for frame in range(last):
        ok, image = video.read()
        if not ok:
            break
        if frame < first:
            continue
        t = (frame - first) / rate
        # The scene needs its own look at the track, so that figures stand on the real ground.
        near = mount.near(scene_track) if scene_track else mount
        scene_track = find_track(image, near, config["rail_spacing_m"]) or scene_track
        figures = add_figures(image, t, config, scene_track) if scene_track else []
        expected = any(start <= t <= end for start, end in config["signals_expected_s"])

        result = pipeline.process(image, frame, t, speed, expected)
        for event in result.events:
            if event.type == "obstacle" and event.alert:
                banner, banner_until = f"OBSTACLE: {event.label}", t + 1.5
        picture = draw(
            image, result, figures, banner if t < banner_until else "", speed, config
        )
        for event in result.events:
            record = event.as_record()
            if event.type != "signal" or event.alert:
                name = f"{frame:06d}_{event.type}_{event.label}.jpg"
                cv2.imwrite(str(output / "snapshots" / name), picture)
                record["snapshot"] = f"snapshots/{name}"
            events.append((event, record))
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
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", output / "demo.mp4"],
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
