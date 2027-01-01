"""Run the pipeline live in a window, with sound.

    uv run python scripts/live.py configs/tosno.yaml
    uv run python scripts/live.py configs/tosno.yaml --stages
    uv run python scripts/live.py my_camera.yaml --source 0
    uv run python scripts/live.py my_camera.yaml --source rtsp://address/stream

Without --source the recording named in the settings is played at its normal speed. With a camera,
the settings must describe that camera: mounting, focal length and rail spacing. Speed is then
unknown, which counts as moving, and no signal is ever expected, because nothing supplies either.

Frames that arrive while another is being processed are skipped. The delay is shown in the window, in
red and with a fault in the log when it passes one second. Events go to
outputs/live_events.jsonl. Close the window to stop. Sound works on Windows only.
"""

import argparse
import json
import tempfile
import time
import tkinter
import winsound
from pathlib import Path

import cv2
import numpy as np
import yaml
from demo import RED, ROOT, WHITE, draw, stage_view, write

from railvision.alerts import Event
from railvision.audio import RATE, SOUNDS, render, write_track
from railvision.detector import Detector
from railvision.live import LiveSounds, LiveSource
from railvision.pipeline import Pipeline, Settings
from railvision.track import CameraMount

WINDOW_WIDTH = 1280
# Later than this, an alert is too old to trust. At 190 km/h it is more than 50 m of travel.
LATE_S = 1.0


class Window:
    """A plain window that shows one picture after another."""

    def __init__(self, title: str):
        self._root = tkinter.Tk()
        self._root.title(title)
        self._label = tkinter.Label(self._root)
        self._label.pack()
        self.open = True
        self._root.protocol("WM_DELETE_WINDOW", self._close)

    def show(self, image: np.ndarray) -> None:
        height = round(image.shape[0] * WINDOW_WIDTH / image.shape[1])
        small = cv2.resize(image, (WINDOW_WIDTH, height), interpolation=cv2.INTER_AREA)
        data = cv2.imencode(".ppm", small)[1].tobytes()
        # Tk does not keep the picture alive, so a reference has to.
        self._picture = tkinter.PhotoImage(data=data, format="ppm")
        self._label.configure(image=self._picture)
        self._root.update()

    def _close(self) -> None:
        self.open = False


def sound_files(folder: Path) -> dict[str, str]:
    """Write every alert sound to a file, because Windows can only play files in the background."""
    files = {}
    for name in SOUNDS:
        path = folder / f"{name}.wav"
        write_track(path, [(0, name)], len(render(name)) / RATE)
        files[name] = str(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--source", help="camera number or network address")
    parser.add_argument("--stages", action="store_true", help="show every stage in four panels")
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))

    recording = arguments.source is None
    speed = float(config["speed_kmph"]) if recording else None
    credit = config["credit"] if recording else "Live camera"
    expected_times = config["signals_expected_s"] if recording else []

    mount, spacing = CameraMount(**config["mount"]), config["rail_spacing_m"]
    detector = Detector(ROOT / "models/yolox_s.onnx")
    # The first run is slow. Doing it now keeps the first real frame on time.
    detector.run(np.zeros((64, 64, 3), np.uint8))
    pipeline = Pipeline(
        Settings(mount, spacing, config["min_contrast"], config["focal_px"]), detector
    )
    window = Window("Rail Vision live: research prototype, not for train operation")
    (ROOT / "outputs").mkdir(exist_ok=True)

    with (
        tempfile.TemporaryDirectory() as folder,
        (ROOT / "outputs/live_events.jsonl").open("w", encoding="utf-8") as log,
    ):
        files = sound_files(Path(folder))
        sounds = LiveSounds(
            lambda name: winsound.PlaySound(
                files[name], winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            )
        )
        if recording:
            source = LiveSource(str(ROOT / config["video"]), True, config["frames"][1])
        else:
            address = arguments.source
            source = LiveSource(int(address) if address.isdigit() else address, False)

        delays, late, banner, banner_until = [], False, "", 0.0
        while window.open and (item := source.next()) is not None:
            image, frame, t = item
            expected = any(start <= t <= end for start, end in expected_times)

            result = pipeline.process(image, frame, t, speed, expected)
            sounds.update(time.perf_counter(), [e.alert for e in result.events if e.alert])
            for event in result.events:
                log.write(json.dumps(event.as_record()) + "\n")
                log.flush()
                if event.type == "obstacle" and event.alert:
                    banner, banner_until = f"OBSTACLE: {event.label}", t + 1.5
            picture = draw(
                image.copy(), result, banner if t < banner_until else "", speed, credit
            )
            if arguments.stages:
                picture = stage_view(image, result, picture, spacing)
            if delays:
                text = f"{len(delays) / max(t, 0.1):.1f} frames/s, {delays[-1] * 1000:.0f} ms behind"
                colour = RED if late else WHITE
                write(picture, text, picture.shape[1] - 330, 24, colour, 0.6)
            window.show(picture)
            delays.append(time.perf_counter() - source.started - t)
            if delays[-1] > LATE_S and not late:
                fault = Event(t, frame, "fault", "running_late", None, None, None, speed, None)
                log.write(json.dumps(fault.as_record()) + "\n")
            late = delays[-1] > LATE_S
        source.close()
        winsound.PlaySound(None, 0)

    if delays:
        print(f"Processed {len(delays)} of {source.frames_read} frames in {t:.1f} s")
        print(f"Rate: {len(delays) / max(t, 0.1):.1f} frames per second")
        print(
            f"Delay from frame to screen: median {np.median(delays) * 1000:.0f} ms, "
            f"95th percentile {np.percentile(delays, 95) * 1000:.0f} ms, "
            f"over {LATE_S:.0f} s in {sum(d > LATE_S for d in delays)} frames"
        )
    if window.open and not recording:
        raise SystemExit("FAULT: the camera stopped sending pictures")


if __name__ == "__main__":
    main()
