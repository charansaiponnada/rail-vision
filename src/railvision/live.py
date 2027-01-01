"""Feed the pipeline from a source that does not wait: a camera, or a recording at normal speed.

Processing one frame takes longer than the time between frames on a computer without a GPU. Working
through every frame would fall further and further behind, so late frames are skipped and the newest
one is always used next. Alerts then lag by about one processing step, however long the run.
"""

import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from railvision.alerts import PRIORITY
from railvision.audio import RATE, render


class LiveSource:
    """Reads a video in the background and hands out its newest frame.

    `source` is a file, a network address or a camera number. Only a file is slowed down to its own
    frame rate; a camera sets its own pace. `last_frame` ends a file early.
    """

    def __init__(self, source: str | int, is_file: bool, last_frame: int | None = None):
        self._capture = cv2.VideoCapture(source)
        if not self._capture.isOpened():
            raise OSError(f"Cannot open {source}")
        self._interval = 1 / (self._capture.get(cv2.CAP_PROP_FPS) or 25) if is_file else None
        self._last_frame = last_frame
        self._newest: tuple[np.ndarray, int, float] | None = None
        self._ended = False
        self._changed = threading.Condition()
        self.started = time.perf_counter()
        self.frames_read = 0
        threading.Thread(target=self._read, daemon=True).start()

    def next(self) -> tuple[np.ndarray, int, float] | None:
        """Wait for a frame that was not handed out before. None means the video has ended.

        Returns the picture, its frame number and its time in seconds after `started`.
        """
        with self._changed:
            self._changed.wait_for(lambda: self._newest or self._ended)
            newest, self._newest = self._newest, None
            return newest

    def close(self) -> None:
        with self._changed:
            self._ended = True
            self._changed.notify_all()

    def _read(self) -> None:
        number = 0
        while not self._ended and (self._last_frame is None or number < self._last_frame):
            ok, image = self._capture.read()
            if not ok:
                break
            if self._interval is None:
                t = time.perf_counter() - self.started
            else:
                t = number * self._interval
                time.sleep(max(0, self.started + t - time.perf_counter()))
            with self._changed:
                self._newest = image, number, t
                self.frames_read = number + 1
                self._changed.notify_all()
            number += 1
        self._capture.release()
        self.close()


class LiveSounds:
    """Plays alerts as they happen, one at a time.

    A more urgent alert cuts off the current sound. Others wait, most urgent first. `play` must start
    the named sound, replacing any that is playing, and return at once.
    """

    def __init__(self, play: Callable[[str], None]):
        self._play = play
        self._waiting: list[str] = []
        self._current = ""
        self._ends = float("-inf")

    def update(self, now: float, alerts: list[str]) -> None:
        """Add new alerts and start a sound if one is due. Call for every processed frame."""
        self._waiting = sorted(self._waiting + alerts, key=PRIORITY.index)
        if not self._waiting:
            return
        name = self._waiting[0]
        busy = now < self._ends
        if busy and PRIORITY.index(name) >= PRIORITY.index(self._current):
            return
        self._waiting.pop(0)
        self._current, self._ends = name, now + len(render(name)) / RATE
        self._play(name)
