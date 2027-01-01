"""Run every stage on one video frame after another."""

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from railvision.alerts import AlertEngine, Event, TrackedObstacle
from railvision.detector import TRAFFIC_LIGHT, Detector, RawDetection, as_obstacles
from railvision.fusion import detect_in_window, far_crop, merge
from railvision.signals import Aspect, SignalMonitor, crop_box, read_aspect
from railvision.track import CameraMount, RailTrack, find_track
from railvision.tracker import Tracker
from railvision.types import Box
from railvision.zone import DangerZone


# Anything taller is not what the detector says it is. The usual cause is the rails themselves, which
# converge into a shape the detector takes for a person. There is no lower limit, because a child or
# a partly hidden person looks short.
MAX_HEIGHT_M = {"person": 3.0, "two_wheeler": 3.0, "vehicle": 6.0, "animal": 4.5}


@dataclass(frozen=True)
class Settings:
    """Everything that depends on the camera, the railway or the recording."""

    mount: CameraMount
    rail_spacing_m: float
    min_contrast: float
    focal_px: float
    crop_width_px: int = 320
    # Signals further than this from the far end of the track belong to other tracks.
    signal_reach_px: float = 160


@dataclass
class FrameResult:
    """What was found in one frame, for drawing and logging."""

    zone: DangerZone | None
    track_found: bool
    # Everything the detector reported, before tracking and the zone filter.
    raw: list[RawDetection]
    # The part of the image that was enlarged for the second look, or None without a track.
    window: tuple[int, int, int, int] | None
    obstacles: list[TrackedObstacle]
    signals: list[tuple[Box, Aspect | None]]
    aspect: Aspect | None
    events: list[Event]


@dataclass
class Pipeline:
    """Holds the state carried from frame to frame.

    When the rails are lost, the last known zone stays in use and a fault is logged after
    `track_loss_s`. The zone is then out of date, but dropping it would hide obstacles.
    """

    settings: Settings
    detector: Detector
    track_loss_s: float = 1.0
    timings_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def __post_init__(self) -> None:
        self._tracker = Tracker()
        self._monitor = SignalMonitor()
        self._alerts = AlertEngine()
        self._track: RailTrack | None = None
        self._zone: DangerZone | None = None
        self._track_seen_at: float | None = None
        self._loss_reported = False
        self._found_last = False

    def process(
        self,
        image: np.ndarray,
        frame: int,
        t: float,
        speed_kmph: float | None,
        signal_expected: bool,
    ) -> FrameResult:
        """Process a BGR frame taken `t` seconds into the recording."""
        with self._timed("track"):
            found = self._find_track(image, t)
        with self._timed("detect, whole image"):
            raw = self.detector.run(image)
        window = None
        if self._track is not None:
            with self._timed("detect, far crop"):
                window = far_crop(image.shape, self._track, self.settings.crop_width_px)
                raw = merge(raw, detect_in_window(self.detector, image, window))
        with self._timed("signals, tracking, alerts"):
            obstacles = [
                self._locate(d) for d in self._tracker.update(frame, as_obstacles(raw, frame))
            ]
            signals = [
                (r.box, read_aspect(crop_box(image, r.box)))
                for r in raw
                if r.coco_class == TRAFFIC_LIGHT and self._may_apply(r.box)
            ]
            aspect = self._monitor.update([reading for _, reading in signals], signal_expected)
            events = self._alerts.update(t, frame, obstacles, aspect, speed_kmph)
            events += self._track_fault(frame, t, speed_kmph)
        return FrameResult(self._zone, found, raw, window, obstacles, signals, aspect, events)

    def _find_track(self, image: np.ndarray, t: float) -> bool:
        s = self.settings
        # The narrow search is ten times faster. Time alone must not decide: in live use one slow
        # frame would then make the next search slow as well, and so on without end.
        recent = self._found_last or (
            self._track_seen_at is not None and t - self._track_seen_at < 0.5
        )
        self._found_last = False
        mount = s.mount.near(self._track) if self._track and recent else s.mount
        track = find_track(image, mount, s.rail_spacing_m)
        if track is None or track.contrast < s.min_contrast:
            return False
        self._track, self._track_seen_at, self._loss_reported = track, t, False
        self._zone = DangerZone(track, s.rail_spacing_m)
        self._found_last = True
        return True

    def _locate(self, detection) -> TrackedObstacle:
        if self._zone is None:
            # Without a zone nothing can be ruled out, so every obstacle counts.
            return TrackedObstacle(detection, True, None)
        height = self._zone.height_m(detection.box)
        possible = height is None or height <= MAX_HEIGHT_M[detection.group]
        return TrackedObstacle(
            detection,
            possible and self._zone.contains(detection.box),
            self._zone.distance_m(detection.box[3], self.settings.focal_px),
        )

    def _may_apply(self, box: Box) -> bool:
        if self._track is None:
            return True
        far_end = (self._track.left[0] + self._track.right[0]) / 2
        return abs((box[0] + box[2]) / 2 - far_end) <= self.settings.signal_reach_px

    def _track_fault(self, frame: int, t: float, speed_kmph: float | None) -> list[Event]:
        lost_for = t - (self._track_seen_at if self._track_seen_at is not None else 0.0)
        if lost_for < self.track_loss_s or self._loss_reported:
            return []
        self._loss_reported = True
        return [Event(t, frame, "fault", "track_not_found", None, None, None, speed_kmph, None)]

    @contextmanager
    def _timed(self, stage: str):
        start = time.perf_counter()
        yield
        self.timings_ms[stage].append((time.perf_counter() - start) * 1000)


def self_check(model: Path, video: Path) -> list[str]:
    """Return the faults found before starting. An empty list means ready."""
    faults = []
    try:
        Detector(model).run(np.zeros((64, 64, 3), np.uint8))
    except Exception as error:  # Any failure here is a fault to report, whatever its type.
        faults.append(f"Detector not working: {error}")
    capture = cv2.VideoCapture(str(video))
    if not capture.read()[0]:
        faults.append(f"No picture from {video}")
    capture.release()
    return faults
