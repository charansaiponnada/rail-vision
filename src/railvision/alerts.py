"""Decide which alerts to raise. This module holds the safety rules and knows nothing of images.

Rules:

* An obstacle in the danger zone raises one alert per object, once it has been seen in several
  frames.
* At exactly 0 km/h obstacle alerts are silent but still logged. Objects still present when the train
  moves off are then announced.
* An unknown speed counts as moving, so a broken speed feed cannot silence the system.
* A signal aspect is announced when it changes.
"""

from dataclasses import dataclass

from railvision.signals import Aspect
from railvision.types import Detection

# Most urgent first.
PRIORITY = ("red", "obstacle", "yellow", "double_yellow", "green")


@dataclass(frozen=True)
class TrackedObstacle:
    """A detection with the facts the alert rules need."""

    detection: Detection
    in_zone: bool
    distance_m: float | None


@dataclass(frozen=True)
class Event:
    """One line of the event log. `alert` is the sound to play, or None when only logged."""

    t: float
    frame: int
    type: str
    label: str
    confidence: float | None
    distance_m: float | None
    in_zone: bool | None
    speed_kmph: float | None
    alert: str | None

    def as_record(self) -> dict:
        """Return the log record, with the field names of the requirements document."""
        return {
            "t": round(self.t, 2),
            "frame": self.frame,
            "type": self.type,
            "class": self.label,
            "confidence": None if self.confidence is None else round(self.confidence, 2),
            "distance_m": None if self.distance_m is None else round(self.distance_m),
            "in_zone": self.in_zone,
            "speed_kmph": self.speed_kmph,
            "alert": self.alert,
        }


class AlertEngine:
    """Turns what is seen in each frame into events. Call `update` once per frame, in order."""

    def __init__(self, min_hits: int = 3, repeat_after_s: float = 2.0):
        """Set how cautious the engine is.

        `min_hits` is the number of frames an object must be seen in the zone. `repeat_after_s`
        spaces out obstacle sounds. An object that appears in between is announced when the time is
        up, if it is still there.
        """
        self._min_hits = min_hits
        self._repeat_after_s = repeat_after_s
        self._hits: dict[int, int] = {}
        self._logged: set[int] = set()
        self._announced: set[int] = set()
        self._last_obstacle_sound = float("-inf")
        self._aspect: Aspect | None = None

    def update(
        self,
        t: float,
        frame: int,
        obstacles: list[TrackedObstacle],
        aspect: Aspect | None,
        speed_kmph: float | None,
    ) -> list[Event]:
        events = []
        if aspect is not self._aspect:
            self._aspect = aspect
            if aspect is not None:
                name = aspect.name.lower()
                events.append(
                    Event(t, frame, "signal", name, None, None, None, speed_kmph, name)
                )
        for obstacle in obstacles:
            event = self._obstacle_event(t, frame, obstacle, speed_kmph)
            if event:
                events.append(event)
        return events

    def _obstacle_event(
        self, t: float, frame: int, obstacle: TrackedObstacle, speed_kmph: float | None
    ) -> Event | None:
        track_id = obstacle.detection.track_id
        if track_id is None:
            raise ValueError("Obstacles must be tracked before they reach the alert engine")
        if not obstacle.in_zone:
            return None
        self._hits[track_id] = self._hits.get(track_id, 0) + 1
        if self._hits[track_id] < self._min_hits or track_id in self._announced:
            return None

        audible = speed_kmph != 0 and t - self._last_obstacle_sound >= self._repeat_after_s
        if audible:
            self._announced.add(track_id)
            self._last_obstacle_sound = t
        elif track_id in self._logged:
            return None
        self._logged.add(track_id)
        return Event(
            t,
            frame,
            "obstacle",
            obstacle.detection.group,
            obstacle.detection.confidence,
            obstacle.distance_m,
            True,
            speed_kmph,
            "obstacle" if audible else None,
        )
