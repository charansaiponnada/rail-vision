"""Link detections of the same object across frames.

A detection joins the track whose predicted position is nearest, measured in object heights. Box
overlap is the more common choice, but a standing person is narrow: at line speed someone beside the
track moves by more than their own width between frames, and the overlap is zero.

Identities can swap when people stand close together. That can cause a repeat alert for one of them.
"""

import math
from dataclasses import dataclass, replace

from railvision.types import Box, Detection


@dataclass
class _Track:
    id: int
    box: Box
    step: Box
    last_frame: int


class Tracker:
    """Gives every detection a track id. Call `update` once per frame, in order."""

    def __init__(self, max_shift: float = 0.75, max_gap: int = 12):
        """Set the limits for joining a track.

        `max_shift` is the largest distance from the predicted centre, in object heights.
        `max_gap` is how many frames an object may vanish and still keep its id.
        """
        self._max_shift = max_shift
        self._max_gap = max_gap
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, frame: int, detections: list[Detection]) -> list[Detection]:
        self._tracks = [t for t in self._tracks if frame - t.last_frame <= self._max_gap]
        pairs = sorted(
            (
                (_shift(_predict(track, frame), detection.box), t, d)
                for t, track in enumerate(self._tracks)
                for d, detection in enumerate(detections)
            )
        )
        owner: dict[int, _Track] = {}
        used: set[int] = set()
        for shift, t, d in pairs:
            if shift > self._max_shift:
                break
            if t not in used and d not in owner:
                used.add(t)
                owner[d] = self._tracks[t]

        result = []
        for d, detection in enumerate(detections):
            track = owner.get(d)
            if track is None:
                track = _Track(self._next_id, detection.box, (0.0, 0.0, 0.0, 0.0), frame)
                self._next_id += 1
                self._tracks.append(track)
            else:
                elapsed = max(1, frame - track.last_frame)
                track.step = tuple((n - o) / elapsed for n, o in zip(detection.box, track.box))
                track.box, track.last_frame = detection.box, frame
            result.append(replace(detection, track_id=track.id))
        return result


def _shift(a: Box, b: Box) -> float:
    """Distance between box centres in units of the larger height.

    Boxes whose heights differ by more than half are never the same object.
    """
    height_a, height_b = a[3] - a[1], b[3] - b[1]
    if min(height_a, height_b) < 0.5 * max(height_a, height_b):
        return math.inf
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    return math.hypot(dx, dy) / max(height_a, height_b)


def _predict(track: _Track, frame: int) -> Box:
    """Assume the box keeps moving and growing as it did last time."""
    elapsed = frame - track.last_frame
    left, top, right, bottom = (v + s * elapsed for v, s in zip(track.box, track.step))
    # A fast-shrinking box could turn inside out when extrapolated.
    return (left, top, right, bottom) if right > left and bottom > top else track.box
