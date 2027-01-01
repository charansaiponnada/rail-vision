"""The danger zone beside the track, and distance along it.

The rails act as a ruler. Their real spacing is known, so the spacing in pixels gives the scale of
the ground at every image row. On a curve, a horizontal image row crosses the track at a slant, which
stretches the spacing and the zone by the same factor, so the ratio stays right.

The ground beside the track is assumed to be level with the rails. On an embankment or in a cutting
the zone is drawn too near or too far.
"""

import math

import numpy as np

from railvision.track import RailTrack
from railvision.types import Box

ZONE_MARGIN_M = 2.5


class DangerZone:
    """Zone from `margin_m` outside the left rail to `margin_m` outside the right rail.

    `spacing_m` must be the real distance between the two traced lines. For lines along the rail
    centres that is the gauge plus one rail head. Gauge itself is measured between the inner faces.
    """

    def __init__(self, track: RailTrack, spacing_m: float, margin_m: float = ZONE_MARGIN_M):
        width = track.right - track.left
        if (width <= 0).any():
            raise ValueError("The right rail must be to the right of the left rail")
        margin_px = width * margin_m / spacing_m
        self._track = track
        self._spacing_m = spacing_m
        self._left = track.left - margin_px
        self._right = track.right + margin_px
        # Track width shrinks linearly to zero at the horizon of a flat ground plane.
        slope, offset = np.polyfit(track.rows, width, 1)
        self.horizon_row = -offset / slope if slope > 0 else -math.inf

    def edges(self, row: float) -> tuple[float, float]:
        """Return the zone's left and right column at an image row.

        Above the last visible piece of rail the zone keeps its final width. That is wider than the
        truth, so a distant object is included rather than lost.
        """
        rows = self._track.rows
        if row > rows[-1]:
            return _extend(rows, self._left, row), _extend(rows, self._right, row)
        return float(np.interp(row, rows, self._left)), float(np.interp(row, rows, self._right))

    def contains(self, box: Box) -> bool:
        """Tell whether an object stands in the zone, judged by the bottom edge of its box.

        Touching the zone is enough. An object whose feet are above the horizon is not on the
        ground near the track.
        """
        left, _, right, bottom = box
        if bottom <= self.horizon_row:
            return False
        zone_left, zone_right = self.edges(bottom)
        return right >= zone_left and left <= zone_right

    def distance_m(self, row: float, focal_px: float) -> float | None:
        """Estimate the distance along the camera axis to the ground at an image row.

        Returns None where the rails are not visible, rather than extrapolate towards the horizon,
        where a one-row error can mean hundreds of metres.
        """
        rows = self._track.rows
        if not rows[0] <= row:
            return None
        width = self._track.right - self._track.left
        at_row = _extend(rows, width, row) if row > rows[-1] else np.interp(row, rows, width)
        return float(focal_px * self._spacing_m / at_row)

    def height_m(self, box: Box) -> float | None:
        """Estimate how tall an object is, or None where the rails are not visible.

        Uses the rail spacing at the object's feet as the scale, so no focal length is needed.
        """
        metres_per_pixel = self.distance_m(box[3], focal_px=1.0)
        return None if metres_per_pixel is None else (box[3] - box[1]) * metres_per_pixel

    def polygon(self) -> np.ndarray:
        """Return the outline as integer (x, y) points, for drawing."""
        rows = self._track.rows
        left = np.stack([self._left, rows], axis=1)
        right = np.stack([self._right, rows], axis=1)[::-1]
        return np.round(np.concatenate([left, right])).astype(np.int32)


def _extend(rows: np.ndarray, values: np.ndarray, row: float) -> float:
    """Continue the last part of the line below the lowest known row."""
    start = max(0, len(rows) - 20)
    slope = (values[-1] - values[start]) / (rows[-1] - rows[start])
    return float(values[-1] + slope * (row - rows[-1]))
