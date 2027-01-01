"""Find the two rails of the train's own track in an image.

No trained model is involved. The search relies on facts that hold for any camera fixed to a
locomotive: the rails are a known distance apart, the camera height is constant, and the train
stands between the rails it is running on. Far from the train the rails may curve, so a straight
fit is refined row by row.

Known limits: it can follow the wrong leg of a switch, and it needs visible contrast between rail
and ground. `RailTrack.contrast` says how well the rails stood out, so that callers can reject a
weak result.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

RAIL_HEAD_M = 0.07


@dataclass(frozen=True)
class RailTrack:
    """Rail positions per image row. Rows increase downwards, towards the train.

    `contrast` is the mean difference between the weaker rail and the ground, in grey levels up to
    30. `horizon_row` and `vanishing_column` come from the straight fit. All three are unset for a
    track built from labels.
    """

    rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    contrast: float = float("nan")
    horizon_row: float = float("nan")
    vanishing_column: float = float("nan")


@dataclass(frozen=True)
class CameraMount:
    """How the camera sees the track, in pixels of the image being searched.

    `left_slope` and `right_slope` are how far each rail moves sideways per row below the horizon.
    Both follow from the mounting height and sideways offset, so they are measured once per
    installation. `horizon_row` and `vanishing_column` are where the rails meet on straight track.
    The three search ranges cover vibration and a camera that is not perfectly fixed.
    """

    horizon_row: float
    vanishing_column: float
    left_slope: float
    right_slope: float
    search_rows: float = 20
    search_columns: float = 40
    search_slope: float = 0.04

    def near(self, track: RailTrack, rows: float = 16, columns: float = 16) -> "CameraMount":
        """Narrow the search to where the track was in the previous frame."""
        return replace(
            self,
            horizon_row=track.horizon_row,
            vanishing_column=track.vanishing_column,
            search_rows=rows,
            search_columns=columns,
        )


def track_from_labels(left: np.ndarray, right: np.ndarray, rows: int = 200) -> RailTrack:
    """Build a track from two labelled polylines of (x, y) points, over the rows both cover."""
    left = left[np.argsort(left[:, 1])]
    right = right[np.argsort(right[:, 1])]
    top, bottom = max(left[0, 1], right[0, 1]), min(left[-1, 1], right[-1, 1])
    if top >= bottom:
        raise ValueError("The two rails have no image rows in common")
    ys = np.linspace(top, bottom, rows)
    return RailTrack(
        ys, np.interp(ys, left[:, 1], left[:, 0]), np.interp(ys, right[:, 1], right[:, 0])
    )


def find_track(
    image: np.ndarray, mount: CameraMount, spacing_m: float, min_width_px: float = 14
) -> RailTrack | None:
    """Locate the rails, or return None if the geometry leaves nothing to search.

    `spacing_m` is the distance between rail centres. Rows where the track is narrower than
    `min_width_px` are skipped, because a rail is then thinner than a pixel.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Row-wise running totals give the mean of any horizontal strip in two lookups.
    totals = np.pad(np.cumsum(grey.astype(np.float32), axis=1), ((0, 0), (1, 0)))

    horizon, vanishing, left_slope, right_slope, contrast = _fit_straight(
        totals, mount, spacing_m, min_width_px
    )
    gauge_slope = right_slope - left_slope
    top = int(np.ceil(horizon + min_width_px / gauge_slope))
    rows = np.arange(top, grey.shape[0] - 1, 2)
    if len(rows) < 10:
        return None
    depth = rows - horizon
    left = vanishing + left_slope * depth
    width = gauge_slope * depth
    shift = _follow_curve(totals, rows, left, width, spacing_m)
    return RailTrack(
        rows.astype(float), left + shift, left + shift + width, contrast, horizon, vanishing
    )


def contrast_map(image: np.ndarray, track: RailTrack, spacing_m: float) -> np.ndarray:
    """Return how rail-like each pixel is, 0 to 30 grey levels. Used only to show how the search works.

    The values are the ones `find_track` measures, with the rail width that `track` has in each row.
    Rows outside the track are zero.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    totals = np.pad(np.cumsum(grey.astype(np.float32), axis=1), ((0, 0), (1, 0)))
    rows = np.arange(int(track.rows[0]), int(track.rows[-1]) + 1)
    width = np.interp(rows, track.rows, track.right - track.left)
    result = np.zeros(grey.shape, np.float32)
    columns = np.arange(grey.shape[1])[None]
    result[rows] = _rail_contrast(totals, rows[:, None], columns, width[:, None], spacing_m)
    return result


def _fit_straight(
    totals: np.ndarray, mount: CameraMount, spacing_m: float, min_width_px: float
) -> tuple[float, float, float, float, float]:
    """Try every straight track within the search ranges and return the clearest one.

    A coarse pass covers the whole range, then a fine pass refines its winner.
    """
    gauge_slope = mount.right_slope - mount.left_slope
    fractions = np.linspace(0, 1, 50)[None]
    last = totals.shape[0] - 2

    def best_of(
        horizons: np.ndarray, columns: np.ndarray, offsets: np.ndarray
    ) -> tuple[float, float, float, float]:
        h, c, o = (
            a.ravel()[:, None] for a in np.meshgrid(horizons, columns, offsets, indexing="ij")
        )
        first = h + 2 * min_width_px / gauge_slope
        rows = np.clip(first + fractions * (last - first), 0, last).astype(int)
        depth = rows - h
        width = gauge_slope * depth
        left = c + (mount.left_slope + o) * depth
        # Taking the weaker rail stops one clear rail from making up for a missing one.
        contrast = np.minimum(
            _rail_contrast(totals, rows, left, width, spacing_m).mean(axis=1),
            _rail_contrast(totals, rows, left + width, width, spacing_m).mean(axis=1),
        )
        i = int(contrast.argmax())
        return float(h[i, 0]), float(c[i, 0]), float(o[i, 0]), float(contrast[i])

    def span(centre: float, reach: float, step: float) -> np.ndarray:
        count = round(reach / step)
        return centre + step * np.arange(-count, count + 1)

    horizon, column, offset, _ = best_of(
        span(mount.horizon_row, mount.search_rows, 4),
        span(mount.vanishing_column, mount.search_columns, 4),
        span(0, mount.search_slope, 0.01),
    )
    horizon, column, offset, contrast = best_of(
        span(horizon, 4, 1), span(column, 4, 1), span(offset, 0.01, 0.005)
    )
    return horizon, column, mount.left_slope + offset, mount.right_slope + offset, contrast


def _follow_curve(
    totals: np.ndarray, rows: np.ndarray, left: np.ndarray, width: np.ndarray, spacing_m: float
) -> np.ndarray:
    """Return the sideways shift per row that best follows the rails, by dynamic programming.

    Working from the train outwards, the shift may change by at most four pixels per two rows, enough
    for an 800 m radius at 100 m. Every pixel of change costs contrast, so noise does not bend the
    track. Both rails move together because the gauge is constant.
    """
    reach = max(20, totals.shape[1] // 12)
    shifts = np.arange(-reach, reach + 1)
    positions = left[:, None] + shifts[None]
    widths = width[:, None]
    left_rail = _rail_contrast(totals, rows[:, None], positions, widths, spacing_m)
    right_rail = _rail_contrast(totals, rows[:, None], positions + widths, widths, spacing_m)
    gain = np.minimum(left_rail, right_rail) + (left_rail + right_rail) / 4

    limit = 4
    steps = np.arange(-limit, limit + 1)
    cost_per_pixel = 3.0
    best = np.full(len(shifts), -np.inf)
    # The train is on this track, so the nearest row must agree with the straight fit.
    best[abs(shifts) <= 3] = 0
    best += gain[-1]
    came_from = np.zeros(gain.shape, dtype=int)
    for row in range(len(rows) - 2, -1, -1):
        padded = np.pad(best, limit, constant_values=-np.inf)
        options = np.stack(
            [padded[limit + s : limit + s + len(shifts)] - cost_per_pixel * abs(s) for s in steps]
        )
        choice = options.argmax(axis=0)
        best = options.max(axis=0) + gain[row]
        came_from[row] = np.clip(np.arange(len(shifts)) + steps[choice], 0, len(shifts) - 1)

    path = np.empty(len(rows), dtype=int)
    path[0] = int(best.argmax())
    for row in range(len(rows) - 1):
        path[row + 1] = came_from[row, path[row]]
    # The path moves in whole pixels. Averaging removes the steps, which real rails do not have.
    window = 9
    smooth = np.pad(shifts[path].astype(float), window // 2, mode="edge")
    return np.convolve(smooth, np.ones(window) / window, mode="valid")


def _rail_contrast(
    totals: np.ndarray, rows: np.ndarray, x: np.ndarray, width: np.ndarray, spacing_m: float
) -> np.ndarray:
    """Return how much a rail-wide strip at `x` differs from the ground on both sides.

    A rail may be brighter or darker than the ground, but it must differ in the same direction on
    both sides. That rejects the edge of a platform or of the ballast. The value is limited, so a
    few very strong rows cannot outvote the rest of the track.
    """
    half = np.maximum(width * RAIL_HEAD_M / spacing_m, 1.5) / 2
    rail = _strip_mean(totals, rows, x - half, x + half)
    before = rail - _strip_mean(totals, rows, x - 4 * half, x - 1.5 * half)
    after = rail - _strip_mean(totals, rows, x + 1.5 * half, x + 4 * half)
    agreed = np.where(before * after > 0, np.minimum(abs(before), abs(after)), 0)
    return np.minimum(agreed, 30)


def _strip_mean(
    totals: np.ndarray, rows: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    limit = totals.shape[1] - 1
    a = np.clip(np.round(start), 0, limit - 1).astype(int)
    b = np.minimum(np.maximum(np.round(end).astype(int), a + 1), limit)
    return (totals[rows, b] - totals[rows, a]) / (b - a)
