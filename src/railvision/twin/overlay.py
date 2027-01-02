"""Draw the rails, danger zone and distances as coloured Gaussians.

They go in a splat file of their own, so any viewer that opens several files can show or hide them.
"""

import numpy as np

from railvision.twin.surfels import Surfels
from railvision.zone import ZONE_MARGIN_M

RAIL_COLOUR = (0.1, 0.8, 1.0)
ZONE_COLOUR = (1.0, 0.2, 0.1)
DISTANCE_COLOUR = (1.0, 1.0, 1.0)
LINE_SIGMA_M = 0.04
BEAD_SPACING_M = 0.05


def draw_zone(
    left: np.ndarray, right: np.ndarray, step_m: float = 10.0, margin_m: float = ZONE_MARGIN_M
) -> Surfels:
    """Draw both rails, the zone edges and a line across the zone every `step_m`.

    The rails are (N, 3) lines in metres, ordered away from the train. Distance is measured along
    the left rail from its first point. Lines every 50 m are three times as thick.
    """
    left, right = _resample(left), _resample(right)
    zone_left = left + margin_m * _sideways(left)
    zone_right = right - margin_m * _sideways(right)
    lines = [
        (left, RAIL_COLOUR, LINE_SIGMA_M),
        (right, RAIL_COLOUR, LINE_SIGMA_M),
        (zone_left, ZONE_COLOUR, LINE_SIGMA_M),
        (zone_right, ZONE_COLOUR, LINE_SIGMA_M),
    ]
    travelled = np.arange(len(left)) * BEAD_SPACING_M
    for distance in np.arange(step_m, travelled[-1], step_m):
        start = zone_left[np.searchsorted(travelled, distance)]
        # The far end is the closest point of the other edge, so the line crosses a curve squarely.
        end = zone_right[np.argmin(np.linalg.norm(zone_right - start, axis=1))]
        sigma = LINE_SIGMA_M * (3 if distance % 50 == 0 else 1)
        lines.append((_resample(np.stack([start, end])), DISTANCE_COLOUR, sigma))

    centres = np.vstack([points for points, _, _ in lines])
    return Surfels(
        centres=centres,
        axes=np.broadcast_to(np.eye(3), (len(centres), 3, 3)),
        sigmas=np.vstack([np.full((len(points), 3), sigma) for points, _, sigma in lines]),
        colours=np.vstack([np.tile(colour, (len(points), 1)) for points, colour, _ in lines]),
    )


def _resample(line: np.ndarray) -> np.ndarray:
    """Place points at equal steps along a line."""
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    steps = np.arange(0, travelled[-1], BEAD_SPACING_M)
    return np.stack([np.interp(steps, travelled, column) for column in line.T], axis=1)


def _sideways(line: np.ndarray) -> np.ndarray:
    """Return the level direction to the left of a line at each of its points."""
    along = np.gradient(line[:, :2], axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    return np.stack([-along[:, 1], along[:, 0], np.zeros(len(line))], axis=1)
