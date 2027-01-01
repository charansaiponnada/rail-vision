"""Add fog to a clear picture with the standard daylight model.

Light from an object fades with distance and is replaced by grey fog light:

    seen = clear * transmission + fog * (1 - transmission),  transmission = exp(-3 d / V)

`V` is the meteorological visibility, the distance at which contrast falls to 5%.

This leaves out the halo around lamps, droplets on the lens, darkness, and sensor noise that grows
when the picture is brightened. Real fog is therefore harder than this.
"""

import math

import numpy as np

from railvision.types import Box

FOG_GREY = 200


def transmission(distance_m: np.ndarray | float, visibility_m: float) -> np.ndarray | float:
    """Return the share of an object's contrast that is left at a distance."""
    return np.exp(-math.log(20) * np.asarray(distance_m) / visibility_m)


def ground_depth(
    shape: tuple[int, ...], horizon_row: float, focal_px: float, camera_height_m: float
) -> np.ndarray:
    """Return the distance per pixel for flat ground. Everything above the horizon is at 1000 m.

    Upright objects get the distance of the ground behind them, which is too far. Use `set_depth`
    for the objects that matter.
    """
    rows = np.arange(shape[0], dtype=np.float32)
    depth = focal_px * camera_height_m / np.maximum(rows - horizon_row, 1e-3)
    return np.repeat(np.minimum(depth, 1000)[:, None], shape[1], axis=1)


def set_depth(depth: np.ndarray, box: Box, distance_m: float) -> None:
    """Place the contents of a box at one distance. Changes `depth` in place."""
    left, top, right, bottom = (max(0, round(v)) for v in box)
    depth[top:bottom, left:right] = distance_m


def add_fog(image: np.ndarray, depth: np.ndarray, visibility_m: float) -> np.ndarray:
    """Return the picture as it would look in fog of the given visibility."""
    share = transmission(depth, visibility_m)[..., None]
    return np.round(image * share + FOG_GREY * (1 - share)).astype(np.uint8)
