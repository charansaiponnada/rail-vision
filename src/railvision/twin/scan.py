"""Lidar scans, and merging the scans of a moving train into one cloud."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scan:
    """One lidar frame.

    `points` are in the vehicle's axes (metres; x forward, y left, z up, ground at 0). `pose` is the
    4 x 4 matrix that moves them into the map, whose axes are those of the vehicle in the first
    frame. `colours` are RGB from 0 to 1. `sensor` is the lidar position in vehicle axes.
    """

    points: np.ndarray
    colours: np.ndarray
    pose: np.ndarray
    sensor: np.ndarray

    def to_map(self, points: np.ndarray) -> np.ndarray:
        """Move points from vehicle axes into the map."""
        return points @ self.pose[:3, :3].T + self.pose[:3, 3]


def merge(scans: Sequence[Scan], voxel_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine scans and return map points, their colours and the position each was seen from.

    Points are averaged within cubes of `voxel_m`. This evens out the density, which is far higher
    near the train, and keeps the scene small enough to open in a browser.
    """
    # Averaging each scan first keeps the memory for a long sequence down.
    averaged = []
    for scan in scans:
        viewpoint = np.broadcast_to(scan.to_map(scan.sensor), scan.points.shape)
        rows = np.hstack([scan.to_map(scan.points), scan.colours, viewpoint])
        averaged.append(_average_in_cubes(rows, voxel_m))
    merged = _average_in_cubes(np.vstack(averaged), voxel_m)
    return merged[:, :3], merged[:, 3:6], merged[:, 6:]


def _average_in_cubes(rows: np.ndarray, size_m: float) -> np.ndarray:
    """Average rows whose first three values fall in the same cube."""
    cubes = np.floor(rows[:, :3] / size_m).astype(np.int64)
    cubes -= cubes.min(axis=0)
    span = cubes.max(axis=0) + 1
    keys = (cubes[:, 0] * span[1] + cubes[:, 1]) * span[2] + cubes[:, 2]
    _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(group, column) / counts for column in rows.T], axis=1)
