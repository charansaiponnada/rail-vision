"""Camera geometry: project ground points into an image and back.

Axes follow OSDaR23: x forward, y left, z up, with the ground at z = 0. Lens distortion is ignored.
"""

from dataclasses import dataclass

import numpy as np
from raillabel.format import Camera

from railvision.types import Box


@dataclass(frozen=True)
class CameraModel:
    """A pinhole camera at `position` (metres). `rotation` turns camera axes into ground axes."""

    focal_px: float
    centre: tuple[float, float]
    position: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_osdar(cls, camera: Camera) -> "CameraModel":
        q, p, k = camera.extrinsics.quat, camera.extrinsics.pos, camera.intrinsics.camera_matrix
        x, y, z, w = q.x, q.y, q.z, q.w
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        return cls(k[0], (k[2], k[6]), np.array([p.x, p.y, p.z]), rotation)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (x, y) pixels and depth along the camera axis for an array of 3D points."""
        seen = (np.atleast_2d(points) - self.position) @ self.rotation
        depth = seen[:, 0]
        column = self.centre[0] - self.focal_px * seen[:, 1] / depth
        row = self.centre[1] - self.focal_px * seen[:, 2] / depth
        return np.stack([column, row], axis=1), depth

    def ground_point(self, column: float, row: float) -> np.ndarray | None:
        """Return where the line of sight through a pixel meets the ground, or None above it."""
        ray = self.rotation @ np.array(
            [
                1.0,
                (self.centre[0] - column) / self.focal_px,
                (self.centre[1] - row) / self.focal_px,
            ]
        )
        if ray[2] >= -1e-6:
            return None
        return self.position - ray * (self.position[2] / ray[2])


def transfer_box(box: Box, source: CameraModel, target: CameraModel) -> Box | None:
    """Find where a box seen by one camera appears in another.

    The cameras sit more than a metre apart, so the answer depends on distance. That comes from
    assuming the bottom of the box touches the ground. Returns None when it does not.
    """
    left, top, right, bottom = box
    ground = source.ground_point((left + right) / 2, bottom)
    if ground is None:
        return None
    (_,), (depth,) = source.project(ground)
    (foot,), (target_depth,) = target.project(ground)
    if target_depth <= 0:
        return None
    scale = (target.focal_px / target_depth) / (source.focal_px / depth)
    half_width, height = (right - left) / 2 * scale, (bottom - top) * scale
    return (
        float(foot[0] - half_width),
        float(foot[1] - height),
        float(foot[0] + half_width),
        float(foot[1]),
    )
