"""Turn a lidar point cloud into flat Gaussians (surfels) and measure how well they fit.

Each point becomes one Gaussian. Its position is the point, and its orientation and size come from
the spread of the nearest neighbours, so no images, camera matching or training are needed. Nothing
is optimised afterwards: the result is a starting point for training on a GPU, and a usable scene on
its own where the lidar is dense.

Lengths are metres. Axes follow OSDaR23: x forward, y left, z up.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Thickness of a surfel. Viewers need a third size, and zero has no logarithm.
THICKNESS_M = 0.005
# Lone points have distant neighbours. Without a limit they would become huge floating discs.
MAX_SIGMA_M = 0.5
NEIGHBOURS = 12
# A Gaussian is treated as ending at two standard deviations, where it has faded to 14%.
EDGE_SIGMAS = 2.0

_FLANN_EXACT_KD_TREE = 4
# Factor of the constant spherical harmonic, which splat files use to store plain colour.
_SH_CONSTANT = 0.28209479177387814


@dataclass(frozen=True)
class Surfels:
    """N Gaussians. Columns of `axes` are the directions that `sigmas` refer to, normal last."""

    centres: np.ndarray  # (N, 3)
    axes: np.ndarray  # (N, 3, 3), right-handed rotation matrices
    sigmas: np.ndarray  # (N, 3), standard deviations
    colours: np.ndarray  # (N, 3), RGB from 0 to 1

    @property
    def normals(self) -> np.ndarray:
        return self.axes[:, :, 2]


def nearest(points: np.ndarray, queries: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return indices and distances of the `count` points nearest to each query, closest first."""
    if len(points) < count:
        raise ValueError(f"Need at least {count} points, got {len(points)}")
    index = cv2.flann_Index(
        np.ascontiguousarray(points, np.float32), {"algorithm": _FLANN_EXACT_KD_TREE}
    )
    # checks=-1 searches every branch that could hold a closer point, so the answer is exact.
    found, squared = index.knnSearch(
        np.ascontiguousarray(queries, np.float32), count, params={"checks": -1}
    )
    return found, np.sqrt(squared)


def from_points(
    points: np.ndarray, colours: np.ndarray, viewpoints: np.ndarray, neighbours: int = NEIGHBOURS
) -> Surfels:
    """Make one surfel per point.

    `viewpoints` holds the sensor position for each point and decides which side is the front.

    Where the neighbours form a line, as on a wire or a single scan line, the result is a needle
    and its normal has no meaning. Anything narrower than the neighbourhood, such as a rail head,
    gets the right position but tilted surfels.
    """
    centres = np.empty((len(points), 3))
    axes = np.empty((len(points), 3, 3))
    sigmas = np.empty((len(points), 3))
    # Work in blocks: the neighbourhoods of millions of points do not fit in memory together.
    for block in _blocks(len(points)):
        found, _ = nearest(points, points[block], neighbours)
        offsets = points[found] - points[found].mean(axis=1, keepdims=True)
        covariance = offsets.transpose(0, 2, 1) @ offsets / neighbours
        variance, directions = np.linalg.eigh(covariance)
        # eigh sorts upwards. The direction of least spread is the surface normal and goes last.
        axes[block] = directions[:, :, ::-1]
        sigmas[block] = np.sqrt(np.maximum(variance[:, ::-1], 0))
        centres[block] = points[block]
    sigmas = np.clip(sigmas, THICKNESS_M, MAX_SIGMA_M)
    sigmas[:, 2] = THICKNESS_M

    facing_away = ((viewpoints - centres) * axes[:, :, 2]).sum(axis=1) < 0
    axes[facing_away, :, 2] *= -1
    left_handed = np.linalg.det(axes) < 0
    axes[left_handed, :, 0] *= -1
    return Surfels(centres, axes, sigmas, np.asarray(colours, float))


def distance_to_surfels(surfels: Surfels, points: np.ndarray, candidates: int = 8) -> np.ndarray:
    """Return the distance from each point to the nearest surfel, treated as a flat ellipse.

    Distance along the surface counts once a point is past the edge, so a hole in the scene shows
    up as a large error. Measuring only to the infinite plane would hide it. The value is an upper
    bound: only the surfels with the nearest centres are tried, and the edge is approximated.
    """
    distances = np.empty(len(points))
    for block in _blocks(len(points)):
        found, _ = nearest(surfels.centres, points[block], min(candidates, len(surfels.centres)))
        offsets = points[block][:, None] - surfels.centres[found]
        local = np.einsum("nkji,nkj->nki", surfels.axes[found], offsets)
        in_plane = local[..., :2]
        radii = EDGE_SIGMAS * surfels.sigmas[found][..., :2]
        edge_ratio = np.linalg.norm(in_plane / radii, axis=2)
        beyond_edge = np.linalg.norm(in_plane, axis=2) * (1 - 1 / np.maximum(edge_ratio, 1))
        distances[block] = np.hypot(beyond_edge, local[..., 2]).min(axis=1)
    return distances


def write_ply(path: Path, surfels: Surfels, opacity: float = 0.95) -> None:
    """Write a binary splat file in the layout of the original 3D Gaussian splatting code.

    Only the constant colour term is stored, so surfaces look the same from every side. The file
    keeps z up, while most viewers expect y down and need the scene rotated.
    """
    columns = {
        **dict(zip(("x", "y", "z"), surfels.centres.T)),
        **dict(zip(("nx", "ny", "nz"), surfels.normals.T)),
        **{f"f_dc_{i}": (c - 0.5) / _SH_CONSTANT for i, c in enumerate(surfels.colours.T)},
        "opacity": np.full(len(surfels.centres), np.log(opacity / (1 - opacity))),
        **{f"scale_{i}": np.log(s) for i, s in enumerate(surfels.sigmas.T)},
        **{f"rot_{i}": q for i, q in enumerate(_quaternions(surfels.axes).T)},
    }
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(surfels.centres)}"]
    header += [f"property float {name}" for name in columns] + ["end_header"]
    with open(path, "wb") as file:
        file.write(("\n".join(header) + "\n").encode("ascii"))
        file.write(np.stack(list(columns.values()), axis=1).astype("<f4").tobytes())


def _quaternions(rotations: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to unit quaternions, ordered w, x, y, z."""
    r = rotations
    xx, yy, zz = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    yz, zx, xy = r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]
    syz, szx, sxy = r[:, 2, 1] + r[:, 1, 2], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 0] + r[:, 0, 1]
    # Each row below is the quaternion times four of its own components: w, x, y or z. The row of
    # the largest component avoids dividing by a value near zero.
    rows = np.stack(
        [
            np.stack([1 + xx + yy + zz, yz, zx, xy], axis=1),
            np.stack([yz, 1 + xx - yy - zz, sxy, szx], axis=1),
            np.stack([zx, sxy, 1 - xx + yy - zz, syz], axis=1),
            np.stack([xy, szx, syz, 1 - xx - yy + zz], axis=1),
        ],
        axis=1,
    )
    largest = np.argmax(np.einsum("nii->ni", rows), axis=1)
    chosen = rows[np.arange(len(rows)), largest]
    return chosen / np.linalg.norm(chosen, axis=1, keepdims=True)


def _blocks(count: int, size: int = 200_000):
    return (slice(start, start + size) for start in range(0, count, size))
