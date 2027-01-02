"""Digital twin tests. All scenes here are synthetic."""

import numpy as np
import pytest

from railvision.twin import simulate
from railvision.twin.overlay import DISTANCE_COLOUR, ZONE_COLOUR, draw_zone
from railvision.twin.scan import Scan, merge
from railvision.twin.surfels import (
    THICKNESS_M,
    Surfels,
    distance_to_surfels,
    from_points,
    nearest,
    write_ply,
)


def flat_patch(spacing: float = 0.1) -> np.ndarray:
    x, y = np.meshgrid(np.arange(0, 2, spacing), np.arange(0, 2, spacing))
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)


def surfels_on(points: np.ndarray, above: float = 5.0) -> Surfels:
    return from_points(points, np.full_like(points, 0.5), points + [0, 0, above])


def rotations(quaternions: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternions.T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.array(rows).transpose(2, 0, 1)


def test_nearest_matches_a_full_search():
    random = np.random.default_rng(0)
    points, queries = random.uniform(0, 10, (3000, 3)), random.uniform(0, 10, (200, 3))
    _, distances = nearest(points, queries, 8)
    every = np.linalg.norm(points[None] - queries[:, None], axis=2)
    assert distances == pytest.approx(np.sort(every, axis=1)[:, :8], abs=1e-4)


@pytest.mark.parametrize("above", [5, -5])
def test_flat_ground_gives_flat_surfels_facing_the_sensor(above):
    surfels = surfels_on(flat_patch(), above)
    assert surfels.normals[:, 2] == pytest.approx(np.sign(above))
    assert np.linalg.det(surfels.axes) == pytest.approx(1)
    assert surfels.sigmas[:, 2] == pytest.approx(THICKNESS_M)
    # Neighbouring discs must overlap, or the ground would show gaps.
    assert (surfels.sigmas[:, 1] > 0.05).all()


def test_distance_counts_height_and_holes():
    surfels = surfels_on(flat_patch())
    above, beyond = distance_to_surfels(surfels, np.array([[1.0, 1.0, 0.3], [5.0, 1.0, 0.0]]))
    assert above == pytest.approx(0.3, abs=1e-3)
    # The patch ends at x = 1.9 and its last disc reaches a little further.
    assert 2.7 < beyond < 3.1


def test_ply_holds_the_same_surfels(tmp_path):
    random = np.random.default_rng(1)
    surfels = surfels_on(random.uniform(0, 3, (500, 3)))
    write_ply(tmp_path / "twin.ply", surfels)
    header, body = (tmp_path / "twin.ply").read_bytes().split(b"end_header\n")
    names = [line.split()[-1].decode() for line in header.splitlines() if b"property" in line]
    values = dict(zip(names, np.frombuffer(body, "<f4").reshape(500, len(names)).T))

    stored = np.stack([values[f"rot_{i}"] for i in range(4)], axis=1)
    assert rotations(stored) == pytest.approx(surfels.axes, abs=1e-5)
    scales = np.exp(np.stack([values[f"scale_{i}"] for i in range(3)], axis=1))
    assert scales == pytest.approx(surfels.sigmas, rel=1e-5)
    assert values["f_dc_0"] * 0.28209479 + 0.5 == pytest.approx(0.5)
    assert values["x"] == pytest.approx(surfels.centres[:, 0], rel=1e-5)


def test_merge_moves_scans_into_the_map_and_averages():
    turn_left = np.array([[0, -1, 0, 10], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    sensor = np.array([0.0, 0.0, 2.0])
    first = Scan(np.array([[10.01, 5.01, 0.01]]), np.array([[1.0, 0, 0]]), np.eye(4), sensor)
    second = Scan(np.array([[5.03, -0.03, 0.03]]), np.array([[0, 0, 1.0]]), turn_left, sensor)
    points, colours, viewpoints = merge([first, second], voxel_m=0.1)
    assert points == pytest.approx(np.array([[10.02, 5.02, 0.02]]))
    assert colours == pytest.approx(np.array([[0.5, 0, 0.5]]))
    assert viewpoints == pytest.approx(np.array([[5, 0, 2]]))


@pytest.fixture(scope="module")
def drive():
    track = simulate.StraightTrack(gauge_m=1.676)
    return track, simulate.drive(track, frames=12, step_m=1.0, noise_m=0.02, max_range_m=50)


def held_out_error(scans: list[Scan], shift_m: float = 0.0) -> np.ndarray:
    """Build from all scans but one, and measure that one after moving it up by `shift_m`."""
    surfels = from_points(*merge(scans[:6] + scans[7:], voxel_m=0.05))
    return distance_to_surfels(surfels, scans[6].to_map(scans[6].points) + [0, 0, shift_m])


def test_synthetic_scene_lies_on_the_true_surface(drive):
    track, scans = drive
    points, _, _ = merge(scans, voxel_m=0.05)
    assert np.percentile(track.distance_to_surface(points), 95) < 0.04
    # Further out, a drive this short leaves open ground between the scan lines.
    close = np.linalg.norm(scans[6].points - scans[6].sensor, axis=1) < 10
    assert np.percentile(held_out_error(scans)[close], 95) < 0.04


def test_error_reveals_a_wrong_position(drive):
    _, scans = drive
    assert np.median(held_out_error(scans, shift_m=0.1)) > 0.07


@pytest.mark.parametrize("gauge_m", [1.435, 1.676])
def test_overlay_zone_is_margin_outside_each_rail(gauge_m):
    rails = [np.array([[0, y, 0], [60, y, 0]], float) for y in (gauge_m / 2, -gauge_m / 2)]
    overlay = draw_zone(*rails)
    edges = overlay.centres[(overlay.colours == ZONE_COLOUR).all(axis=1)]
    assert np.abs(edges[:, 1]) == pytest.approx(gauge_m / 2 + 2.5)
    lines = overlay.centres[(overlay.colours == DISTANCE_COLOUR).all(axis=1)]
    assert np.unique(lines[:, 0].round(2)).tolist() == [10, 20, 30, 40, 50]


def test_overlay_zone_keeps_its_width_on_a_curve():
    angle = np.linspace(0, 0.3, 50)
    left, right = (
        np.stack([r * np.sin(angle), 300 - r * np.cos(angle), 0 * angle], axis=1)
        for r in (299.25, 300.75)
    )
    overlay = draw_zone(left, right)
    edges = overlay.centres[(overlay.colours == ZONE_COLOUR).all(axis=1)]
    radius = np.hypot(edges[:, 0], edges[:, 1] - 300)
    assert np.minimum(abs(radius - 296.75), abs(radius - 303.25)).max() < 0.02
