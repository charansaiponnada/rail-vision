"""Track and zone tests on drawn scenes whose true geometry is known."""

import cv2
import numpy as np
import pytest

from railvision.track import CameraMount, RailTrack, contrast_map, find_track
from railvision.zone import DangerZone

FOCAL, CAMERA_HEIGHT, HORIZON, CENTRE = 1000.0, 3.0, 300.0, 640.0
GAUGES = {"India": 1.676, "Germany": 1.435}


def project(lateral_m, distance_m):
    """Flat ground seen by a level camera. Positive lateral is to the right."""
    return CENTRE + FOCAL * lateral_m / distance_m, HORIZON + FOCAL * CAMERA_HEIGHT / distance_m


def centre_line(distance, radius):
    return 0 * distance if radius is None else distance**2 / (2 * radius)


def draw(spacing, radius=None, noise=6):
    """Draw dark rails on a light ground, with noise, sleepers and a second track alongside."""
    image = np.full((720, 1280), 170, np.float32)
    distance = np.linspace(7, 400, 6000)
    for track_offset in (0, 4.7):
        for side in (-0.5, 0.5):
            x, y = project(centre_line(distance, radius) + track_offset + side * spacing, distance)
            for i in range(len(x) - 1):
                thickness = max(1, round(FOCAL * 0.07 / distance[i]))
                a, b = (round(x[i]), round(y[i])), (round(x[i + 1]), round(y[i + 1]))
                cv2.line(image, a, b, 70, thickness)
    image += np.random.default_rng(0).normal(0, noise, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def mount(spacing, error=(0, 0)):
    slope = spacing / 2 / CAMERA_HEIGHT
    return CameraMount(HORIZON + error[0], CENTRE + error[1], -slope, slope)


@pytest.mark.parametrize("gauge", GAUGES.values(), ids=GAUGES.keys())
@pytest.mark.parametrize("radius", [None, 1500, -800], ids=["straight", "right", "left"])
def test_found_zone_is_right_to_a_third_of_a_metre(gauge, radius):
    spacing = gauge + 0.07
    found = find_track(draw(spacing, radius), mount(spacing, error=(6, -14)), spacing)
    zone = DangerZone(found, spacing)
    for distance in (10, 20, 40, 60, 80):
        centre = centre_line(distance, radius)
        x_left, row = project(centre - spacing / 2 - 2.5, distance)
        x_right, _ = project(centre + spacing / 2 + 2.5, distance)
        left, right = zone.edges(row)
        metres_per_pixel = distance / FOCAL
        assert abs(left - x_left) * metres_per_pixel < 0.33
        assert abs(right - x_right) * metres_per_pixel < 0.33


def straight_zone(spacing=1.746):
    distance = np.linspace(150, 8, 300)
    left, rows = project(-spacing / 2, distance)
    right, _ = project(spacing / 2, distance)
    return DangerZone(RailTrack(rows, left, right), spacing)


def person_at(lateral, distance):
    x, feet = project(lateral, distance)
    height, half_width = FOCAL * 1.7 / distance, FOCAL * 0.25 / distance
    return (x - half_width, feet - height, x + half_width, feet)


@pytest.mark.parametrize("distance", [7, 30, 140])
def test_people_inside_and_outside_the_zone(distance):
    # The zone ends 0.873 + 2.5 = 3.373 m from the centre. A person is 0.5 m wide here.
    zone = straight_zone()
    assert zone.contains(person_at(0, distance))
    assert zone.contains(person_at(3.3, distance))
    assert zone.contains(person_at(-3.3, distance))
    assert not zone.contains(person_at(3.8, distance))
    assert not zone.contains(person_at(-3.8, distance))


def test_person_beyond_visible_rails_is_kept_and_overhead_object_is_not():
    zone = straight_zone()
    assert zone.contains(person_at(0, 400))
    assert not zone.contains((600, 100, 680, 200))


def test_distance_comes_from_the_gauge():
    zone = straight_zone()
    _, row = project(0, 50)
    assert zone.distance_m(row, FOCAL) == pytest.approx(50, rel=0.01)
    _, row = project(0, 400)
    assert zone.distance_m(row, FOCAL) is None


def test_height_comes_from_the_gauge():
    zone = straight_zone()
    assert zone.height_m(person_at(2, 30)) == pytest.approx(1.7, rel=0.01)
    assert zone.height_m(person_at(2, 400)) is None


def test_wrong_gauge_changes_the_zone_width():
    # Using India's gauge on German track makes the 2.5 m margins 1.505/1.746 of their true size.
    spacing = 1.505
    right = straight_zone(spacing).edges(600)
    distance = np.linspace(150, 8, 300)
    left_rail, rows = project(-spacing / 2, distance)
    right_rail, _ = project(spacing / 2, distance)
    wrong = DangerZone(RailTrack(rows, left_rail, right_rail), 1.746).edges(600)
    rail_px = FOCAL * spacing * (600 - HORIZON) / (FOCAL * CAMERA_HEIGHT)
    margins = [(edges[1] - edges[0]) - rail_px for edges in (right, wrong)]
    assert margins[1] / margins[0] == pytest.approx(1.505 / 1.746, rel=0.001)


def test_crossed_rails_are_rejected():
    rows = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        DangerZone(RailTrack(rows, rows + 5, rows), 1.5)


def test_contrast_map_is_strongest_on_the_rails():
    image = draw(1.746)
    track = find_track(image, mount(1.746), 1.746)
    row = int(track.rows[-20])
    strength = contrast_map(image, track, 1.746)[row]
    for rail in (track.left[-20], track.right[-20]):
        on_rail = strength[round(rail) - 2 : round(rail) + 3].max()
        assert on_rail > 3 * np.median(strength) and on_rail > 5
    assert not contrast_map(image, track, 1.746)[: int(track.rows[0])].any()
