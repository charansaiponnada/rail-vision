"""Loader tests against a real OSDaR23 label file (see tests/data/README.md)."""

from pathlib import Path

import pytest

from railvision.osdar import load_labels, split_by_sequence

LABELS = Path(__file__).parent / "data" / "1_calibration_1.1_labels.json"


def test_loads_obstacles_of_the_chosen_camera():
    labels = load_labels(LABELS, "rgb_center")
    # The file holds 30 person and 50 road_vehicle boxes for rgb_center over 10 frames.
    groups = [t.group for t in labels.truths]
    assert (groups.count("person"), groups.count("vehicle"), len(groups)) == (30, 50, 80)
    assert labels.duration_s == pytest.approx(1.0, abs=0.01)


def test_distance_comes_from_lidar_or_stays_unknown():
    distances = [t.distance_m for t in load_labels(LABELS, "rgb_center").truths]
    assert None in distances
    assert all(10 < d < 300 for d in distances if d is not None)


def test_boxes_lie_inside_the_image():
    for t in load_labels(LABELS, "rgb_center").truths:
        left, top, right, bottom = t.box
        assert -1 <= left < right <= 2465 and -1 <= top < bottom <= 1601


def test_group_labels_become_ignore_regions():
    assert len(load_labels(LABELS, "rgb_highres_center").ignore_regions) == 10


def test_unknown_camera_is_reported():
    with pytest.raises(ValueError, match="no camera"):
        load_labels(LABELS, "nope")


def test_split_never_separates_parts_of_one_recording():
    names = [f"{n}_scene_{n}.{part}" for n in range(1, 22) for part in (1, 2)]
    split = split_by_sequence(names)
    assert sorted(sum(split.values(), [])) == sorted(names)
    recordings = [{name.split("_")[0] for name in part} for part in split.values()]
    assert all(recordings)
    assert not (recordings[0] & recordings[1] or recordings[0] & recordings[2] or recordings[1] & recordings[2])
