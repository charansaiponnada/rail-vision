from pathlib import Path

import numpy as np
import pytest
import raillabel

from railvision.camera import CameraModel, transfer_box
from railvision.detector import RawDetection
from railvision.fusion import detect_in_window, far_crop, merge
from railvision.osdar import load_labels
from railvision.track import RailTrack
from railvision.types import iou

LABELS = Path(__file__).parent / "data" / "1_calibration_1.1_labels.json"


def test_ground_point_reverses_projection():
    camera = CameraModel.from_osdar(raillabel.load(LABELS).sensors["ir_center"])
    point = np.array([60.0, 2.0, 0.0])
    (pixel,), _ = camera.project(point)
    assert camera.ground_point(*pixel) == pytest.approx(point, abs=1e-6)
    assert camera.ground_point(320, -5000) is None


def test_thermal_boxes_land_on_the_same_object_in_rgb():
    """Uses real labels of the same people and vehicles in both cameras."""
    sensors = raillabel.load(LABELS).sensors
    thermal, rgb = (CameraModel.from_osdar(sensors[n]) for n in ("ir_center", "rgb_center"))
    in_rgb = {(t.frame, t.object_id): t.box for t in load_labels(LABELS, "rgb_center").truths}
    overlaps = []
    for t in load_labels(LABELS, "ir_center").truths:
        if (t.frame, t.object_id) in in_rgb:
            moved = transfer_box(t.box, thermal, rgb)
            overlaps.append(iou(moved, in_rgb[t.frame, t.object_id]) if moved else 0.0)
    print(len(overlaps), np.round(sorted(overlaps), 2))
    assert np.median(overlaps) > 0.4


def test_merge_keeps_everything_found_by_only_one_look():
    a = RawDetection(0, (0, 0, 10, 20), 0.5)
    same = RawDetection(0, (1, 0, 11, 20), 0.8)
    other = RawDetection(0, (100, 0, 110, 20), 0.3)
    assert merge([a], [same, other]) == [same, other]


def test_crop_boxes_return_to_image_coordinates_and_cut_boxes_are_dropped():
    class FakeDetector:
        def run(self, image):
            assert image.shape[:2] == (60, 100)
            return [RawDetection(0, (10, 20, 30, 50), 0.9), RawDetection(0, (0, 20, 30, 50), 0.9)]

    result = detect_in_window(FakeDetector(), np.zeros((400, 600, 3)), (200, 100, 300, 160))
    assert [r.box for r in result] == [(210, 120, 230, 150)]


def test_far_crop_stays_inside_the_image():
    track = RailTrack(np.array([10.0, 700]), np.array([1270.0, 600]), np.array([1275.0, 800]))
    assert far_crop((720, 1280, 3), track, 320) == (960, 0, 1280, 192)
