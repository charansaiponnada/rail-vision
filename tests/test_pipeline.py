"""Pipeline rules, with a stand-in detector so that no model file is needed."""

import numpy as np
import pytest

from railvision.detector import RawDetection
from railvision.pipeline import Pipeline, Settings, self_check
from railvision.signals import Aspect
from railvision.track import find_track
from tests.test_track_zone import FOCAL, draw, mount, person_at

SPACING = 1.746
SCENE = np.repeat(draw(SPACING)[..., None], 3, axis=2)


class FakeDetector:
    def __init__(self, *boxes):
        self._found = [RawDetection(0, box, 0.9) for box in boxes]

    def run(self, image):
        # Only the whole image is answered, so that crops add nothing.
        return self._found if image.shape == SCENE.shape else []


def run(detector, image=SCENE, frames=5, speed=60.0, expected=False):
    pipeline = Pipeline(Settings(mount(SPACING), SPACING, 6, FOCAL), detector)
    results = [pipeline.process(image, f, f / 2, speed, expected) for f in range(frames)]
    return results, [e for r in results for e in r.events]


def test_person_in_the_zone_raises_an_alert_with_distance():
    _, (event,) = run(FakeDetector(person_at(2, 40)))
    assert event.alert == "obstacle"
    assert event.distance_m == pytest.approx(40, rel=0.05)


def test_person_outside_the_zone_does_not():
    assert run(FakeDetector(person_at(6, 40)))[1] == []


def test_impossibly_tall_person_is_rejected_but_a_short_one_is_kept():
    left, top, right, feet = person_at(0, 40)
    tall = (left, feet - 3 * (feet - top), right, feet)
    short = (left, feet - 0.4 * (feet - top), right, feet)
    assert run(FakeDetector(tall))[1] == []
    assert len(run(FakeDetector(short))[1]) == 1


def test_expected_signal_that_is_not_seen_gives_red():
    results, events = run(FakeDetector(), expected=True)
    assert all(r.aspect is Aspect.RED for r in results)
    assert [e.alert for e in events] == ["red"]


def test_without_any_track_every_obstacle_counts_and_a_fault_is_logged():
    blank = np.full_like(SCENE, 128)
    results, events = run(FakeDetector(person_at(6, 40)), image=blank)
    assert not any(r.track_found for r in results)
    assert sorted(e.type for e in events) == ["fault", "obstacle"]


def test_self_check_reports_missing_model_and_video(tmp_path):
    faults = self_check(tmp_path / "none.onnx", tmp_path / "none.webm")
    assert len(faults) == 2


def test_slow_frames_do_not_keep_the_track_search_slow(monkeypatch):
    """After a success the narrow search is used, however long the frame took. A miss widens it."""
    reach = []

    def spy(image, used_mount, *rest):
        reach.append(used_mount.search_columns)
        return find_track(image, used_mount, *rest)

    monkeypatch.setattr("railvision.pipeline.find_track", spy)
    pipeline = Pipeline(Settings(mount(SPACING), SPACING, 6, FOCAL), FakeDetector())
    for frame, image in enumerate([SCENE, SCENE, np.full_like(SCENE, 128), SCENE]):
        pipeline.process(image, frame, frame * 2.0, 60, False)
    wide, narrow = mount(SPACING).search_columns, 16
    assert reach == [wide, narrow, narrow, wide]
