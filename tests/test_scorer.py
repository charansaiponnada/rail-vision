"""Scorer tests. Expected values are worked out by hand in the comments."""

import pytest

from railvision.scorer import FalseAlarms, Rate, combine, distance_bin, format_score, score
from railvision.types import Detection, GroundTruth, iou

BOX = (0.0, 0.0, 10.0, 20.0)
ELSEWHERE = (500.0, 500.0, 510.0, 520.0)


def truth(frame, distance, object_id="a", box=BOX, group="person"):
    return GroundTruth(frame, object_id, group, box, distance)


def found(frame, box=BOX, group="person", confidence=0.9, track_id=None):
    return Detection(frame, group, box, confidence, track_id)


def test_iou_of_half_shifted_box():
    # Overlap 5x20 = 100, union 200 + 200 - 100 = 300.
    assert iou(BOX, (5, 0, 15, 20)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "distance, name",
    [(0, "0-100 m"), (99.9, "0-100 m"), (100, "100-250 m"), (500, "over 500 m"), (None, "unknown")],
)
def test_distance_bin_edges(distance, name):
    assert distance_bin(distance) == name


def test_invalid_distance_is_rejected():
    with pytest.raises(ValueError):
        distance_bin(float("nan"))


def test_miss_rate_per_frame_and_per_object():
    # Object a: 3 frames at 50 m, found in 1, so 2/3 frames missed but the object is not missed.
    # Object b: 1 frame at 300 m, never found, so 1/1 missed both ways.
    truths = [truth(1, 50), truth(2, 50), truth(3, 50), truth(1, 300, "b", ELSEWHERE)]
    result = score(truths, [found(2)], duration_s=1)
    assert result.missed_frames["0-100 m"] == Rate(2, 3)
    assert result.missed_objects["0-100 m"] == Rate(0, 1)
    assert result.missed_frames["250-500 m"] == Rate(1, 1)
    assert result.missed_objects["250-500 m"] == Rate(1, 1)


def test_late_detection_does_not_hide_a_distant_miss():
    result = score([truth(1, 200), truth(2, 80)], [found(2)], duration_s=1)
    assert result.missed_objects["100-250 m"] == Rate(1, 1)
    assert result.missed_objects["0-100 m"] == Rate(0, 1)
    assert result.first_detection_m == {"a": 80}


def test_object_without_distance_is_still_counted():
    assert score([truth(1, None)], [], duration_s=1).missed_frames["unknown"] == Rate(1, 1)


def test_empty_bin_reports_no_data_instead_of_zero():
    result = score([], [], duration_s=1)
    assert result.missed_frames["over 500 m"].value is None
    assert "| over 500 m | no data | no data |" in format_score(result)


def test_one_detection_cannot_cover_two_people():
    result = score([truth(1, 50), truth(1, 50, "b")], [found(1)], duration_s=1)
    assert result.missed_frames["0-100 m"] == Rate(1, 2)


def test_wrong_group_is_a_hit_but_is_reported():
    result = score([truth(1, 50, group="animal")], [found(1)], duration_s=1)
    assert result.missed_frames["0-100 m"] == Rate(0, 1)
    assert result.wrong_group == 1
    assert result.false_alarms.count == 0


def test_false_track_counts_once_and_rate_is_per_hour():
    # One false track over three frames plus one untracked false detection: 2 events.
    # 36 s is 0.01 h, so 200 per hour.
    detections = [found(f, ELSEWHERE, track_id=7) for f in (1, 2, 3)] + [found(5, ELSEWHERE)]
    result = score([], detections, duration_s=36)
    assert result.false_alarms.count == 2
    assert result.false_alarms.per_hour == pytest.approx(200)


def test_detection_inside_a_crowd_is_not_a_false_alarm():
    result = score([], [found(1)], duration_s=1, ignore_regions={1: [(0, 0, 100, 100)]})
    assert result.false_alarms.count == 0


def test_intervals_match_published_values():
    # Poisson with 0 events: -ln(0.025) = 3.689. With 5 events: 1.623 to 11.668 (standard tables).
    assert FalseAlarms(0, 1).interval == pytest.approx((0, 3.689), abs=0.001)
    assert FalseAlarms(5, 1).interval == pytest.approx((1.623, 11.668), abs=0.001)
    # Wilson interval for 0 of 10: upper bound z^2 / (n + z^2) = 3.8416 / 13.8416.
    assert Rate(0, 10).interval == pytest.approx((0, 0.2775), abs=0.0001)


def test_combine_weights_by_sample_count():
    one = score([truth(1, 50)], [], duration_s=10)
    two = score([truth(f, 50) for f in range(3)], [found(f) for f in range(3)], duration_s=30)
    result = combine([one, two])
    assert result.missed_frames["0-100 m"] == Rate(1, 4)
    assert result.false_alarms.hours == pytest.approx(40 / 3600)
