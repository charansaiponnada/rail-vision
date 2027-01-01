from railvision.tracker import Tracker
from railvision.types import Detection


def person(frame, x, width=10):
    return Detection(frame, "person", (x, 0, x + width, 20), 0.9)


def test_moving_object_keeps_its_id():
    tracker = Tracker()
    # Moves 12 px per frame but is only 10 px wide, so consecutive boxes never overlap.
    ids = [tracker.update(f, [person(f, 12 * f)])[0].track_id for f in range(5)]
    assert ids == [1] * 5


def test_id_survives_a_short_gap_but_not_a_long_one():
    tracker = Tracker(max_gap=3)
    assert tracker.update(0, [person(0, 0)])[0].track_id == 1
    assert tracker.update(3, [person(3, 0)])[0].track_id == 1
    assert tracker.update(7, [person(7, 0)])[0].track_id == 2


def test_two_people_get_two_ids():
    tracker = Tracker()
    assert {d.track_id for d in tracker.update(0, [person(0, 0), person(0, 100)])} == {1, 2}


def test_object_of_very_different_size_is_a_new_track():
    tracker = Tracker()
    tracker.update(0, [person(0, 0)])
    large = Detection(1, "person", (0, 0, 30, 60), 0.9)
    assert tracker.update(1, [large])[0].track_id == 2
