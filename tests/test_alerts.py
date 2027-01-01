import wave

import numpy as np
import pytest

from railvision.alerts import PRIORITY, AlertEngine, TrackedObstacle
from railvision.audio import RATE, SOUNDS, render, schedule, write_track
from railvision.signals import Aspect
from railvision.types import Detection


def obstacle(track_id=1, in_zone=True):
    return TrackedObstacle(Detection(0, "person", (0, 0, 1, 1), 0.8, track_id), in_zone, 140.0)


def run(engine, frames, obstacles, speed=60.0, start=0, aspect=None):
    """Feed the same scene for several frames at 10 frames per second."""
    events = []
    for frame in range(start, start + frames):
        events += engine.update(frame / 10, frame, obstacles, aspect, speed)
    return events


def test_one_object_gives_one_alert():
    (event,) = run(AlertEngine(), 100, [obstacle()])
    assert event.frame == 2  # third frame in the zone
    assert event.as_record() == {
        "t": 0.2, "frame": 2, "type": "obstacle", "class": "person", "confidence": 0.8,
        "distance_m": 140, "in_zone": True, "speed_kmph": 60.0, "alert": "obstacle",
    }  # fmt: skip


def test_object_outside_the_zone_is_silent():
    assert run(AlertEngine(), 50, [obstacle(in_zone=False)]) == []


def test_standing_train_is_silent_but_still_logs():
    (event,) = run(AlertEngine(), 50, [obstacle()], speed=0)
    assert event.alert is None and event.in_zone


def test_object_still_there_when_the_train_starts_is_announced():
    engine = AlertEngine()
    run(engine, 50, [obstacle()], speed=0)
    (event,) = run(engine, 50, [obstacle()], speed=1, start=50)
    assert event.alert == "obstacle" and event.frame == 50


def test_unknown_speed_does_not_silence_alerts():
    (event,) = run(AlertEngine(), 50, [obstacle()], speed=None)
    assert event.alert == "obstacle"


def test_second_object_is_logged_at_once_and_announced_after_the_pause():
    engine = AlertEngine(repeat_after_s=2)
    run(engine, 5, [obstacle(1)])
    events = run(engine, 40, [obstacle(1), obstacle(2)], start=5)
    assert [(e.frame, e.alert) for e in events] == [(7, None), (22, "obstacle")]


def test_signal_is_announced_on_change_even_at_standstill():
    engine = AlertEngine()
    events = run(engine, 5, [], speed=0, aspect=Aspect.RED)
    events += run(engine, 5, [], speed=0, aspect=Aspect.GREEN, start=5)
    assert [e.alert for e in events] == ["red", "green"]


def test_untracked_obstacle_is_rejected():
    with pytest.raises(ValueError):
        AlertEngine().update(0, 0, [obstacle(track_id=None)], None, 10)


def test_every_alert_has_its_own_rhythm():
    assert set(SOUNDS) == set(PRIORITY)
    rhythms = [tuple((f > 0, s) for f, s in tones) for tones in SOUNDS.values()]
    assert len(set(rhythms)) == len(rhythms)


def test_urgent_sound_cuts_in_and_others_wait():
    # Yellow lasts 0.4 s. Red at 0.1 s cuts it. Green at 0.2 s waits for red to end at 1.6 s.
    result = schedule([(0.0, "yellow"), (0.1, "red"), (0.2, "green")])
    assert [(name, round(start, 2)) for start, _, name in result] == [
        ("yellow", 0.0), ("red", 0.1), ("green", 1.6),
    ]  # fmt: skip
    assert result[0][1] == 0.1


def test_sound_track_has_the_alert_at_the_right_time(tmp_path):
    path = tmp_path / "track.wav"
    write_track(path, [(1.0, "obstacle")], 3)
    with wave.open(str(path)) as file:
        samples = np.frombuffer(file.readframes(file.getnframes()), "<i2")
    assert len(samples) == 3 * RATE
    assert not samples[: RATE - 1].any() and samples[RATE : RATE + len(render("obstacle"))].any()


def test_red_is_never_held_up_by_less_urgent_sounds_that_are_waiting():
    # Yellow is playing and green is waiting when red arrives. Red must still start at once.
    result = schedule([(0.0, "yellow"), (0.1, "green"), (0.2, "red")])
    assert [(name, round(start, 2)) for start, _, name in result] == [
        ("yellow", 0.0), ("red", 0.2), ("green", 1.7),
    ]  # fmt: skip
