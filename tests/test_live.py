import time

import cv2
import numpy as np
import pytest

from railvision.live import LiveSounds, LiveSource


@pytest.fixture
def clip(tmp_path):
    """One second of video at 25 frames per second."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for number in range(25):
        writer.write(np.full((48, 64, 3), number * 10, np.uint8))
    writer.release()
    return path


def test_slow_processing_skips_frames_but_does_not_fall_behind(clip):
    source = LiveSource(str(clip), is_file=True)
    numbers, delays = [], []
    while (item := source.next()) is not None:
        image, number, t = item
        assert abs(int(image.mean()) - number * 10) <= 3  # The picture belongs to its number.
        numbers.append(number)
        delays.append(time.perf_counter() - source.started - t)
        time.sleep(0.15)
    assert numbers == sorted(set(numbers)) and len(numbers) < 15
    assert numbers[-1] >= 20 and source.frames_read == 25
    assert max(delays) < 0.15


def test_recording_can_be_ended_early(clip):
    source = LiveSource(str(clip), is_file=True, last_frame=5)
    while source.next():
        pass
    assert source.frames_read == 5


def test_missing_source_is_an_error(tmp_path):
    with pytest.raises(OSError):
        LiveSource(str(tmp_path / "none.avi"), is_file=True)


def test_urgent_sound_cuts_in_and_others_wait():
    played = []
    sounds = LiveSounds(played.append)
    sounds.update(0.0, ["yellow"])  # Lasts 0.4 s.
    sounds.update(0.1, ["green"])
    assert played == ["yellow"]
    sounds.update(0.2, ["red"])  # Lasts 1.5 s.
    assert played == ["yellow", "red"]
    sounds.update(1.0, [])
    assert played == ["yellow", "red"]
    sounds.update(1.8, [])
    assert played == ["yellow", "red", "green"]
