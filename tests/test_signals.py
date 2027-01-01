import numpy as np
import pytest

from railvision.signals import Aspect, SignalMonitor, read_aspect
from railvision.synthetic import draw_signal_head

RED, YELLOW, DOUBLE, GREEN = Aspect


@pytest.mark.parametrize(
    "lamps, aspect",
    [
        ({3: "red"}, RED),
        ({2: "yellow"}, YELLOW),
        ({0: "yellow", 2: "yellow"}, DOUBLE),
        ({1: "green"}, GREEN),
        ({}, None),
        # Impossible combinations must never come out as the less restrictive aspect.
        ({1: "green", 3: "red"}, RED),
        ({1: "green", 2: "yellow"}, None),
        ({0: "green", 2: "green"}, None),
    ],
)
def test_reads_drawn_signals(lamps, aspect):
    assert read_aspect(draw_signal_head(lamps, 80)) is aspect


def test_coloured_background_is_not_a_lamp():
    green_field = np.full((80, 40, 3), (60, 200, 60), np.uint8)
    assert read_aspect(green_field) is None


def test_tiny_or_empty_picture_is_unreadable():
    assert read_aspect(draw_signal_head({1: "green"}, 8)) is None
    assert read_aspect(np.zeros((0, 0, 3), np.uint8)) is None


def announce(readings, expected=True):
    """Feed one reading per frame. Use a list for several heads, [] for none seen."""
    monitor = SignalMonitor()
    return [
        monitor.update(r if isinstance(r, list) else [r], expected) for r in readings
    ]


def test_green_needs_three_frames_and_is_red_until_then():
    assert announce([GREEN] * 4) == [RED, RED, GREEN, GREEN]


def test_red_applies_at_once_and_clears_only_after_three_frames():
    assert announce([GREEN] * 3 + [RED] + [GREEN] * 3)[2:] == [GREEN, RED, RED, RED, GREEN]


@pytest.mark.parametrize("gap", [None, []], ids=["unreadable", "not seen"])
def test_expected_signal_that_cannot_be_read_is_red(gap):
    assert announce([gap] * 3) == [RED] * 3
    assert announce([GREEN] * 3 + [gap])[-1] is RED


def test_conflicting_readings_resolve_to_the_more_restrictive():
    assert announce([GREEN, YELLOW, GREEN])[-1] is YELLOW
    assert announce([[GREEN, YELLOW]] * 3)[-1] is YELLOW
    assert announce([[GREEN, RED]])[-1] is RED
    assert announce([[GREEN, None]] * 3)[-1] is RED


def test_without_an_expected_signal_silence_is_normal():
    assert announce([[], [], []], expected=False) == [None] * 3
    assert announce([GREEN] * 3, expected=False) == [None, None, GREEN]
    assert announce([RED], expected=False) == [RED]


def test_green_is_never_announced_unless_the_last_three_frames_were_all_green():
    choices = [None, [], *Aspect]
    rng = np.random.default_rng(1)
    for _ in range(300):
        sequence = [choices[i] for i in rng.integers(0, len(choices), 12)]
        for i, result in enumerate(announce(sequence)):
            assert result is not None
            if result is GREEN:
                assert sequence[max(0, i - 2) : i + 1] == [GREEN] * 3
