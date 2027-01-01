"""Alert sounds and the sound track of a recorded run.

Each alert differs in rhythm as well as pitch, so it can be told apart in a noisy cab and by people
with partial hearing loss. The choice of sounds has not been tried with loco pilots.
"""

import wave
from pathlib import Path

import numpy as np

from railvision.alerts import PRIORITY

RATE = 22050

# Each sound is a list of (frequency in Hz, seconds). Frequency 0 is silence.
SOUNDS: dict[str, list[tuple[float, float]]] = {
    "red": [(900, 0.25), (600, 0.25)] * 3,
    "obstacle": [(1500, 0.07), (0, 0.05)] * 6,
    "yellow": [(750, 0.4)],
    "double_yellow": [(750, 0.2), (0, 0.15), (750, 0.2)],
    "green": [(500, 0.12), (1000, 0.2)],
}


def render(name: str) -> np.ndarray:
    """Return a sound as samples between -1 and 1."""
    parts = []
    for frequency, seconds in SOUNDS[name]:
        time = np.arange(round(seconds * RATE)) / RATE
        tone = 0.6 * np.sin(2 * np.pi * frequency * time)
        # Short fades avoid clicks at the start and end of each tone.
        fade = np.minimum(1, np.minimum(time, time[::-1]) / 0.005)
        parts.append(tone * fade)
    return np.concatenate(parts)


def schedule(alerts: list[tuple[float, str]]) -> list[tuple[float, float, str]]:
    """Decide when each sound plays, as (start, end, name). One sound plays at a time.

    A more urgent alert cuts off the current sound at once. Others wait, most urgent first.
    """
    played: list[tuple[float, float, str]] = []
    waiting: list[str] = []

    def play(start: float, name: str) -> None:
        played.append((start, start + len(render(name)) / RATE, name))

    def play_waiting(until: float) -> None:
        while waiting and played[-1][1] <= until:
            waiting.sort(key=PRIORITY.index)
            play(played[-1][1], waiting.pop(0))

    for time, name in sorted(alerts, key=lambda a: (a[0], PRIORITY.index(a[1]))):
        play_waiting(time)
        if not played or played[-1][1] <= time:
            play(time, name)
        elif PRIORITY.index(name) < PRIORITY.index(played[-1][2]):
            played[-1] = (played[-1][0], time, played[-1][2])
            play(time, name)
        else:
            waiting.append(name)
    play_waiting(float("inf"))
    return played


def write_track(path: Path, alerts: list[tuple[float, str]], duration_s: float) -> None:
    """Write a mono WAV file of the given length with every alert in place."""
    samples = np.zeros(round(duration_s * RATE))
    for start, end, name in schedule(alerts):
        first = round(start * RATE)
        sound = render(name)[: round((end - start) * RATE)][: max(0, len(samples) - first)]
        samples[first : first + len(sound)] = sound
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((samples * 32767).astype("<i2").tobytes())
