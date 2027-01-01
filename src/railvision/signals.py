"""Read the aspect of a colour-light signal, and decide what to announce.

The reader looks for lit lamps by colour and brightness. It returns UNKNOWN whenever the picture is
not clear, and never fills the gap with a guess. `SignalMonitor` then turns UNKNOWN into RED if a
signal is expected.

Semaphore signals, shunt signals, route indicators and flashing aspects are not supported.
"""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from railvision.types import Box


class Aspect(IntEnum):
    """Signal aspects, most restrictive first, so that `min` picks the safer of two readings."""

    RED = 0
    YELLOW = 1
    DOUBLE_YELLOW = 2
    GREEN = 3


@dataclass(frozen=True)
class Lamp:
    """A lit lamp in a picture of a signal head, in pixels."""

    colour: str
    x: float
    y: float
    size: float


# OpenCV hue runs from 0 to 179. The gaps between ranges are deliberate: an in-between hue is
# unreadable rather than rounded to the nearest colour.
HUE_RANGES = {
    "red": ((0, 7), (168, 179)),
    "yellow": ((11, 33),),
    "green": ((48, 98),),
}
MIN_HEAD_HEIGHT_PX = 12
MIN_SATURATION = 110
MIN_BRIGHTNESS = 150


def read_aspect(head: np.ndarray) -> Aspect | None:
    """Read the aspect from a BGR picture cropped to one signal head. None means unreadable."""
    lamps = find_lamps(head)
    colours = {lamp.colour for lamp in lamps}
    if not lamps:
        return None
    if "red" in colours:
        return Aspect.RED
    if len(colours) > 1:
        # Green with yellow is not a valid aspect here, so at least one of them is a mistake.
        return None
    if colours == {"green"}:
        return Aspect.GREEN if len(lamps) == 1 else None
    if len(lamps) == 1:
        return Aspect.YELLOW
    return Aspect.DOUBLE_YELLOW if _is_double(lamps) else Aspect.YELLOW


def crop_box(image: np.ndarray, box: Box) -> np.ndarray:
    """Cut a detected signal head out of an image, limited to the image area."""
    left, top, right, bottom = (max(0, round(v)) for v in box)
    return image[top:bottom, left:right]


def find_lamps(head: np.ndarray) -> list[Lamp]:
    """Find saturated bright spots that sit on a dark housing."""
    if head.shape[0] < MIN_HEAD_HEIGHT_PX or head.shape[1] < 4:
        return []
    # Enlarging small heads lets one set of sizes work at all distances.
    scale = max(1.0, 160 / head.shape[0])
    picture = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hue, saturation, brightness = cv2.split(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV))
    lit = (saturation >= MIN_SATURATION) & (brightness >= MIN_BRIGHTNESS)
    height = picture.shape[0]

    lamps = []
    for colour, ranges in HUE_RANGES.items():
        mask = lit & np.any([(hue >= low) & (hue <= high) for low, high in ranges], axis=0)
        # LED lamps show a dotted pattern up close. Closing joins the dots into one lamp.
        width = max(3, height // 30) | 1
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((width, width)))
        count, labels, stats, centres = cv2.connectedComponentsWithStats(closed)
        for i in range(1, count):
            _, _, w, h, area = stats[i]
            size = max(w, h)
            round_enough = min(w, h) >= 0.4 * size and area >= 0.4 * w * h
            if not (0.02 * height <= size <= 0.3 * height and round_enough):
                continue
            if _surrounding_brightness(brightness, labels == i, size) < 0.6 * np.percentile(
                brightness[labels == i], 75
            ):
                lamps.append(Lamp(colour, *(float(v) / scale for v in (*centres[i], size))))
    return lamps


def _surrounding_brightness(brightness: np.ndarray, lamp: np.ndarray, size: int) -> float:
    """Median brightness of a thin ring around a lamp.

    The ring skips the glow next to the lamp and stays close enough to remain on the housing, which
    is less than twice as wide as the lamp.
    """

    def grow(share: float) -> np.ndarray:
        reach = max(1, round(size * share))
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
        return cv2.dilate(lamp.astype(np.uint8), shape)

    ring = brightness[(grow(0.4) == 1) & (grow(0.15) == 0)]
    return float(np.median(ring)) if ring.size else 255.0


def _is_double(lamps: list[Lamp]) -> bool:
    """Accept Double Yellow only for two similar lamps, one above the other and well apart.

    Anything else is read as Yellow, the more restrictive of the two.
    """
    if len(lamps) != 2:
        return False
    a, b = lamps
    larger, smaller = max(a.size, b.size), min(a.size, b.size)
    apart = abs(a.y - b.y)
    return smaller >= 0.5 * larger and apart >= 1.5 * larger and abs(a.x - b.x) <= 0.35 * apart


class SignalMonitor:
    """Turn readings of successive frames into the aspect to announce.

    * Red applies at once.
    * Any other aspect needs `agreement` readings in a row. If they differ, the most restrictive
      one counts.
    * When a signal is expected, anything short of that is RED, including a single unreadable frame.
      This follows the specification literally and may sound too often. Measure it before adding
      any tolerance.
    """

    def __init__(self, agreement: int = 3):
        self._readings: deque[Aspect | None] = deque(maxlen=agreement)

    def update(self, readings: list[Aspect | None], expected: bool) -> Aspect | None:
        """Add one frame and return the aspect to announce, or None for no signal.

        `readings` holds one entry per signal head in view that may apply to this track. Which one
        does is not known, so an unreadable head makes the whole frame unreadable.
        """
        clear = [r for r in readings if r is not None]
        if Aspect.RED in clear:
            frame = Aspect.RED
        elif not readings or len(clear) < len(readings):
            frame = None
        else:
            frame = min(clear)
        self._readings.append(frame)

        if frame is Aspect.RED:
            return Aspect.RED
        confirmed = len(self._readings) == self._readings.maxlen and None not in self._readings
        if confirmed:
            return min(self._readings)
        return Aspect.RED if expected else None
