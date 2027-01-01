"""Draw artificial people on real frames, to test distances that cannot be filmed.

The figure is a simple drawing, not a picture of anyone. Results obtained with it compare methods
with each other. They do not predict performance on real people.
"""

import cv2
import numpy as np

from railvision.types import Box

PERSON_HEIGHT_M = 1.7


def draw_person(image: np.ndarray, column: float, row: float, height_px: float) -> Box:
    """Draw a standing figure with its feet at (column, row). Changes the image in place."""
    figure, mask = _figure()
    scale = height_px / figure.shape[0]
    size = (max(1, round(figure.shape[1] * scale)), max(1, round(height_px)))
    figure = cv2.resize(figure, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)[..., None] / 255
    left, top = round(column - size[0] / 2), round(row - size[1])
    bottom, right = top + size[1], left + size[0]
    if left < 0 or top < 0 or right > image.shape[1] or bottom > image.shape[0]:
        raise ValueError("The figure does not fit in the image")
    area = image[top:bottom, left:right]
    area[:] = np.round(figure * alpha + area * (1 - alpha)).astype(np.uint8)
    return (left, top, right, bottom)


def _figure() -> tuple[np.ndarray, np.ndarray]:
    """Return a 170 x 60 figure, one pixel per centimetre, and its mask."""
    parts = [
        # shape, colour (BGR), geometry
        ("leg", (60, 45, 40), [(22, 92), (29, 92), (26, 166), (15, 166)]),
        ("leg", (52, 40, 36), [(30, 92), (39, 92), (44, 166), (34, 166)]),
        ("arm", (70, 60, 120), [(14, 36), (20, 34), (16, 88), (9, 86)]),
        ("arm", (60, 50, 105), [(40, 34), (46, 36), (52, 84), (45, 88)]),
        ("body", (75, 65, 135), [(17, 32), (43, 32), (41, 96), (20, 96)]),
        ("neck", (120, 145, 185), [(26, 24), (34, 24), (34, 34), (26, 34)]),
    ]
    figure = np.zeros((170, 60, 3), np.uint8)
    mask = np.zeros((170, 60), np.uint8)
    for _, colour, points in parts:
        cv2.fillPoly(figure, [np.array(points)], colour)
        cv2.fillPoly(mask, [np.array(points)], 255)
    for canvas, skin, hair in ((figure, (130, 155, 200), (30, 30, 35)), (mask, 255, 255)):
        cv2.ellipse(canvas, (30, 15), (8, 11), 0, 0, 360, skin, -1)
        cv2.ellipse(canvas, (30, 9), (9, 8), 0, 180, 360, hair, -1)
        cv2.ellipse(canvas, (20, 166), (8, 4), 0, 0, 360, hair, -1)
        cv2.ellipse(canvas, (40, 166), (8, 4), 0, 0, 360, hair, -1)
    return figure, mask


def draw_signal_head(
    lamps: dict[int, str], height_px: int, sky: int = 190, glow: float = 1.0, seed: int = 0
) -> np.ndarray:
    """Draw a four-lamp signal head filling most of a picture `height_px` tall.

    `lamps` maps positions, 0 at the top, to "red", "yellow" or "green". `glow` below 1 dims the lit
    lamps. The picture is blurred and given noise after it is reduced to its final size.
    """
    colours = {"red": (40, 40, 250), "yellow": (30, 175, 255), "green": (170, 250, 40)}
    large = np.full((400, 160, 3), sky, np.uint8)
    cv2.rectangle(large, (35, 15), (125, 385), (32, 32, 32), -1)
    for position in range(4):
        centre = (80, 62 + 92 * position)
        cv2.circle(large, centre, 34, (20, 20, 20), -1)
        if position in lamps:
            colour = tuple(int(c * glow) for c in colours[lamps[position]])
            cv2.circle(large, centre, 27, colour, -1)
    small = cv2.resize(large, (round(height_px * 0.4), height_px), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0.6).astype(np.float32)
    small += np.random.default_rng(seed).normal(0, 6, small.shape)
    return np.clip(small, 0, 255).astype(np.uint8)
