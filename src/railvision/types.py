"""Data types shared by the detector, the label loader and the scorer."""

from dataclasses import dataclass

# (left, top, right, bottom) in pixels, origin at the top left of the image.
Box = tuple[float, float, float, float]

OBSTACLE_GROUPS = ("person", "two_wheeler", "vehicle", "animal")


@dataclass(frozen=True)
class GroundTruth:
    """One labelled obstacle in one frame.

    `distance_m` is None when the object has no lidar label in that frame, which is common for
    distant objects. `occlusion` is the label's own text, for example "0-25 %".
    """

    frame: int
    object_id: str
    group: str
    box: Box
    distance_m: float | None = None
    occlusion: str | None = None


@dataclass(frozen=True)
class Detection:
    """One detected obstacle in one frame.

    `track_id` links detections of the same object across frames. It is None before tracking.
    """

    frame: int
    group: str
    box: Box
    confidence: float
    track_id: int | None = None


def iou(a: Box, b: Box) -> float:
    """Return intersection over union of two boxes, 0 when they do not overlap."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)
