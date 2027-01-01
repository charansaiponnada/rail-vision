"""Combine detections from several looks at the same scene.

Two extra looks are supported: an enlarged crop around the far end of the track, where obstacles
are only a few pixels tall, and a second camera such as thermal. Everything any look finds is kept,
because a missed obstacle costs more than a false alarm.
"""

from dataclasses import replace

import numpy as np

from railvision.camera import CameraModel, transfer_box
from railvision.detector import Detector, RawDetection
from railvision.track import RailTrack
from railvision.types import iou


def merge(*looks: list[RawDetection], min_iou: float = 0.4) -> list[RawDetection]:
    """Join lists of detections, keeping the most confident of each overlapping same-class group."""
    kept: list[RawDetection] = []
    for candidate in sorted((d for look in looks for d in look), key=lambda d: -d.confidence):
        if not any(
            candidate.coco_class == k.coco_class and iou(candidate.box, k.box) >= min_iou
            for k in kept
        ):
            kept.append(candidate)
    return kept


def far_crop(shape: tuple[int, ...], track: RailTrack, width: int) -> tuple[int, int, int, int]:
    """Return a (left, top, right, bottom) window around the far end of the visible track.

    The far end sits two thirds of the way down, leaving room above for people and signals.
    """
    image_height, image_width = shape[:2]
    width = min(width, image_width)
    height = min(round(width * 0.6), image_height)
    column = (track.left[0] + track.right[0]) / 2
    left = int(np.clip(column - width / 2, 0, image_width - width))
    top = int(np.clip(track.rows[0] - height * 2 / 3, 0, image_height - height))
    return left, top, left + width, top + height


def detect_in_window(
    detector: Detector, image: np.ndarray, window: tuple[int, int, int, int]
) -> list[RawDetection]:
    """Run the detector on part of an image and return boxes in whole-image coordinates.

    Boxes cut off by the edge of the window are dropped. The whole-image look sees them complete.
    """
    left, top, right, bottom = window
    result = []
    for found in detector.run(image[top:bottom, left:right]):
        x0, y0, x1, y1 = found.box
        cut = (
            (x0 < 2 and left > 0)
            or (y0 < 2 and top > 0)
            or (x1 > right - left - 2 and right < image.shape[1])
            or (y1 > bottom - top - 2 and bottom < image.shape[0])
        )
        if not cut:
            result.append(replace(found, box=(x0 + left, y0 + top, x1 + left, y1 + top)))
    return result


def transfer(
    detections: list[RawDetection], source: CameraModel, target: CameraModel
) -> list[RawDetection]:
    """Move detections from one camera to another, for example thermal to RGB.

    Detections that do not touch the ground are dropped, because their distance is unknown.
    """
    moved = ((d, transfer_box(d.box, source, target)) for d in detections)
    return [replace(d, box=box) for d, box in moved if box is not None]
