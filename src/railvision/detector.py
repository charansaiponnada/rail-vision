"""Obstacle and signal-head detection with a pretrained YOLOX model.

YOLOX-s (Apache-2.0) was trained on COCO, which has ordinary colour photographs. It has never seen
thermal images or Indian railway scenes, so results there are a baseline to improve on.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from railvision.types import Box, Detection

INPUT_SIZE = 640
STRIDES = (8, 16, 32)

# COCO class number to obstacle group. Birds (14) are left out because they are not an obstacle,
# and trains (6) because a train on the next track is normal.
GROUP_OF_COCO_CLASS = {
    0: "person",
    1: "two_wheeler",
    3: "two_wheeler",
    2: "vehicle",
    5: "vehicle",
    7: "vehicle",
    **{number: "animal" for number in range(15, 24)},
}
TRAFFIC_LIGHT = 9


@dataclass(frozen=True)
class RawDetection:
    """A model output before it is mapped to an obstacle group."""

    coco_class: int
    box: Box
    confidence: float


class Detector:
    """Runs YOLOX on one image at a time, on the CPU."""

    def __init__(self, model_path: Path, min_confidence: float = 0.25, nms_iou: float = 0.45):
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Run scripts/download.py first.")
        self._session = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._min_confidence = min_confidence
        self._nms_iou = nms_iou

    def run(self, image: np.ndarray) -> list[RawDetection]:
        """Detect objects of every COCO class. `image` is BGR or single-channel, 8 bits."""
        tensor, scale = prepare(image)
        output = self._session.run(None, {self._input: tensor})[0][0]
        return decode(output, scale, self._min_confidence, self._nms_iou)


def as_obstacles(raw: list[RawDetection], frame: int) -> list[Detection]:
    """Keep the classes that count as obstacles."""
    return [
        Detection(frame, GROUP_OF_COCO_CLASS[r.coco_class], r.box, r.confidence)
        for r in raw
        if r.coco_class in GROUP_OF_COCO_CLASS
    ]


def prepare(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit the image into the square model input, padded at the right and bottom.

    Returns the tensor and the scale that was applied, needed to map boxes back.
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / height, INPUT_SIZE / width)
    size = (round(width * scale), round(height * scale))
    # Area averaging keeps small distant objects that bilinear sampling can skip over.
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[: size[1], : size[0]] = cv2.resize(image, size, interpolation=method)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), scale


def decode(
    output: np.ndarray, scale: float, min_confidence: float, nms_iou: float
) -> list[RawDetection]:
    """Turn raw YOLOX output into boxes in original image pixels.

    Each row holds centre offset, log size, objectness and one score per class, relative to a cell
    of one of three grids.
    """
    cells, strides = _grid()
    confidence = output[:, 4:5] * output[:, 5:]
    classes = confidence.argmax(axis=1)
    best = confidence[np.arange(len(output)), classes]
    keep = best >= min_confidence
    if not keep.any():
        return []

    centre = (output[keep, :2] + cells[keep]) * strides[keep]
    size = np.exp(output[keep, 2:4]) * strides[keep]
    corner = (centre - size / 2) / scale
    size = size / scale
    classes, best = classes[keep], best[keep]

    boxes = np.hstack([corner, size])
    chosen = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), best.tolist(), classes.tolist(), min_confidence, nms_iou
    )
    return [
        RawDetection(
            int(classes[i]),
            (
                float(boxes[i, 0]),
                float(boxes[i, 1]),
                float(boxes[i, 0] + boxes[i, 2]),
                float(boxes[i, 1] + boxes[i, 3]),
            ),
            float(best[i]),
        )
        for i in np.array(chosen).flatten()
    ]


def _grid() -> tuple[np.ndarray, np.ndarray]:
    cells, strides = [], []
    for stride in STRIDES:
        count = INPUT_SIZE // stride
        ys, xs = np.mgrid[:count, :count]
        cells.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
        strides.append(np.full((count * count, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)
