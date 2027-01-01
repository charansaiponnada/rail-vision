"""Read OSDaR23 label files and split the dataset.

OSDaR23 labels are published under CC0 1.0 and its sensor data under CC BY-SA 3.0 DE, as stated in
the metadata of every label file.
"""

import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import raillabel
from raillabel.format import Bbox, Cuboid, Poly2d, Scene

from railvision.types import Box, GroundTruth

GROUP_OF_CLASS = {
    "person": "person",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "road_vehicle": "vehicle",
    "animal": "animal",
}

# These labels cover several objects with one outline, so they cannot be scored one by one.
# Detections inside them are neither hits nor false alarms.
UNCOUNTED_CLASSES = {"crowd", "group_of_bicycles"}


@dataclass(frozen=True)
class CameraLabels:
    """Everything the scorer needs from one sequence, seen from one camera."""

    sequence: str
    camera: str
    truths: list[GroundTruth]
    ignore_regions: dict[int, list[Box]]
    duration_s: float


def load_labels(path: Path, camera: str) -> CameraLabels:
    """Load obstacle labels for one camera from an OSDaR23 label file.

    Distance is measured in the horizontal plane from the lidar origin to the centre of the
    object's 3D box in the same frame. It is never copied from other frames or estimated.
    """
    scene = raillabel.load(path)
    if camera not in scene.sensors:
        raise ValueError(f"{path} has no camera '{camera}'. Available: {sorted(scene.sensors)}")

    truths: list[GroundTruth] = []
    ignore_regions: dict[int, list[Box]] = {}
    for frame_id, frame in scene.frames.items():
        annotations = list(frame.annotations.values())
        distances = {
            a.object_id: math.hypot(a.pos.x, a.pos.y) for a in annotations if isinstance(a, Cuboid)
        }
        for annotation in annotations:
            if getattr(annotation, "sensor_id", None) != camera:
                continue
            object_class = scene.objects[annotation.object_id].type
            if object_class in UNCOUNTED_CLASSES:
                ignore_regions.setdefault(frame_id, []).append(_outline(annotation))
            elif object_class in GROUP_OF_CLASS and isinstance(annotation, Bbox):
                truths.append(
                    GroundTruth(
                        frame=frame_id,
                        object_id=str(annotation.object_id),
                        group=GROUP_OF_CLASS[object_class],
                        box=_outline(annotation),
                        distance_m=distances.get(annotation.object_id),
                        occlusion=annotation.attributes.get("occlusion"),
                    )
                )
    return CameraLabels(
        sequence=scene.metadata.tagged_file or path.stem,
        camera=camera,
        truths=truths,
        ignore_regions=ignore_regions,
        duration_s=_duration_s(scene),
    )


def sequence_number(name: str) -> int:
    """Return the recording number: "3_fire_site_3.2" gives 3.

    Parts such as 3.1 and 3.2 come from the same recording and show the same scene.
    """
    return int(name.split("_", 1)[0])


def split_by_sequence(
    names: list[str], seed: int = 0, train: float = 0.6, validation: float = 0.2
) -> dict[str, list[str]]:
    """Split sequence names so that no recording appears in two splits.

    The fractions apply to recordings, not frames. Whatever remains becomes the test split.
    """
    recordings = sorted({sequence_number(name) for name in names})
    random.Random(seed).shuffle(recordings)
    train_end = round(len(recordings) * train)
    validation_end = train_end + round(len(recordings) * validation)
    members = {
        "train": set(recordings[:train_end]),
        "validation": set(recordings[train_end:validation_end]),
        "test": set(recordings[validation_end:]),
    }
    return {
        split: sorted(name for name in names if sequence_number(name) in numbers)
        for split, numbers in members.items()
    }


def _outline(annotation: Bbox | Poly2d) -> Box:
    if isinstance(annotation, Bbox):
        # raillabel stores the centre of the box, not its corner.
        half_width, half_height = annotation.size.x / 2, annotation.size.y / 2
        x, y = annotation.pos.x, annotation.pos.y
        return (x - half_width, y - half_height, x + half_width, y + half_height)
    xs = [point.x for point in annotation.points]
    ys = [point.y for point in annotation.points]
    return (min(xs), min(ys), max(xs), max(ys))


def _duration_s(scene: Scene) -> float:
    """Return footage length, counting each frame as one typical frame interval.

    Using the last timestamp minus the first would miss the final frame, and would count any gap
    in the recording as observed time.
    """
    times = sorted(float(f.timestamp) for f in scene.frames.values() if f.timestamp is not None)
    if len(times) < 2:
        return 0.0
    interval = statistics.median(b - a for a, b in zip(times, times[1:]))
    return interval * len(times)
