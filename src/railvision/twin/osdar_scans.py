"""Read the lidar, position and image files of one unpacked OSDaR23 sequence.

**Not yet run on a real sequence.** The point and position file layouts come from two public
readers of the dataset (see docs/phase-7.md), and the angles follow the NovAtel convention. Tests
use small files written to match. Two things need checking on real data: whether the receiver's
axes line up with the vehicle's, and where its antenna sits. Errors there would show as doubled
rails and a large held-out error.
"""

import csv
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import raillabel
from raillabel.format import Camera, Cuboid, Frame, Poly3d, Scene

from railvision.camera import CameraModel
from railvision.osdar import GROUP_OF_CLASS, UNCOUNTED_CLASSES
from railvision.twin.scan import Scan

POSE_FOLDER = "novatel_oem7_inspva"
# Merging moving things leaves a smear along their path. Trains are kept, parked or not.
MOVING_CLASSES = set(GROUP_OF_CLASS) | UNCOUNTED_CLASSES
BOX_MARGIN_M = 0.2
EARTH_RADIUS_M = 6_378_137.0
EARTH_FLATTENING = 1 / 298.257223563

_PCD_TYPES = {"F": "f", "U": "u", "I": "i"}


def read_pcd(path: Path) -> dict[str, np.ndarray]:
    """Return the named columns of a PCD file, ASCII or uncompressed binary."""
    header: dict[str, list[str]] = {}
    with open(path, "rb") as file:
        while "DATA" not in header:
            line = file.readline()
            if not line:
                raise ValueError(f"{path} ends before its DATA line")
            name, *values = line.decode("ascii").split() or ["#"]
            header[name] = values
        if any(count != "1" for count in header.get("COUNT", [])):
            raise ValueError(f"{path} has fields with several values, which is not supported")
        kind = header["DATA"][0]
        if kind == "ascii":
            table = np.loadtxt(file, ndmin=2)
            return dict(zip(header["FIELDS"], table.T, strict=True))
        if kind == "binary":
            sizes = zip(header["TYPE"], header["SIZE"])
            formats = [f"<{_PCD_TYPES[kind]}{size}" for kind, size in sizes]
            table = np.frombuffer(file.read(), list(zip(header["FIELDS"], formats)))
            return {name: table[name] for name in header["FIELDS"]}
    raise ValueError(f"{path} stores its points as '{kind}', which is not supported")


def read_poses(folder: Path) -> dict[int, np.ndarray]:
    """Return the vehicle pose of each frame, relative to the first frame in the folder."""
    absolute = {}
    for path in sorted(folder.glob("*.csv")):
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                values = {name.strip(): float(value) for name, value in row.items()}
                absolute[int(values["frame_idx"])] = values
    if not absolute:
        raise ValueError(f"No position files in {folder}")
    origin = absolute[min(absolute)]
    to_map = np.linalg.inv(_pose(origin, origin))
    return {frame: to_map @ _pose(values, origin) for frame, values in sorted(absolute.items())}


def load_scans(sequence: Path, camera: str, max_range_m: float) -> Iterator[Scan]:
    """Yield the scans of a sequence, coloured from one camera.

    Points outside the picture get a grey from the lidar intensity. People, vehicles and animals are
    removed using their labelled boxes, so unlabelled ones stay in.
    """
    (labels,) = sequence.glob("*_labels.json")
    scene = raillabel.load(labels)
    poses = read_poses(sequence / POSE_FOLDER)
    # The merged cloud does not say where each lidar sits. They share the front of the train with
    # the cameras, which is close enough to decide which side of a surface was seen.
    sensor = CameraModel.from_osdar(scene.sensors[camera]).position
    for frame_id, frame in sorted(scene.frames.items()):
        if frame_id not in poses:
            raise ValueError(f"No position for frame {frame_id} in {sequence / POSE_FOLDER}")
        cloud = read_pcd(_frame_file(sequence / "lidar", frame_id, "pcd"))
        points = np.stack([cloud[axis] for axis in "xyz"], axis=1).astype(float)
        keep = np.isfinite(points).all(axis=1)
        keep &= np.hypot(points[:, 0], points[:, 1]) <= max_range_m
        for box in _moving_boxes(scene, frame):
            keep &= ~_inside(points, box)
        points, intensity = points[keep], cloud["intensity"][keep]
        picture = cv2.imread(str(_frame_file(sequence / camera, frame_id, "png")))
        if picture is None:
            raise ValueError(f"Cannot read the {camera} picture of frame {frame_id}")
        colours = colour_points(points, intensity, picture, scene.sensors[camera])
        yield Scan(points, colours, poses[frame_id], sensor)


def own_rails(labels: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the left and right rail of the train's own track in the first labelled frame."""
    scene = raillabel.load(labels)
    frame = scene.frames[min(scene.frames)]
    rails = {
        a.attributes["railSide"]: np.array([[p.x, p.y, p.z] for p in a.points])
        for a in frame.annotations.values()
        if isinstance(a, Poly3d)
        and scene.objects[a.object_id].type == "track"
        and int(a.attributes["trackID"]) == 0
    }
    return rails["leftRail"], rails["rightRail"]


def colour_points(
    points: np.ndarray, intensity: np.ndarray, picture: np.ndarray, camera: Camera
) -> np.ndarray:
    """Take each point's colour from the picture, or from intensity where the camera cannot see it.

    The camera and lidars sit apart, so a point just behind an edge can pick up the colour of the
    object in front of it.
    """
    # Intensity has no agreed unit. The brightest 2% are mostly signs and would darken the rest.
    grey = np.clip(intensity / max(np.percentile(intensity, 98), 1e-6), 0, 1)
    colours = np.repeat(grey[:, None], 3, axis=1).astype(float)

    matrix = np.array(camera.intrinsics.camera_matrix, float).reshape(3, 4)[:, :3]
    straight = cv2.undistort(picture, matrix, np.array(camera.intrinsics.distortion, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels, depth = CameraModel.from_osdar(camera).project(points)
    height, width = picture.shape[:2]
    seen = (depth > 0.5) & (pixels > -0.5).all(axis=1)
    seen &= (pixels < [width - 0.5, height - 0.5]).all(axis=1)
    column, row = np.round(pixels[seen]).astype(int).T
    colours[seen] = straight[row, column, ::-1] / 255
    return colours


def _pose(row: dict[str, float], origin: dict[str, float]) -> np.ndarray:
    """Return vehicle axes to local east, north, up.

    NovAtel angles are in degrees: azimuth clockwise from north, pitch positive nose up, roll
    positive right side down.
    """
    latitude = math.radians(origin["latitude"])
    eccentricity = EARTH_FLATTENING * (2 - EARTH_FLATTENING)
    bend = 1 - eccentricity * math.sin(latitude) ** 2
    north_radius = EARTH_RADIUS_M * (1 - eccentricity) / bend**1.5
    east_radius = EARTH_RADIUS_M / math.sqrt(bend) * math.cos(latitude)

    yaw, pitch, roll = (math.radians(v) for v in (90 - row["azimuth"], row["pitch"], row["roll"]))
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    turn = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    tilt = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    lean = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    pose = np.eye(4)
    pose[:3, :3] = turn @ tilt @ lean
    pose[:3, 3] = [
        math.radians(row["longitude"] - origin["longitude"]) * east_radius,
        math.radians(row["latitude"] - origin["latitude"]) * north_radius,
        row["height"] - origin["height"],
    ]
    return pose


def _moving_boxes(scene: Scene, frame: Frame) -> list[Cuboid]:
    return [
        a
        for a in frame.annotations.values()
        if isinstance(a, Cuboid) and scene.objects[a.object_id].type in MOVING_CLASSES
    ]


def _inside(points: np.ndarray, box: Cuboid) -> np.ndarray:
    """Tell which points lie in a labelled box. Boxes are taken to stand upright."""
    q = box.quat
    heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    forward = np.array([math.cos(heading), math.sin(heading)])
    offset = points - [box.pos.x, box.pos.y, box.pos.z]
    along = offset[:, :2] @ forward
    across = offset[:, :2] @ [-forward[1], forward[0]]
    half = np.array([box.size.x, box.size.y, box.size.z]) / 2 + BOX_MARGIN_M
    return (np.abs(np.stack([along, across, offset[:, 2]], axis=1)) <= half).all(axis=1)


def _frame_file(folder: Path, frame_id: int, suffix: str) -> Path:
    """Find a file such as 012_1631441453.299504000.pcd by its frame number."""
    matches = list(folder.glob(f"{frame_id:03d}_*.{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"Found {len(matches)} {suffix} files for frame {frame_id} in {folder}")
    return matches[0]
