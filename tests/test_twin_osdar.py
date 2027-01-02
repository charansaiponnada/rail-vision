"""Tests for reading OSDaR23 sensor files.

The label file is real. The point, position and picture files are written here to match the
published descriptions, because no real ones are available yet.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import raillabel
from raillabel.format import Cuboid

from railvision.camera import CameraModel
from railvision.twin.osdar_scans import (
    POSE_FOLDER,
    colour_points,
    load_scans,
    own_rails,
    read_pcd,
    read_poses,
)

LABELS = Path(__file__).parent / "data" / "1_calibration_1.1_labels.json"
COLUMNS = "frame_idx,timestamp,latitude,longitude,height,roll,pitch,azimuth"


def write_pcd(path: Path, points: np.ndarray, kind: str = "ascii") -> None:
    rows = np.column_stack([points, np.full(len(points), 7.0)]).astype("<f4")
    header = (
        "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(points)}\nDATA {kind}\n"
    )
    text = "\n".join(" ".join(map(str, row)) for row in rows).encode()
    path.write_bytes(header.encode() + (text if kind == "ascii" else rows.tobytes()))


def write_pose(folder: Path, frame: int, *values: float) -> None:
    folder.mkdir(exist_ok=True)
    row = ",".join(map(str, (frame, 0.0, *values)))
    (folder / f"{frame:03d}_0.csv").write_text(f"{COLUMNS}\n{row}\n")


@pytest.mark.parametrize("kind", ["ascii", "binary"])
def test_reads_points(tmp_path, kind):
    write_pcd(tmp_path / "a.pcd", np.array([[1, 2, 3], [4, 5, 6]]), kind)
    cloud = read_pcd(tmp_path / "a.pcd")
    assert cloud["y"].tolist() == [2, 5] and cloud["intensity"].tolist() == [7, 7]


def test_rejects_compressed_points(tmp_path):
    write_pcd(tmp_path / "a.pcd", np.zeros((1, 3)), "binary_compressed")
    with pytest.raises(ValueError, match="not supported"):
        read_pcd(tmp_path / "a.pcd")


def test_poses_follow_the_heading(tmp_path):
    # Facing east, then 0.001 degrees further east with the nose turned to the south and up.
    write_pose(tmp_path, 0, 53.5, 10.0, 20.0, 0, 0, 90)
    write_pose(tmp_path, 1, 53.5, 10.001, 21.0, 0, 10, 180)
    poses = read_poses(tmp_path)
    assert poses[0] == pytest.approx(np.eye(4))
    # One degree of longitude at 53.5 degrees north is 66.35 km on the WGS84 ellipsoid.
    assert poses[1][:3, 3] == pytest.approx([66.35, 0, 1], abs=0.05)
    forward = poses[1][:3, 0]
    assert forward == pytest.approx([0, -np.cos(np.radians(10)), np.sin(np.radians(10))], abs=1e-9)


def test_positive_roll_lowers_the_right_side(tmp_path):
    write_pose(tmp_path, 0, 53.5, 10.0, 20.0, 0, 0, 90)
    write_pose(tmp_path, 1, 53.5, 10.0, 20.0, 5, 0, 90)
    left = read_poses(tmp_path)[1][:3, 1]
    assert left[2] == pytest.approx(np.sin(np.radians(5)))


def test_points_take_the_picture_colour_or_grey():
    camera = raillabel.load(LABELS).sensors["rgb_center"]
    model = CameraModel.from_osdar(camera)
    picture = np.zeros((1600, 2464, 3), np.uint8)
    picture[:, :1257] = (0, 0, 255)  # red on the left, in OpenCV's blue, green, red order
    picture[:, 1257:] = (255, 0, 0)
    ahead = model.position + [[50, 3, 0], [50, -3, 0], [-50, 0, 0]]
    colours = colour_points(ahead, np.array([1.0, 1.0, 1.0]), picture, camera)
    assert colours.tolist() == [[1, 0, 0], [0, 0, 1], [1, 1, 1]]


def test_loads_scans_without_labelled_people(tmp_path):
    scene = raillabel.load(LABELS)
    shutil.copy(LABELS, tmp_path / LABELS.name)
    for folder in ("lidar", "rgb_center"):
        (tmp_path / folder).mkdir()
    for frame_id, frame in scene.frames.items():
        person = next(
            a.pos
            for a in frame.annotations.values()
            if isinstance(a, Cuboid) and scene.objects[a.object_id].type == "person"
        )
        points = np.array([[person.x, person.y, person.z], [20, 0, 0], [500, 0, 0]])
        write_pcd(tmp_path / "lidar" / f"{frame_id:03d}_0.0.pcd", points)
        picture = np.zeros((1600, 2464, 3), np.uint8)
        cv2.imwrite(str(tmp_path / "rgb_center" / f"{frame_id:03d}_0.0.png"), picture)
        write_pose(tmp_path / POSE_FOLDER, frame_id, 53.5, 10.0, 20.0, 0, 0, 90)
    scans = list(load_scans(tmp_path, "rgb_center", max_range_m=200))
    assert len(scans) == 10
    assert all(scan.points.tolist() == [[20, 0, 0]] for scan in scans)


def test_own_rails_from_real_labels_are_one_gauge_apart():
    left, right = own_rails(LABELS)
    spacing = np.interp(30, left[:, 0], left[:, 1]) - np.interp(30, right[:, 0], right[:, 1])
    # Hamburg runs on 1.435 m track. Depending on the edge labelled, up to two rail heads are added.
    assert 1.43 < spacing < 1.6
