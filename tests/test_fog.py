import numpy as np
import pytest

from railvision.fog import add_fog, ground_depth, set_depth, transmission


def test_contrast_is_five_percent_at_the_visibility_distance():
    assert transmission(300, 300) == pytest.approx(0.05)
    assert transmission(0, 300) == 1


def test_contrast_between_two_objects_shrinks_by_the_transmission():
    image = np.array([[[0, 0, 0], [200, 200, 200]]], np.uint8)
    foggy = add_fog(image, np.full((1, 2), 50.0), 100).astype(float)
    assert foggy[0, 1, 0] - foggy[0, 0, 0] == pytest.approx(200 * 0.05**0.5, abs=1)


def test_ground_depth_follows_camera_height():
    # 1000 px focal length, 3 m high, 100 rows below the horizon: 30 m.
    depth = ground_depth((300, 4), 100, 1000, 3)
    assert depth[200, 0] == pytest.approx(30)
    assert depth[50, 0] == 1000
    set_depth(depth, (1, 10, 3, 20), 42)
    assert depth[15, 1] == 42 and depth[15, 0] == 1000
