import numpy as np
import pytest

from railvision.detector import RawDetection, as_obstacles, decode, prepare

ROWS = 80 * 80 + 40 * 40 + 20 * 20


def output_with(row, class_number, score=0.9):
    """Model output that is empty except for one object of 2 x 2 cells centred on a cell corner."""
    output = np.full((ROWS, 85), 0.0, dtype=np.float32)
    output[row, :4] = [0, 0, np.log(2), np.log(2)]
    output[row, 4] = 1
    output[row, 5 + class_number] = score
    return output


def test_box_is_mapped_back_to_image_pixels():
    # Row 162 of the 80-wide, stride 8 grid is cell (2, 2): centre (16, 16), size 16.
    # The image was halved to fit, so the box is (8..24) * 2.
    (result,) = decode(output_with(162, 0), scale=0.5, min_confidence=0.25, nms_iou=0.45)
    assert result.box == pytest.approx((16, 16, 48, 48), abs=1e-3)
    assert result.confidence == pytest.approx(0.9)


def test_duplicates_are_merged_but_different_classes_are_kept():
    output = np.maximum(output_with(162, 0), output_with(162 + 1, 0, 0.8))
    output[163, 0] = -1  # shift the second box onto the first
    assert len(decode(output, 1, 0.25, 0.45)) == 1
    output[163, 5:] = 0
    output[163, 5 + 2] = 0.8
    assert len(decode(output, 1, 0.25, 0.45)) == 2


def test_nothing_above_threshold():
    assert decode(output_with(0, 0, 0.1), 1, 0.25, 0.45) == []


def test_thermal_image_is_accepted():
    tensor, scale = prepare(np.zeros((480, 640), np.uint8))
    assert tensor.shape == (1, 3, 640, 640) and scale == 1


def test_trains_and_birds_are_not_obstacles():
    raw = [RawDetection(c, (0, 0, 1, 1), 0.9) for c in (0, 6, 14, 19)]
    assert [d.group for d in as_obstacles(raw, 1)] == ["person", "animal"]
