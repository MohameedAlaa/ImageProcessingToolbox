# ============================================================
# PIXELLAB TESTS: MORPHOLOGICAL DILATION & EROSION SUITE
# SEARCH TAG: PX:TEST:MORPHOLOGY
# PURPOSE: Verify 9x9 SE construction, T=50 binary pipeline, expand/shrink invariants & guards.
# ============================================================
"""Unit tests for Morphological Dilation, Erosion, and Structuring Elements."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.morphology import dilation, erosion, structuring_element


def test_default_structuring_element_matches_cpp_9x9_ones() -> None:
    se = structuring_element.build_structuring_element()
    assert se.shape == (9, 9)
    assert se.dtype == np.uint8
    assert np.all(se == 1)
    assert int(se.sum()) == 81


@pytest.mark.parametrize(
    ("shape", "cv_shape"),
    [
        ("rect", cv2.MORPH_RECT),
        ("ellipse", cv2.MORPH_ELLIPSE),
        ("cross", cv2.MORPH_CROSS),
    ],
)
def test_structuring_element_shapes_and_dimensions(shape: str, cv_shape: int) -> None:
    se = structuring_element.build_structuring_element(width=7, height=5, shape=shape)
    expected = cv2.getStructuringElement(cv_shape, (7, 5))
    assert se.shape == (5, 7)
    assert se.dtype == np.uint8
    assert np.array_equal(se, expected)


def test_dilation_matches_cpp_binary_pipeline_and_expands_objects() -> None:
    # Bright 20x20 square with a 1-pixel threshold boundary test & gap
    gray = np.zeros((64, 64), dtype=np.uint8)
    gray[22:42, 22:42] = 120
    gray[5:10, 5:10] = 50  # equal to threshold 50 -> binary 0
    snap = gray.copy()

    details = dilation.apply_detailed(gray, threshold=50)  # legacy demo preset T=50
    _, expected_bin = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
    expected_out = cv2.dilate(expected_bin, np.ones((9, 9), dtype=np.uint8))

    out = details["output_image"]
    binary = details["binary_image"]
    assert isinstance(out, np.ndarray) and isinstance(binary, np.ndarray)
    assert np.array_equal(binary, expected_bin)
    assert np.array_equal(out, expected_out)
    assert set(np.unique(out)).issubset({0, 255})
    assert np.array_equal(gray, snap)

    # Strict > 50 excluded 50-intensity block from binary foreground
    assert np.all(binary[5:10, 5:10] == 0)
    # 9x9 SE radius is 4 px: 20x20 object grows to 28x28
    assert details["foreground_before"] == 400
    assert details["foreground_after"] == 28 * 28


def test_erosion_matches_cpp_binary_pipeline_and_shrinks_and_removes_specks() -> None:
    assert structuring_element.DEFAULT_THRESHOLD == 128
    assert structuring_element.LEGACY_DEMO_THRESHOLD == 50

    gray = np.zeros((80, 80), dtype=np.uint8)
    gray[20:50, 20:50] = 180  # 30x30 square -> shrinks by 4 px on all sides -> 22x22
    gray[5:10, 5:10] = 200  # 5x5 small speck (< 9x9) -> completely eroded away
    snap = gray.copy()

    details = erosion.apply_detailed(gray)
    _, expected_bin = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
    expected_out = cv2.erode(expected_bin, np.ones((9, 9), dtype=np.uint8))

    out = details["output_image"]
    binary = details["binary_image"]
    assert isinstance(out, np.ndarray) and isinstance(binary, np.ndarray)
    assert np.array_equal(binary, expected_bin)
    assert np.array_equal(out, expected_out)
    assert set(np.unique(out)).issubset({0, 255})
    assert np.array_equal(gray, snap)

    # Small 5x5 speck gone; 30x30 object becomes 22x22
    assert np.all(out[2:14, 2:14] == 0)
    assert details["foreground_before"] == 30 * 30 + 5 * 5
    assert details["foreground_after"] == 22 * 22


def test_dilation_fills_narrow_gap_and_rgb_auto_converts_to_binary_grayscale() -> None:
    bgr = np.zeros((60, 60, 3), dtype=np.uint8)
    bgr[20:40, 15:26] = (40, 160, 220)
    bgr[20:40, 32:43] = (40, 160, 220)  # 6 px gap (< 9 px SE width)

    dilated = dilation.apply(bgr)
    assert dilated.ndim == 2
    assert np.all(dilated[25:35, 26:32] == 255)

    # Threshold sensitivity: raising threshold past luminance drops foreground
    empty_out = dilation.apply(bgr, threshold=230)
    assert np.all(empty_out == 0)


def test_extended_grayscale_morphology_mode_and_invalid_inputs() -> None:
    grad = np.tile(np.arange(0, 64, dtype=np.uint8), (32, 1))
    d_gray = dilation.apply(grad, kernel_width=5, kernel_height=5, mode="grayscale")
    e_gray = erosion.apply(grad, kernel_width=5, kernel_height=5, mode="grayscale")
    assert not set(np.unique(d_gray)).issubset({0, 255})
    assert np.all(d_gray >= e_gray)

    with pytest.raises(ValueError):
        dilation.apply(grad, threshold=300)
    with pytest.raises(ValueError):
        erosion.apply(grad, kernel_width=0)
    with pytest.raises(ValueError):
        structuring_element.build_structuring_element(shape="diamond")
    with pytest.raises(TypeError):
        dilation.apply(None)  # type: ignore[arg-type]
