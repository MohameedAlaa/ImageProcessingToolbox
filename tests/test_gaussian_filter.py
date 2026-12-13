# ============================================================
# PIXELLAB TESTS: GAUSSIAN SMOOTHING FILTER SUITE (LAB 12)
# SEARCH TAG: PX:TEST:GAUSSIAN_FILTER
# PURPOSE: Verify 3x3 / 16 Gaussian weights, impulse distribution, symmetry, RGB/Gray & guards.
# ============================================================
"""Unit tests for the 3x3 Gaussian smoothing filter (Lab 12)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.smoothing import gaussian_filter


def test_gaussian_kernel_weights_and_normalization() -> None:
    expected = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
    assert gaussian_filter.DIVISOR == 16
    assert gaussian_filter.RAW_KERNEL.shape == (3, 3)
    assert np.array_equal(gaussian_filter.RAW_KERNEL, expected)
    assert int(np.sum(gaussian_filter.RAW_KERNEL)) == 16
    assert np.isclose(np.sum(gaussian_filter.KERNEL), 1.0)
    assert np.all(gaussian_filter.RAW_KERNEL >= 0)
    assert np.array_equal(gaussian_filter.RAW_KERNEL, gaussian_filter.RAW_KERNEL[::-1, ::-1])


def test_gaussian_preserves_constant_image() -> None:
    const = np.full((32, 32), 140, dtype=np.uint8)
    out = gaussian_filter.apply(const)
    assert out.shape == const.shape
    assert out.dtype == np.uint8
    assert np.all(out == 140)


def test_gaussian_impulse_response_matches_normalized_weights() -> None:
    impulse = np.zeros((15, 15), dtype=np.uint8)
    impulse[7, 7] = 240  # 240 / 16 = 15 (exact integer multiples)
    out = gaussian_filter.apply(impulse)
    patch = out[6:9, 6:9]
    expected_patch = np.array(
        [
            [15, 30, 15],
            [30, 60, 30],
            [15, 30, 15],
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(patch, expected_patch)
    assert np.sum(out) == np.sum(expected_patch)


def test_gaussian_matches_reference_filter2d_on_gray_and_bgr() -> None:
    rng = np.random.default_rng(12)
    gray = rng.integers(0, 256, size=(40, 50), dtype=np.uint8)
    snap_g = gray.copy()
    out_g = gaussian_filter.apply(gray)
    ref_g = cv2.filter2D(gray, -1, gaussian_filter.KERNEL)
    assert np.array_equal(out_g, ref_g)
    assert np.array_equal(gray, snap_g)

    bgr = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    snap_c = bgr.copy()
    out_c = gaussian_filter.apply(bgr)
    ref_c = cv2.filter2D(bgr, -1, gaussian_filter.KERNEL)
    assert out_c.shape == bgr.shape
    assert np.array_equal(out_c, ref_c)
    assert np.array_equal(bgr, snap_c)


def test_gaussian_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError):
        gaussian_filter.apply(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gaussian_filter.apply(np.array([], dtype=np.uint8))
