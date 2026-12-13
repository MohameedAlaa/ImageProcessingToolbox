# ============================================================
# PIXELLAB TESTS: MEDIAN FILTER SUITE
# SEARCH TAG: PX:TEST:MEDIAN_FILTER
# PURPOSE: Verify ksize=7 C++ default, salt-and-pepper suppression, edge preservation & guards.
# ============================================================
"""Unit tests for the Median Filter smoothing operation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.smoothing import median_filter


def test_median_filter_default_matches_academic_manual_lab15() -> None:
    rng = np.random.default_rng(42)
    gray = rng.integers(30, 210, size=(64, 80), dtype=np.uint8)
    snap = gray.copy()

    out = median_filter.apply(gray)
    ref = cv2.medianBlur(gray, 3)

    assert median_filter.DEFAULT_MODE == median_filter.MODE_ACADEMIC_MANUAL
    assert median_filter.DEFAULT_KSIZE == 3
    assert median_filter.LEGACY_OPENCV_KSIZE == 7
    assert out.dtype == np.uint8
    assert out.shape == gray.shape
    # Interior matches 3x3 median and 1px border is preserved
    assert np.array_equal(out[1:-1, 1:-1], ref[1:-1, 1:-1])
    assert np.array_equal(out[0, :], gray[0, :])
    assert np.array_equal(out[-1, :], gray[-1, :])
    assert np.array_equal(out[:, 0], gray[:, 0])
    assert np.array_equal(out[:, -1], gray[:, -1])
    assert np.array_equal(gray, snap)


def test_median_filter_legacy_opencv_k7_matches_reference_cpp() -> None:
    rng = np.random.default_rng(42)
    gray = rng.integers(30, 210, size=(64, 80), dtype=np.uint8)
    out = median_filter.apply(gray, ksize=7, mode=median_filter.MODE_OPENCV)
    expected = cv2.medianBlur(gray, 7)
    assert np.array_equal(out, expected)


def test_median_filter_rgb_defaults_to_academic_grayscale() -> None:
    bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    bgr[10:38, 12:52] = (35, 165, 220)
    bgr_snap = bgr.copy()

    out = median_filter.apply(bgr)
    expected = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 3)

    assert out.ndim == 2
    assert np.array_equal(out[1:-1, 1:-1], expected[1:-1, 1:-1])
    assert np.array_equal(bgr, bgr_snap)


@pytest.mark.parametrize("ksize", [3, 5, 7, 9, 11])
def test_median_filter_supported_kernel_sizes(ksize: int) -> None:
    gray = np.full((50, 50), 100, dtype=np.uint8)
    gray[15:35, 15:35] = 200
    gray[25, 25] = 0  # single salt/pepper impulse

    out = median_filter.apply(gray, ksize=ksize, mode=median_filter.MODE_OPENCV)
    assert np.array_equal(out, cv2.medianBlur(gray, ksize))
    assert out[25, 25] == 200


def test_median_filter_removes_salt_and_pepper_and_preserves_step_edge() -> None:
    img = np.full((60, 60), 40, dtype=np.uint8)
    img[:, 30:] = 200

    # Inject isolated salt (255) & pepper (0) spikes away from edge
    noisy = img.copy()
    noisy[12, 12] = 255
    noisy[18, 8] = 0
    noisy[40, 45] = 0
    noisy[22, 50] = 255

    out = median_filter.apply(noisy, ksize=7)
    assert out[12, 12] == 40
    assert out[18, 8] == 40
    assert out[40, 45] == 200
    assert out[22, 50] == 200
    # Step edge away from 1px boundary stays sharp (no ramp blur)
    assert np.all(out[10:50, 2:27] == 40)
    assert np.all(out[10:50, 33:58] == 200)


def test_median_filter_extended_color_mode_bgr_and_bgra() -> None:
    bgr = np.full((40, 40, 3), 80, dtype=np.uint8)
    bgr[:, 20:] = (20, 140, 230)
    bgr[10, 10] = (255, 255, 255)

    out_bgr = median_filter.apply(bgr, ksize=5, preserve_color=True)
    assert out_bgr.shape == bgr.shape
    assert np.array_equal(out_bgr, cv2.medianBlur(bgr, 5))

    bgra = np.zeros((40, 40, 4), dtype=np.uint8)
    bgra[:, :, :3] = bgr
    bgra[:, :, 3] = 175
    out_bgra = median_filter.apply(bgra, ksize=5, preserve_color=True)
    assert out_bgra.shape == bgra.shape
    assert np.all(out_bgra[:, :, 3] == 175)
    assert np.array_equal(out_bgra[:, :, :3], out_bgr)


@pytest.mark.parametrize("bad_ksize", [0, -3, 1, 2, 4, 6, 8])
def test_median_filter_rejects_invalid_kernel_size(bad_ksize: int) -> None:
    gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        median_filter.apply(gray, ksize=bad_ksize)


@pytest.mark.parametrize("bad_ksize", [True, False, 7.0, "7"])
def test_median_filter_rejects_non_int_kernel_size(bad_ksize: object) -> None:
    gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(TypeError):
        median_filter.apply(gray, ksize=bad_ksize)  # type: ignore[arg-type]


def test_median_filter_rejects_unsupported_dtypes_and_invalid_arrays() -> None:
    with pytest.raises(TypeError):
        median_filter.apply(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        median_filter.apply(np.array([], dtype=np.uint8))

    f64 = np.zeros((32, 32), dtype=np.float64)
    with pytest.raises(ValueError):
        median_filter.apply(f64, ksize=3, mode=median_filter.MODE_OPENCV)

    f32 = np.zeros((32, 32), dtype=np.float32)
    with pytest.raises(ValueError):
        median_filter.apply(f32, ksize=7, mode=median_filter.MODE_OPENCV)
