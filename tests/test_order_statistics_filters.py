# ============================================================
# PIXELLAB TESTS: ORDER STATISTICS FILTERS (MIN / MEDIAN / MAX - LAB 15)
# SEARCH TAG: PX:TEST:ORDER_STATISTICS
# PURPOSE: Verify shared sorted_window(), Min/Median/Max bit-exactness, borders & noise cleanup.
# ============================================================
"""Unit tests for Min, Max, and Academic Manual Median order-statistics filters."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.smoothing import max_filter, median_filter, min_filter, order_statistics


def test_sorted_window_matches_sorted_neighborhood_values() -> None:
    img = np.arange(25, dtype=np.uint8).reshape(5, 5)
    # Reverse rows so sorting is non-trivial
    img = img[::-1, ::-1].copy()
    win = order_statistics.sorted_window(img, 2, 2, offset=1)
    assert win == sorted(int(v) for v in img[1:4, 1:4].ravel())
    assert len(win) == 9
    assert win[0] == int(img[1:4, 1:4].min())
    assert win[-1] == int(img[1:4, 1:4].max())


@pytest.mark.parametrize(
    ("module", "stat"),
    [
        (min_filter, "min"),
        (median_filter, "median"),
        (max_filter, "max"),
    ],
)
@pytest.mark.parametrize("ksize", [3, 5])
def test_order_statistics_bit_identical_to_sorted_window_reference(module, stat: str, ksize: int) -> None:
    rng = np.random.default_rng(15)
    gray = rng.integers(0, 256, size=(28, 34), dtype=np.uint8)
    snap = gray.copy()

    kwargs = {"ksize": ksize}
    if stat == "median":
        kwargs["mode"] = median_filter.MODE_ACADEMIC_MANUAL
    out = module.apply(gray, **kwargs)
    ref = order_statistics.apply_order_statistic_reference(gray, stat=stat, ksize=ksize)

    assert out.shape == gray.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out, ref)
    assert np.array_equal(gray, snap)

    # Border preservation check (outer ring of thickness ksize // 2 stays untouched)
    offset = ksize // 2
    assert np.array_equal(out[:offset, :], gray[:offset, :])
    assert np.array_equal(out[-offset:, :], gray[-offset:, :])
    assert np.array_equal(out[:, :offset], gray[:, :offset])
    assert np.array_equal(out[:, -offset:], gray[:, -offset:])


def test_min_removes_isolated_salt_and_max_removes_isolated_pepper() -> None:
    base = np.full((24, 24), 100, dtype=np.uint8)

    salt = base.copy()
    salt[10, 10] = 255
    min_out = min_filter.apply(salt, ksize=3)
    assert min_out[10, 10] == 100

    pepper = base.copy()
    pepper[10, 10] = 0
    max_out = max_filter.apply(pepper, ksize=3)
    assert max_out[10, 10] == 100


def test_min_max_academic_default_vs_extended_color_mode() -> None:
    bgr = np.full((20, 22, 3), 90, dtype=np.uint8)
    bgr[8, 9] = (255, 255, 255)
    bgr[12, 14] = (0, 0, 0)

    # Academic default outputs 2D grayscale
    min_gray = min_filter.apply(bgr)
    max_gray = max_filter.apply(bgr)
    assert min_gray.ndim == 2
    assert max_gray.ndim == 2

    # Extended color preserves 3 BGR channels + alpha
    bgra = np.zeros((20, 22, 4), dtype=np.uint8)
    bgra[:, :, :3] = bgr
    bgra[:, :, 3] = 210
    min_bgra = min_filter.apply(bgra, preserve_color=True)
    max_bgra = max_filter.apply(bgra, preserve_color=True)
    assert min_bgra.shape == bgra.shape
    assert max_bgra.shape == bgra.shape
    assert np.all(min_bgra[:, :, 3] == 210)
    assert np.all(max_bgra[:, :, 3] == 210)
    assert tuple(min_bgra[8, 9, :3]) == (90, 90, 90)
    assert tuple(max_bgra[12, 14, :3]) == (90, 90, 90)


def test_order_statistics_guards() -> None:
    gray = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        min_filter.apply(gray, ksize=4)
    with pytest.raises(ValueError):
        max_filter.apply(gray, ksize=1)
    with pytest.raises(TypeError):
        min_filter.apply(gray, ksize=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        order_statistics.sorted_window(gray, 0, 0, offset=1)
