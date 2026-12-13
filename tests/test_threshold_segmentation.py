# ============================================================
# PIXELLAB TESTS: THRESHOLD-BASED SEGMENTATION SUITE
# SEARCH TAG: PX:TEST:THRESHOLD_SEGMENTATION
# PURPOSE: Verify T=100 C++ default, strict '>' boundary, binary {0, 255} output & guards.
# ============================================================
"""Unit tests for global Threshold-Based Segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from operations.segmentation import threshold_segmentation


def test_threshold_strict_greater_than_boundary_rule() -> None:
    assert threshold_segmentation.DEFAULT_THRESHOLD == 128  # Lab 18 academic default
    assert threshold_segmentation.LEGACY_DEMO_THRESHOLD == 100
    assert threshold_segmentation.REFERENCE_MAX_THRESHOLD == 200

    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    snap = ramp.copy()

    out = threshold_segmentation.apply(ramp, threshold=100)
    assert out.dtype == np.uint8
    assert out.shape == ramp.shape
    assert set(np.unique(out)) == {0, 255}
    assert out[0, 99] == 0
    assert out[0, 100] == 0  # strict '>' so equal == 0
    assert out[0, 101] == 255
    assert np.array_equal(out, (ramp > 100).astype(np.uint8) * 255)
    assert np.array_equal(ramp, snap)

    default_out = threshold_segmentation.apply(ramp)
    assert np.array_equal(default_out, (ramp > 128).astype(np.uint8) * 255)


@pytest.mark.parametrize("threshold", [0, 1, 100, 200, 254, 255])
def test_threshold_boundaries_and_coverage_telemetry(threshold: int) -> None:
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    details = threshold_segmentation.apply_detailed(ramp, threshold=threshold)
    out = details["output_image"]
    expected = (ramp > threshold).astype(np.uint8) * 255

    assert isinstance(out, np.ndarray)
    assert np.array_equal(out, expected)
    assert details["threshold"] == threshold
    assert details["foreground_pixels"] == int(np.count_nonzero(expected))
    assert details["background_pixels"] == 256 - int(np.count_nonzero(expected))


def test_threshold_rgb_converts_to_grayscale_before_binarization() -> None:
    bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    bgr[:, 24:] = (255, 255, 255)
    out = threshold_segmentation.apply(bgr, threshold=100)
    assert out.ndim == 2
    assert out.shape == (32, 48)
    assert np.all(out[:, :24] == 0)
    assert np.all(out[:, 24:] == 255)


@pytest.mark.parametrize("bad_thresh", [-1, 256, 500])
def test_threshold_rejects_out_of_range(bad_thresh: int) -> None:
    gray = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        threshold_segmentation.apply(gray, threshold=bad_thresh)


@pytest.mark.parametrize("bad_thresh", [True, 100.0, "100"])
def test_threshold_rejects_non_int(bad_thresh: object) -> None:
    gray = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(TypeError):
        threshold_segmentation.apply(gray, threshold=bad_thresh)  # type: ignore[arg-type]


def test_threshold_rejects_invalid_images() -> None:
    with pytest.raises(TypeError):
        threshold_segmentation.apply(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        threshold_segmentation.apply(np.array([], dtype=np.uint8))
