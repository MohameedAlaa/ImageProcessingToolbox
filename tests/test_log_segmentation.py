# ============================================================
# PIXELLAB TESTS: LOG EDGE-BASED SEGMENTATION SUITE
# SEARCH TAG: PX:TEST:LOG_SEGMENTATION
# PURPOSE: Verify 5x5 LoG kernel weights, sum=0, symmetry, CV_8UC1 vs CV_32F polarity & guards.
# ============================================================
"""Unit tests for 5x5 LoG Edge-Based Segmentation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.segmentation import log_segmentation


def test_log_kernel_coefficients_sum_and_symmetry() -> None:
    k = log_segmentation.RAW_KERNEL
    expected = np.array(
        [
            [0, 0, -1, 0, 0],
            [0, -1, -2, -1, 0],
            [-1, -2, 16, -2, -1],
            [0, -1, -2, -1, 0],
            [0, 0, -1, 0, 0],
        ],
        dtype=np.float32,
    )
    assert k.shape == (5, 5)
    assert np.array_equal(k, expected)
    assert int(k.sum()) == 0
    assert float(k[2, 2]) == 16.0
    assert np.array_equal(k, np.fliplr(k))
    assert np.array_equal(k, np.flipud(k))
    assert np.array_equal(k, np.rot90(k))


def test_log_academic_mode_matches_cpp_cv8uc1_normalize() -> None:
    gray = np.zeros((48, 48), dtype=np.uint8)
    gray[16:32, 16:32] = 200
    snap = gray.copy()

    details = log_segmentation.apply_detailed(gray, mode=log_segmentation.MODE_ACADEMIC)
    raw = cv2.filter2D(gray, cv2.CV_8UC1, log_segmentation.RAW_KERNEL)
    expected = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    out = details["output_image"]
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.uint8
    assert out.shape == gray.shape
    assert np.array_equal(out, expected)
    assert np.array_equal(gray, snap)


def test_log_flat_constant_image_behavior() -> None:
    flat = np.full((32, 32), 123, dtype=np.uint8)
    acad = log_segmentation.apply(flat, mode=log_segmentation.MODE_ACADEMIC)
    signed = log_segmentation.apply(flat, mode=log_segmentation.MODE_SIGNED)
    assert np.all(acad == 0)
    assert np.all(signed == 128)


def test_log_signed_mode_preserves_negative_and_positive_polarity() -> None:
    # Step edge produces positive peak on bright side and negative undershoot on dark side
    step = np.full((32, 32), 40, dtype=np.uint8)
    step[:, 16:] = 200

    acad_details = log_segmentation.apply_detailed(step, mode=log_segmentation.MODE_ACADEMIC)
    signed_details = log_segmentation.apply_detailed(step, mode=log_segmentation.MODE_SIGNED)

    signed_raw = signed_details["signed_response"]
    signed_out = signed_details["output_image"]
    raw_u8 = acad_details["raw_u8_response"]
    assert isinstance(signed_raw, np.ndarray) and isinstance(signed_out, np.ndarray)
    assert isinstance(raw_u8, np.ndarray)

    # True CV_32F response contains both negative and positive values
    assert float(signed_raw.min()) < 0.0
    assert float(signed_raw.max()) > 0.0
    # C++ CV_8UC1 clipped negative lobe completely to 0
    assert int(raw_u8.min()) == 0
    # Signed visualization keeps negative values < 128 and positive values > 128
    assert int(signed_out.min()) < 128
    assert int(signed_out.max()) > 128


def test_log_rgb_converts_to_grayscale_and_invalid_inputs_raise() -> None:
    bgr = np.zeros((32, 40, 3), dtype=np.uint8)
    bgr[8:24, 10:30] = (40, 180, 220)
    out = log_segmentation.apply(bgr)
    assert out.ndim == 2
    assert out.shape == (32, 40)

    with pytest.raises(ValueError):
        log_segmentation.apply(bgr, mode="invalid_mode")
    with pytest.raises(TypeError):
        log_segmentation.apply(None)  # type: ignore[arg-type]
