# ============================================================
# PIXELLAB TESTS: CORE & 24 OPERATION UNIT SUITE
# SEARCH TAG: PX:TEST:OPERATIONS
# PURPOSE: Verify formulas, kernels, divisors, defaults, edge cases, and immutability.
# ============================================================
"""Unit tests for core modules and every PixelLab image processing algorithm."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.image_io import load_image, numpy_to_qimage, save_image
from core.validation import ensure_grayscale, validate_image
from operations.basics import grayscale_conversion, image_info, min_max_intensity
from operations.edges import (
    combined_edges,
    diagonal_edge,
    laplacian,
    sobel_horizontal,
    sobel_vertical,
)
from operations.geometry import flipping, rotation, scaling, skewing, translation
from operations.histogram import histogram_calculation, histogram_equalization
from operations.intensity import (
    bit_plane_slicing,
    gray_level_slicing,
    logarithmic,
    negative,
    power_gamma,
)
from operations.smoothing import (
    circular_filter,
    cone_filter,
    pyramidal_filter,
    traditional_filter,
)


@pytest.fixture()
def bgr_image() -> np.ndarray:
    """Deterministic 120x160 BGR test image with edges, gradients, and distinct corners."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(10, 220, 160, dtype=np.uint8)
    img[:, :, 1] = np.linspace(20, 200, 120, dtype=np.uint8)[:, None]
    img[:, :, 2] = 140
    img[30:90, 40:120] = (45, 165, 230)
    img[0, 0] = (12, 34, 56)
    return img


@pytest.fixture()
def gray_image() -> np.ndarray:
    """Deterministic 100x120 grayscale test image."""
    img = np.full((100, 120), 60, dtype=np.uint8)
    img[20:80, 30:90] = 180
    img[0, 0] = 25
    img[99, 119] = 240
    return img


def test_validation_and_immutability(bgr_image: np.ndarray, gray_image: np.ndarray) -> None:
    assert validate_image(bgr_image) is bgr_image
    assert validate_image(gray_image) is gray_image

    gray_copy = ensure_grayscale(bgr_image)
    assert gray_copy.ndim == 2
    assert gray_copy.shape == (120, 160)

    with pytest.raises(TypeError):
        validate_image([[1, 2], [3, 4]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_image(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_image(np.zeros((4, 4, 2), dtype=np.uint8))


def test_image_io_roundtrip_and_qimage(
    tmp_path: Path, bgr_image: np.ndarray, gray_image: np.ndarray
) -> None:
    bgr_path = tmp_path / "unicode_测试_bgr.png"
    gray_path = tmp_path / "gray_image.jpg"

    save_image(bgr_image, bgr_path)
    loaded_bgr = load_image(bgr_path)
    assert np.array_equal(loaded_bgr, bgr_image)

    save_image(gray_image, gray_path)
    loaded_gray = load_image(gray_path)
    assert loaded_gray.ndim == 2
    assert loaded_gray.shape == gray_image.shape

    q_bgr = numpy_to_qimage(bgr_image)
    q_gray = numpy_to_qimage(gray_image)
    assert not q_bgr.isNull() and q_bgr.width() == 160 and q_bgr.height() == 120
    assert not q_gray.isNull() and q_gray.width() == 120 and q_gray.height() == 100


# ---------------- A. Image Basics ----------------


def test_image_info(bgr_image: np.ndarray, gray_image: np.ndarray) -> None:
    info_bgr = image_info.apply(bgr_image, row=0, col=0)
    assert info_bgr["width"] == 160
    assert info_bgr["height"] == 120
    assert info_bgr["rows"] == 120
    assert info_bgr["cols"] == 160
    assert info_bgr["total_pixels"] == 19200
    assert info_bgr["channels"] == 3
    assert info_bgr["dtype"] == "uint8"
    assert info_bgr["pixel_at_origin"] == {"B": 12, "G": 34, "R": 56}

    info_gray = image_info.apply(gray_image, row=99, col=119)
    assert info_gray["channels"] == 1
    assert info_gray["pixel_at_origin"] == 25
    assert info_gray["pixel_value"] == 240

    with pytest.raises(ValueError):
        image_info.apply(gray_image, row=100, col=0)


def test_grayscale_conversion(bgr_image: np.ndarray) -> None:
    orig = bgr_image.copy()
    out = grayscale_conversion.apply(bgr_image)
    expected = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(out, expected)
    assert np.array_equal(bgr_image, orig)
    assert grayscale_conversion.DEFAULT_OUTPUT_FILENAME == "gray_image.jpg"


def test_min_max_intensity(bgr_image: np.ndarray, gray_image: np.ndarray) -> None:
    res_gray = min_max_intensity.apply(gray_image)
    assert res_gray["min_intensity"] == 25
    assert res_gray["max_intensity"] == 240
    assert res_gray["min_coords"] == (0, 0)
    assert res_gray["max_coords"] == (99, 119)

    res_bgr = min_max_intensity.apply(bgr_image)
    expected_gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    assert res_bgr["min_intensity"] == int(np.min(expected_gray))
    assert res_bgr["max_intensity"] == int(np.max(expected_gray))


# ---------------- B. Geometric Transformations ----------------


def test_translation(bgr_image: np.ndarray) -> None:
    assert translation.DEFAULT_TX == 50.0 and translation.DEFAULT_TY == 50.0
    out = translation.apply(bgr_image)
    assert out.shape == bgr_image.shape
    assert np.array_equal(out[50, 50], bgr_image[0, 0])
    assert np.all(out[:50, :] == 0)
    assert np.all(out[:, :50] == 0)


def test_rotation_matches_manual_math(bgr_image: np.ndarray) -> None:
    assert rotation.DEFAULT_ANGLE == 45.0 and rotation.DEFAULT_SCALE == 1.0
    center = (bgr_image.shape[1] / 2.0, bgr_image.shape[0] / 2.0)
    manual = rotation.build_rotation_matrix(center, 45.0, 1.0)
    cv_mat = cv2.getRotationMatrix2D(center, 45.0, 1.0)
    assert np.allclose(manual, cv_mat, atol=1e-12)

    out = rotation.apply(bgr_image)
    assert out.shape == bgr_image.shape
    with pytest.raises(ValueError):
        rotation.apply(bgr_image, scale=0.0)


def test_flipping(gray_image: np.ndarray) -> None:
    fx = flipping.apply(gray_image, flipping.FLIP_X)
    fy = flipping.apply(gray_image, flipping.FLIP_Y)
    fb = flipping.apply(gray_image, flipping.FLIP_BOTH)
    assert np.array_equal(fx, gray_image[::-1, :])
    assert np.array_equal(fy, gray_image[:, ::-1])
    assert np.array_equal(fb, gray_image[::-1, ::-1])
    with pytest.raises(ValueError):
        flipping.apply(gray_image, flip_code=2)


def test_scaling(bgr_image: np.ndarray) -> None:
    # 1. Academic Mode (default): top-left half crop + fixed 2x INTER_NEAREST
    out = scaling.apply(bgr_image)
    assert out.shape == bgr_image.shape
    assert np.array_equal(out[0, 0], bgr_image[0, 0])
    assert np.array_equal(out[0, 1], bgr_image[0, 0])
    assert np.array_equal(out[1, 0], bgr_image[0, 0])
    assert np.array_equal(out[1, 1], bgr_image[0, 0])

    # Odd dimensions (e.g. 660x1267): crop 330x633 -> fixed 2x -> 660x1266
    odd_img = np.zeros((660, 1267, 3), dtype=np.uint8)
    odd_dims = scaling.predict_output_dimensions(660, 1267, mode=scaling.MODE_ACADEMIC)
    assert odd_dims == {
        "crop_width": 633,
        "crop_height": 330,
        "output_width": 1266,
        "output_height": 660,
    }
    odd_out = scaling.apply(odd_img, mode=scaling.MODE_ACADEMIC)
    assert odd_out.shape == (660, 1266, 3)

    # 2. Custom Mode: full-image scaling, boundaries [0.25, 4.0], independent X/Y, INTER_NEAREST
    binary_grid = np.array([[0, 200], [200, 0]], dtype=np.uint8)
    up_out = scaling.apply(binary_grid, mode=scaling.MODE_CUSTOM, scale_x=4.0, scale_y=4.0)
    assert up_out.shape == (8, 8)
    # INTER_NEAREST must never blend 0 and 200 into intermediate values
    assert set(np.unique(up_out).tolist()) == {0, 200}

    down_out = scaling.apply(bgr_image, mode=scaling.MODE_CUSTOM, scale_x=0.25, scale_y=0.25)
    assert down_out.shape == (30, 40, 3)

    asym_dims = scaling.predict_output_dimensions(
        660, 1267, mode=scaling.MODE_CUSTOM, scale_x=0.5, scale_y=2.0
    )
    assert asym_dims == {
        "crop_width": 1267,
        "crop_height": 660,
        "output_width": 634,
        "output_height": 1320,
    }
    asym_out = scaling.apply(odd_img, mode=scaling.MODE_CUSTOM, scale_x=0.5, scale_y=2.0)
    assert asym_out.shape == (1320, 634, 3)

    # Boundary & invalid input checks
    for bad in (0.24, 4.01, 0.0, -1.0):
        with pytest.raises(ValueError):
            scaling.apply(bgr_image, mode=scaling.MODE_CUSTOM, scale_x=bad, scale_y=1.0)
        with pytest.raises(ValueError):
            scaling.apply(bgr_image, mode=scaling.MODE_CUSTOM, scale_x=1.0, scale_y=bad)
    with pytest.raises(ValueError):
        scaling.apply(bgr_image, mode="bilinear")


def test_skewing_affine_solver(bgr_image: np.ndarray) -> None:
    assert skewing.DEFAULT_SKEW_OFFSET == 30.0
    rows, cols = bgr_image.shape[:2]
    src_p, dst_p = skewing.get_default_points(rows, cols)
    manual_m = skewing.build_affine_transform(src_p, dst_p)
    cv_m = cv2.getAffineTransform(src_p.astype(np.float32), dst_p.astype(np.float32))
    assert np.allclose(manual_m, cv_m, atol=1e-5)

    out = skewing.apply(bgr_image)
    assert out.shape == bgr_image.shape


# ---------------- C. Histogram Processing ----------------


def test_histogram_calculation_and_equalization(gray_image: np.ndarray) -> None:
    calc = histogram_calculation.apply(gray_image)
    hist = calc["histogram"]
    assert hist.shape == (256,)
    assert int(np.sum(hist)) == gray_image.size
    assert calc["non_zero_counts"][25] == 1
    assert calc["non_zero_counts"][240] == 1

    eq = histogram_equalization.apply(gray_image)
    assert eq["equalized_image"].shape == gray_image.shape
    assert np.array_equal(eq["equalized_image"], cv2.equalizeHist(gray_image))
    assert int(np.sum(eq["equalized_histogram"])) == gray_image.size


# ---------------- D. Intensity Transformations ----------------


def test_negative() -> None:
    arr = np.array([[0, 100, 255]], dtype=np.uint8)
    assert np.array_equal(negative.apply(arr), np.array([[255, 155, 0]], dtype=np.uint8))


def test_logarithmic() -> None:
    arr = np.array([[0, 15, 255]], dtype=np.uint8)
    out = logarithmic.apply(arr)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[0, 2] == 255
    assert out[0, 1] > 100  # log expands dark values


def test_power_gamma_default_1_5() -> None:
    assert power_gamma.DEFAULT_EXPONENT == 1.5
    arr = np.array([[0, 128, 255]], dtype=np.uint8)
    out = power_gamma.apply(arr)
    expected_mid = int(round((128.0 ** 1.5) / (255.0 ** 1.5) * 255.0))
    assert out[0, 0] == 0
    assert out[0, 2] == 255
    assert abs(int(out[0, 1]) - expected_mid) <= 1


def test_bit_plane_slicing_default_64() -> None:
    assert bit_plane_slicing.DEFAULT_MASK == 64
    arr = np.array([[0, 63, 64, 128, 192, 255]], dtype=np.uint8)
    out = bit_plane_slicing.apply(arr)
    assert np.array_equal(out, np.array([[0, 0, 255, 0, 255, 255]], dtype=np.uint8))


def test_gray_level_slicing_strict_bounds() -> None:
    assert gray_level_slicing.DEFAULT_LOWER == 100  # Lab 11 default A
    assert gray_level_slicing.LEGACY_LOWER == 130
    assert gray_level_slicing.DEFAULT_UPPER == 200
    arr = np.array([[129, 130, 131, 165, 199, 200, 201]], dtype=np.uint8)
    out = gray_level_slicing.apply(arr, lower=130, upper=200)
    assert np.array_equal(
        out,
        np.array([[129, 130, 255, 255, 255, 200, 201]], dtype=np.uint8),
    )
    sup = gray_level_slicing.apply(arr, lower=130, upper=200, mode="suppress", outside_value=0)
    assert np.array_equal(sup, np.array([[0, 0, 255, 255, 255, 0, 0]], dtype=np.uint8))
    with pytest.raises(ValueError):
        gray_level_slicing.apply(arr, lower=200, upper=130)


# ---------------- E. Smoothing Filters ----------------


def test_smoothing_kernels_and_divisors(gray_image: np.ndarray) -> None:
    assert traditional_filter.DIVISOR == 9
    assert traditional_filter.RAW_KERNEL.shape == (3, 3)
    assert int(np.sum(traditional_filter.RAW_KERNEL)) == 9

    assert pyramidal_filter.DIVISOR == 81
    assert pyramidal_filter.RAW_KERNEL.shape == (5, 5)
    assert int(np.sum(pyramidal_filter.RAW_KERNEL)) == 81

    assert circular_filter.DIVISOR == 21
    assert circular_filter.RAW_KERNEL.shape == (5, 5)
    assert int(np.sum(circular_filter.RAW_KERNEL)) == 21

    assert cone_filter.DIVISOR == 25
    assert cone_filter.RAW_KERNEL.shape == (5, 5)
    assert int(np.sum(cone_filter.RAW_KERNEL)) == 25

    constant = np.full((24, 24), 77, dtype=np.uint8)
    for mod in (traditional_filter, pyramidal_filter, circular_filter, cone_filter):
        assert np.all(mod.apply(constant) == 77)
        res = mod.apply(gray_image)
        assert res.shape == gray_image.shape and res.dtype == np.uint8


# ---------------- F. Edge Detection ----------------


def test_edge_detection_signed_responses_and_combined() -> None:
    # Step edge: bright on left (200), dark on right (0) -> negative Gx response on transition!
    step_x = np.zeros((32, 32), dtype=np.uint8)
    step_x[:, :16] = 200
    gx_signed = sobel_vertical.compute_response(step_x)
    assert gx_signed.dtype == np.float32
    assert float(np.min(gx_signed)) < 0.0  # signed response preserved!
    gx_vis = sobel_vertical.apply(step_x)
    assert int(np.max(gx_vis[:, 14:18])) == 255

    # Horizontal step: bright top (200), dark bottom (0)
    step_y = np.zeros((32, 32), dtype=np.uint8)
    step_y[:16, :] = 200
    gy_signed = sobel_horizontal.compute_response(step_y)
    assert float(np.min(gy_signed)) < 0.0
    gy_vis = sobel_horizontal.apply(step_y)
    assert int(np.max(gy_vis[14:18, :])) == 255

    # Laplacian & Diagonal
    lap_signed = laplacian.compute_response(step_x)
    assert float(np.min(lap_signed)) < 0.0 and float(np.max(lap_signed)) > 0.0
    assert laplacian.apply(step_x).dtype == np.uint8

    gd_signed = diagonal_edge.compute_response(step_x)
    assert gd_signed.dtype == np.float32
    assert diagonal_edge.apply(step_x).dtype == np.uint8

    # Combined Edges equal-weight verification on a box image
    box = np.zeros((40, 40), dtype=np.uint8)
    box[10:30, 10:30] = 200
    comb_raw = combined_edges.compute_combined_response(box)
    expected_raw = (
        np.abs(sobel_horizontal.compute_response(box))
        + np.abs(sobel_vertical.compute_response(box))
        + np.abs(diagonal_edge.compute_response(box))
    )
    assert np.allclose(comb_raw, expected_raw, atol=1e-4)
    comb_vis = combined_edges.apply(box)
    assert comb_vis.shape == box.shape and comb_vis.dtype == np.uint8

    # Constant image edge output must be all zeros without divide-by-zero
    flat = np.full((16, 16), 120, dtype=np.uint8)
    assert np.all(combined_edges.apply(flat) == 0)
    assert np.all(laplacian.apply(flat) == 0)


def test_small_and_large_images() -> None:
    small = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    assert scaling.apply(small).shape == (2, 2)
    assert laplacian.apply(small).shape == (2, 2)

    large = np.random.default_rng(42).integers(0, 256, size=(800, 1000, 3), dtype=np.uint8)
    assert traditional_filter.apply(large).shape == large.shape
    assert combined_edges.apply(large).shape == (800, 1000)
