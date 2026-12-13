# ============================================================
# PIXELLAB TESTS: FREQUENCY DOMAIN (DFT IDEAL LOW-PASS)
# SEARCH TAG: PX:TEST:FREQUENCY_DOMAIN
# PURPOSE: Verify DFT dimensions, padding, quadrant swap, strict circular mask, cache, & edge cases.
# ============================================================
"""Unit tests for PixelLab Frequency Domain Ideal Circular Low-Pass Filter (DFT)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from operations.frequency_domain import ideal_low_pass


def _make_checkerboard(rows: int = 128, cols: int = 128, block: int = 4) -> np.ndarray:
    yy, xx = np.indices((rows, cols))
    board = (((yy // block) + (xx // block)) % 2) * 200 + 25
    return board.astype(np.uint8)


def test_optimal_dft_dimensions_always_even_and_zero_padded() -> None:
    # Odd dimensions must bump up to even optimal DFT sizes
    m, n = ideal_low_pass.compute_optimal_dft_shape(35, 47)
    assert m >= 35 and n >= 47
    assert m % 2 == 0
    assert n % 2 == 0

    src = np.full((35, 47), 200, dtype=np.uint8)
    ctx = ideal_low_pass.prepare_dft(src)
    assert (ctx.padded_rows, ctx.padded_cols) == (m, n)
    assert ctx.complex_unshifted.shape == (m, n, 2)
    assert ctx.complex_unshifted.dtype == np.float32
    assert ctx.max_radius == max(1, min(m, n) // 2)

    # Verify zero padding in spatial reconstruction of input forward DFT
    inv = cv2.idft(ctx.complex_unshifted.copy(), flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    assert np.allclose(inv[:35, :47], 200.0 / 255.0, atol=1e-4)
    if m > 35:
        assert np.allclose(inv[35:, :], 0.0, atol=1e-4)
    if n > 47:
        assert np.allclose(inv[:, 47:], 0.0, atol=1e-4)


def test_swap_quadrants_centered_dc_and_exact_involution() -> None:
    img = np.full((64, 64), 128, dtype=np.uint8)
    ctx = ideal_low_pass.prepare_dft(img)

    # Before shifting, DC energy sits at (0, 0); after shifting, DC sits at (rows//2, cols//2)
    raw_re, raw_im = cv2.split(ctx.complex_unshifted)
    raw_mag = cv2.magnitude(raw_re, raw_im)
    raw_peak = np.unravel_index(int(np.argmax(raw_mag)), raw_mag.shape)
    assert raw_peak == (0, 0)

    centered_mag = cv2.magnitude(ctx.shifted_real, ctx.shifted_imag)
    centered_peak = np.unravel_index(int(np.argmax(centered_mag)), centered_mag.shape)
    assert centered_peak == (ctx.padded_rows // 2, ctx.padded_cols // 2)

    # Double swap restores original complex array bit-for-bit without mutating source
    complex_shifted = cv2.merge([ctx.shifted_real.copy(), ctx.shifted_imag.copy()])
    restored = ideal_low_pass.swap_quadrants(complex_shifted)
    assert np.array_equal(restored, ctx.complex_unshifted)


def test_ideal_circular_mask_geometry_and_strict_inequality() -> None:
    # Center of 64x64 is (32, 32). Distance at (32, 32+D0) == D0 -> MUST be 0 (strict '<')
    mask_10 = ideal_low_pass.build_ideal_low_pass_mask(64, 64, 10)
    assert mask_10.shape == (64, 64)
    assert mask_10.dtype == np.float32
    assert mask_10[32, 32] == 1.0  # distance 0 < 10
    assert mask_10[32, 41] == 1.0  # distance 9 < 10
    assert mask_10[32, 42] == 0.0  # distance 10 < 10 is False!
    assert mask_10[42, 32] == 0.0  # vertical boundary distance 10 == D0 -> 0.0
    assert mask_10[38, 39] == 1.0  # sqrt(6^2 + 7^2) = sqrt(85) = 9.219 < 10 -> 1.0
    assert mask_10[39, 40] == 0.0  # sqrt(7^2 + 8^2) = sqrt(113) = 10.63 >= 10 -> 0.0

    # D0 = 0 edge case: distance < 0 never holds -> all zeros
    mask_zero = ideal_low_pass.build_ideal_low_pass_mask(64, 64, 0)
    assert float(np.sum(mask_zero)) == 0.0


def test_parameter_validation_clamping_and_cached_dft_immutability() -> None:
    assert ideal_low_pass.DEFAULT_CUTOFF_RADIUS == 30

    img = _make_checkerboard(96, 128, block=4)
    before_bytes = img.tobytes()
    ctx = ideal_low_pass.prepare_dft(img)
    cached_real_bytes = ctx.shifted_real.tobytes()
    cached_imag_bytes = ctx.shifted_imag.tobytes()

    # Negative, NaN, Inf, boolean cutoff must raise ValueError
    for bad in (-1, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ideal_low_pass.apply_ideal_low_pass(ctx, bad)  # type: ignore[arg-type]

    # D0 = 0 -> DC excluded -> zero spatial reconstruction
    res_zero = ideal_low_pass.apply_ideal_low_pass(ctx, 0)
    assert res_zero.cutoff_radius == 0
    assert float(np.sum(res_zero.low_pass_mask_f32)) == 0.0
    assert res_zero.processed_image.shape == (96, 128)
    assert np.all(res_zero.processed_image == 0)

    # Varying D0 produces distinct outputs (small D0 smooths checkerboard strongly; larger keeps detail)
    res_5 = ideal_low_pass.apply_ideal_low_pass(ctx, 5)
    res_40 = ideal_low_pass.apply_ideal_low_pass(ctx, 40)
    assert not np.array_equal(res_5.processed_image, res_40.processed_image)
    assert float(np.std(res_5.processed_image)) < float(np.std(res_40.processed_image))

    # Values above max_radius clamp cleanly to max_radius
    res_over = ideal_low_pass.apply_ideal_low_pass(ctx, ctx.max_radius + 500)
    res_max = ideal_low_pass.apply_ideal_low_pass(ctx, ctx.max_radius)
    assert res_over.cutoff_radius == ctx.max_radius
    assert np.array_equal(res_over.processed_image, res_max.processed_image)

    # Cached DFT arrays and caller source image must never be mutated
    assert ctx.shifted_real.tobytes() == cached_real_bytes
    assert ctx.shifted_imag.tobytes() == cached_imag_bytes
    assert img.tobytes() == before_bytes


def test_real_imag_plane_multiplication_and_cropped_output() -> None:
    # Verify step-by-step equivalence with ideal_low_pass_dft.cpp (with output cropped to src)
    img = _make_checkerboard(75, 105, block=5)
    ctx = ideal_low_pass.prepare_dft(img)
    res = ideal_low_pass.apply_ideal_low_pass(ctx, 20)

    mask = ideal_low_pass.build_ideal_low_pass_mask(ctx.padded_rows, ctx.padded_cols, 20)
    filtered = cv2.merge([ctx.shifted_real * mask, ctx.shifted_imag * mask])
    unshifted = ideal_low_pass.swap_quadrants(filtered)
    idft_out = cv2.idft(unshifted, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    norm_out = cv2.normalize(idft_out, None, 0.0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    expected = np.clip(np.round(norm_out[:75, :105] * 255.0), 0, 255).astype(np.uint8)

    assert np.array_equal(res.processed_image, expected)
    assert res.original_shape == (75, 105)
    assert res.padded_shape == (ctx.padded_rows, ctx.padded_cols)


@pytest.mark.parametrize(
    "case_name",
    [
        "constant",
        "horizontal_stripes",
        "vertical_stripes",
        "checkerboard",
        "random_noise",
        "small_odd",
        "large_even",
        "bgr_color",
        "grayscale_odd",
    ],
)
def test_synthetic_image_suite(case_name: str) -> None:
    rng = np.random.default_rng(42)
    if case_name == "constant":
        img = np.full((64, 80), 140, dtype=np.uint8)
    elif case_name == "horizontal_stripes":
        yy, _ = np.indices((96, 128))
        img = (((yy // 4) % 2) * 220 + 15).astype(np.uint8)
    elif case_name == "vertical_stripes":
        _, xx = np.indices((96, 128))
        img = (((xx // 4) % 2) * 220 + 15).astype(np.uint8)
    elif case_name == "checkerboard":
        img = _make_checkerboard(96, 128, block=3)
    elif case_name == "random_noise":
        img = rng.integers(0, 256, size=(80, 100), dtype=np.uint8)
    elif case_name == "small_odd":
        img = rng.integers(0, 256, size=(7, 9), dtype=np.uint8)
    elif case_name == "large_even":
        img = rng.integers(0, 256, size=(512, 640), dtype=np.uint8)
    elif case_name == "bgr_color":
        img = rng.integers(0, 256, size=(75, 95, 3), dtype=np.uint8)
    else:  # grayscale_odd
        img = rng.integers(0, 256, size=(53, 71), dtype=np.uint8)

    snapshot = img.copy()
    result = ideal_low_pass.apply(img, cutoff_radius=30)

    # No source mutation & cropped output preserving color channels by default
    assert np.array_equal(img, snapshot)
    expected_shape = img.shape if img.ndim == 3 else img.shape[:2]
    assert result.processed_image.shape == expected_shape
    assert result.processed_image.dtype == np.uint8
    assert np.all(np.isfinite(result.processed_image))

    # Academic preserve_color=False returns strict 2D grayscale output even on BGR input
    if case_name == "bgr_color":
        gray_res = ideal_low_pass.apply(img, cutoff_radius=30, preserve_color=False)
        assert gray_res.processed_image.shape == img.shape[:2]
        assert gray_res.color_mode == "grayscale"

    # Spectrum visualizations match padded DFT size & valid uint8 range
    assert result.spectrum_before.shape == result.padded_shape
    assert result.spectrum_centered.shape == result.padded_shape
    assert result.low_pass_mask.shape == result.padded_shape
    assert result.filtered_spectrum.shape == result.padded_shape
    assert set(np.unique(result.low_pass_mask).tolist()).issubset({0, 255})

    # Verify before vs centered spectra genuinely differ on patterned/non-constant images
    if case_name in ("horizontal_stripes", "vertical_stripes", "checkerboard", "random_noise"):
        assert not np.array_equal(result.spectrum_before, result.spectrum_centered)
        # Spectrum magnitude must have meaningful finite spread across [0, 255]
        assert int(result.spectrum_centered.max()) == 255
        assert int(result.spectrum_centered.min()) == 0
        assert not math.isnan(float(result.spectrum_centered.mean()))
