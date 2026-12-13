# ============================================================
# PIXELLAB TESTS: SMOOTHING FILTERS INDEPENDENT AUDIT SUITE
# SEARCH TAG: PX:TEST:SMOOTHING
# PURPOSE: Independently verify all 4 smoothing kernels, normalization, symmetry, RGB/Gray & edges.
# ============================================================
"""Independent mathematical and numerical verification for all four smoothing filters."""

from __future__ import annotations

import numpy as np
import pytest

from operations.smoothing import (
    circular_filter,
    cone_filter,
    pyramidal_filter,
    traditional_filter,
)

FILTER_SPECS = [
    (
        traditional_filter,
        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.float64),
        9,
    ),
    (
        pyramidal_filter,
        np.array(
            [
                [1, 2, 3, 2, 1],
                [2, 4, 6, 4, 2],
                [3, 6, 9, 6, 3],
                [2, 4, 6, 4, 2],
                [1, 2, 3, 2, 1],
            ],
            dtype=np.float64,
        ),
        81,
    ),
    (
        circular_filter,
        np.array(
            [
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 0],
            ],
            dtype=np.float64,
        ),
        21,
    ),
    (
        cone_filter,
        np.array(
            [
                [0, 0, 1, 0, 0],
                [0, 2, 2, 2, 0],
                [1, 2, 5, 2, 1],
                [0, 2, 2, 2, 0],
                [0, 0, 1, 0, 0],
            ],
            dtype=np.float64,
        ),
        25,
    ),
]


def _reflect101_pad_2d(channel: np.ndarray, pad_y: int, pad_x: int) -> np.ndarray:
    """Pad a 2D array using OpenCV BORDER_REFLECT_101 (dcba|abcd|dcba) semantics."""
    return np.pad(channel, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")


def _reference_convolve2d(channel: np.ndarray, raw_kernel: np.ndarray, divisor: int) -> np.ndarray:
    """Independent pure-NumPy 2D linear convolution without calling OpenCV."""
    kh, kw = raw_kernel.shape
    py, px = kh // 2, kw // 2
    padded = _reflect101_pad_2d(channel.astype(np.float64), py, px)
    rows, cols = channel.shape
    accum = np.zeros((rows, cols), dtype=np.float64)
    norm_kernel = raw_kernel.astype(np.float64) / float(divisor)
    for dy in range(kh):
        for dx in range(kw):
            accum += norm_kernel[dy, dx] * padded[dy : dy + rows, dx : dx + cols]
    return np.clip(np.round(accum), 0, 255).astype(np.uint8)


def _reference_convolve(image: np.ndarray, raw_kernel: np.ndarray, divisor: int) -> np.ndarray:
    if image.ndim == 2:
        return _reference_convolve2d(image, raw_kernel, divisor)
    channels = [
        _reference_convolve2d(image[:, :, ch], raw_kernel, divisor)
        for ch in range(image.shape[2])
    ]
    return np.stack(channels, axis=2)


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_kernel_structure_symmetry_and_normalization(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    raw = module.RAW_KERNEL  # type: ignore[attr-defined]
    divisor = module.DIVISOR  # type: ignore[attr-defined]
    kernel = module.KERNEL  # type: ignore[attr-defined]

    assert raw.shape == expected_raw.shape
    assert np.array_equal(raw.astype(np.float64), expected_raw)
    assert np.all(raw >= 0)
    assert divisor == expected_divisor
    assert float(np.sum(raw)) == float(divisor)
    assert np.isclose(float(np.sum(kernel)), 1.0, atol=1e-12)
    # 4-way reflection and 90-degree rotational symmetry
    assert np.array_equal(raw, raw[::-1, :])
    assert np.array_equal(raw, raw[:, ::-1])
    assert np.array_equal(raw, np.rot90(raw))


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_constant_images_preserve_exact_intensity(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    for level in (0, 64, 128, 200, 255):
        gray = np.full((25, 25), level, dtype=np.uint8)
        out = module.apply(gray)  # type: ignore[attr-defined]
        assert out.shape == gray.shape
        assert out.dtype == np.uint8
        assert np.all(out == level)


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_impulse_response_matches_normalized_kernel(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    impulse = np.zeros((15, 15), dtype=np.uint8)
    impulse[7, 7] = 255
    snap = impulse.copy()

    out = module.apply(impulse)  # type: ignore[attr-defined]
    assert np.array_equal(impulse, snap)
    assert out.dtype == np.uint8

    half = expected_raw.shape[0] // 2
    patch = out[7 - half : 7 + half + 1, 7 - half : 7 + half + 1]
    expected_patch = np.round(255.0 * expected_raw / float(expected_divisor)).astype(np.uint8)
    assert np.max(np.abs(patch.astype(np.int16) - expected_patch.astype(np.int16))) <= 1

    # Outside kernel support must remain 0
    mask = np.ones_like(out, dtype=bool)
    mask[7 - half : 7 + half + 1, 7 - half : 7 + half + 1] = False
    assert np.all(out[mask] == 0)


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_gradients_edges_and_salt_pepper_noise(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    # Horizontal & vertical gradients
    ramp_x = np.tile(np.linspace(10, 240, 64, dtype=np.uint8), (48, 1))
    ramp_y = ramp_x.T.copy()

    out_x = module.apply(ramp_x)  # type: ignore[attr-defined]
    out_y = module.apply(ramp_y)  # type: ignore[attr-defined]
    ref_x = _reference_convolve(ramp_x, expected_raw, expected_divisor)
    ref_y = _reference_convolve(ramp_y, expected_raw, expected_divisor)
    assert np.max(np.abs(out_x.astype(np.int16) - ref_x.astype(np.int16))) <= 1
    assert np.max(np.abs(out_y.astype(np.int16) - ref_y.astype(np.int16))) <= 1
    assert np.array_equal(out_x.T, out_y)

    # Sharp step edge: smoothed output stays within [min, max] with zero overshoot
    step = np.full((32, 32), 40, dtype=np.uint8)
    step[:, 16:] = 210
    step_out = module.apply(step)  # type: ignore[attr-defined]
    assert int(step_out.min()) >= 40 and int(step_out.max()) <= 210
    assert int(step_out[16, 15]) > 40 and int(step_out[16, 16]) < 210

    # Salt-and-pepper noise: smoothing reduces MSE against clean smooth region
    clean = np.full((64, 64), 120, dtype=np.uint8)
    rng = np.random.default_rng(99)
    noisy = clean.copy()
    sp = rng.random((64, 64))
    noisy[sp < 0.04] = 0
    noisy[sp > 0.96] = 255
    denoised = module.apply(noisy)  # type: ignore[attr-defined]
    mse_before = float(np.mean((noisy.astype(np.float64) - clean.astype(np.float64)) ** 2))
    mse_after = float(np.mean((denoised.astype(np.float64) - clean.astype(np.float64)) ** 2))
    assert mse_after < mse_before * 0.35


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_rgb_channel_independence_and_grayscale_match(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 256, size=(42, 54, 3), dtype=np.uint8)
    bgr[10:25, 15:35, 0] = 20
    bgr[10:25, 15:35, 1] = 140
    bgr[10:25, 15:35, 2] = 235
    snap = bgr.copy()

    out_bgr = module.apply(bgr)  # type: ignore[attr-defined]
    ref_bgr = _reference_convolve(bgr, expected_raw, expected_divisor)
    assert out_bgr.shape == bgr.shape
    assert out_bgr.dtype == np.uint8
    assert np.array_equal(bgr, snap)
    assert np.max(np.abs(out_bgr.astype(np.int16) - ref_bgr.astype(np.int16))) <= 1

    # Verify each channel matches applying the filter to that single channel independently (no swap/leakage)
    for ch in range(3):
        single = module.apply(bgr[:, :, ch])  # type: ignore[attr-defined]
        assert np.array_equal(out_bgr[:, :, ch], single)


@pytest.mark.parametrize("module, expected_raw, expected_divisor", FILTER_SPECS)
def test_invalid_inputs_and_dtypes_rejected_cleanly(
    module: object, expected_raw: np.ndarray, expected_divisor: int
) -> None:
    with pytest.raises(TypeError):
        module.apply(None)  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        module.apply(np.array([], dtype=np.uint8))  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        module.apply(np.zeros((16,), dtype=np.uint8))  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        module.apply(np.zeros((16, 16, 2), dtype=np.uint8))  # type: ignore[attr-defined]
    for bad_dtype in (np.bool_, np.int32, np.complex64, object):
        with pytest.raises(TypeError):
            module.apply(np.ones((10, 10), dtype=bad_dtype))  # type: ignore[attr-defined]
    nan_img = np.ones((10, 10), dtype=np.float32)
    nan_img[2, 2] = np.nan
    with pytest.raises(ValueError):
        module.apply(nan_img)  # type: ignore[attr-defined]
