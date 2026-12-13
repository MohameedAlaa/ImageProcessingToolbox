# ============================================================
# PIXELLAB TESTS: HISTOGRAM EQUALIZATION (CLASSIC + CLAHE + YCRCB)
# SEARCH TAG: PX:TEST:HISTOGRAM_EQUALIZATION
# PURPOSE: Verify Classic Global HE, CLAHE, YCrCb luminance preservation, edge cases & metrics.
# ============================================================
"""Unit tests covering Global HE, CLAHE, and YCrCb color preservation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from operations.histogram import histogram_equalization


def _low_contrast_gray() -> np.ndarray:
    img = np.full((128, 128), 96, dtype=np.uint8)
    img[24:104, 24:104] = 116
    img[40:88, 40:88] = 128
    return img


def _uniform_with_detail_gray() -> np.ndarray:
    """Large nearly-uniform sky + small detailed foreground box."""
    rng = np.random.default_rng(7)
    bg = rng.integers(18, 25, size=(160, 160), dtype=np.uint8)
    bg[50:110, 50:110] = rng.integers(90, 145, size=(60, 60), dtype=np.uint8)
    return bg


def _low_contrast_bgr() -> np.ndarray:
    """Warm/blue natural-like BGR image with subtle low-contrast detail and uniform background."""
    img = np.zeros((144, 192, 3), dtype=np.uint8)
    img[:, :] = (110, 82, 42)
    img[30:114, 40:152] = (54, 128, 152)
    img[50:94, 70:122] = (68, 144, 170)
    return img


def test_classic_grayscale_backward_compatible() -> None:
    gray = _low_contrast_gray()
    snap = gray.copy()
    res = histogram_equalization.apply(gray)

    assert res["mode"] == "classic"
    assert res["color_handling"] == "grayscale"
    assert res["clip_limit"] is None
    assert res["tile_grid_size"] is None
    assert res["equalized_image"].shape == gray.shape
    assert res["equalized_image"].dtype == np.uint8
    assert np.array_equal(res["equalized_image"], cv2.equalizeHist(gray))
    assert np.array_equal(res["gray_image"], gray)
    assert int(np.sum(res["original_histogram"])) == gray.size
    assert int(np.sum(res["equalized_histogram"])) == gray.size
    assert np.array_equal(gray, snap)


def test_clahe_caps_noise_over_enhancement_on_uniform_regions() -> None:
    uniform_scene = _uniform_with_detail_gray()
    res_classic = histogram_equalization.apply(uniform_scene, mode="classic")
    res_clahe = histogram_equalization.apply(
        uniform_scene,
        mode="clahe",
        clip_limit=2.0,
        tile_grid_size=8,
    )

    # Background pixels originally sit tightly around 18..24.
    # Classic global HE stretches background noise sharply, whereas CLAHE limits background contrast blowup.
    classic_bg_std = float(np.std(res_classic["equalized_image"][:40, :40]))
    clahe_bg_std = float(np.std(res_clahe["equalized_image"][:40, :40]))
    assert clahe_bg_std < classic_bg_std
    assert res_clahe["equalized_image"].shape == uniform_scene.shape
    assert res_clahe["equalized_image"].dtype == np.uint8
    assert res_clahe["metrics"]["std_after"] > res_clahe["metrics"]["std_before"]


@pytest.mark.parametrize("kind", ["low_contrast", "high_contrast", "dark", "bright"])
def test_luminance_profiles_grayscale_clahe_and_classic(kind: str) -> None:
    rng = np.random.default_rng(123)
    if kind == "low_contrast":
        img = rng.integers(100, 125, size=(96, 96), dtype=np.uint8)
    elif kind == "high_contrast":
        img = np.zeros((96, 96), dtype=np.uint8)
        img[:, 48:] = 250
    elif kind == "dark":
        img = rng.integers(4, 32, size=(96, 96), dtype=np.uint8)
    else:
        img = rng.integers(215, 250, size=(96, 96), dtype=np.uint8)

    for mode in (histogram_equalization.MODE_CLASSIC, histogram_equalization.MODE_CLAHE):
        res = histogram_equalization.apply(img, mode=mode)
        out = res["equalized_image"]
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert 0 <= int(out.min()) <= int(out.max()) <= 255


def test_rgb_ycrcb_luminance_preserves_chrominance_and_handles_bgra() -> None:
    bgr = _low_contrast_bgr()
    snap = bgr.copy()

    res_ycrcb = histogram_equalization.apply(
        bgr,
        mode="clahe",
        clip_limit=2.5,
        tile_grid_size=8,
        preserve_color=True,
    )
    out_bgr = res_ycrcb["equalized_image"]
    assert res_ycrcb["color_handling"] == "ycrcb_luminance"
    assert out_bgr.shape == bgr.shape
    assert out_bgr.dtype == np.uint8
    assert res_ycrcb["metrics"]["std_after"] > res_ycrcb["metrics"]["std_before"]

    # Chrominance (Cr, Cb) stays nearly identical (only tiny uint8 rounding allowed)
    # compared to naive independent R/G/B channel equalization which shifts hue/saturation.
    src_ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    out_ycrcb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2YCrCb)
    cr_diff = float(np.mean(np.abs(src_ycrcb[:, :, 1].astype(np.int16) - out_ycrcb[:, :, 1].astype(np.int16))))
    cb_diff = float(np.mean(np.abs(src_ycrcb[:, :, 2].astype(np.int16) - out_ycrcb[:, :, 2].astype(np.int16))))
    assert cr_diff <= 2.0 and cb_diff <= 2.0

    # When preserve_color=False in classic mode, output matches academic grayscale HE
    res_gray_mode = histogram_equalization.apply(bgr, mode="classic", preserve_color=False)
    expected_gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    assert res_gray_mode["color_handling"] == "grayscale"
    assert np.array_equal(res_gray_mode["equalized_image"], expected_gray)

    # 4-channel BGRA converts safely to 3-channel YCrCb equalized BGR without crashing
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    res_bgra = histogram_equalization.apply(bgra, mode="clahe", preserve_color=True)
    assert res_bgra["equalized_image"].shape == (144, 192, 3)
    assert np.array_equal(bgr, snap)


def test_parameter_validation_errors() -> None:
    gray = _low_contrast_gray()
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, mode="unknown")
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, clip_limit=0.1)
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, clip_limit=41.0)
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, clip_limit=float("nan"))
    with pytest.raises(TypeError):
        histogram_equalization.apply(gray, clip_limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, tile_grid_size=1)
    with pytest.raises(ValueError):
        histogram_equalization.apply(gray, tile_grid_size=33)
    with pytest.raises(TypeError):
        histogram_equalization.apply(gray, tile_grid_size=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        histogram_equalization.apply(gray, preserve_color="yes")  # type: ignore[arg-type]
