# ============================================================
# PIXELLAB TESTS: IDEAL LOW-PASS DFT COLOR PRESERVATION
# SEARCH TAG: PX:TEST:IDEAL_LOW_PASS_COLOR
# PURPOSE: Verify YCrCb color-preserving DFT, alpha preservation, grayscale mode & GUI cache.
# ============================================================
"""Tests for color-preserving and grayscale Ideal Circular Low-Pass Filter (DFT)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from operations.frequency_domain import ideal_low_pass
from ui.main_window import MainWindow


def _multi_hue_bgr_image() -> np.ndarray:
    """Create a 120x160 BGR image with distinct red, green, blue, yellow regions and texture."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    # Four distinct vivid quadrants (BGR)
    img[:60, :80] = (30, 40, 220)    # Red
    img[:60, 80:] = (40, 195, 45)    # Green
    img[60:, :80] = (225, 90, 35)    # Blue
    img[60:, 80:] = (45, 200, 220)   # Yellow/gold
    # High-frequency fine stripes across luminance for clear D0 smoothing comparison
    for r in range(0, 120, 4):
        img[r, :, :] = np.clip(img[r, :, :].astype(np.int16) - 35, 0, 255).astype(np.uint8)
    return img


def test_rgb_color_preservation_chrominance_and_no_channel_swap() -> None:
    bgr = _multi_hue_bgr_image()
    snap = bgr.copy()

    ctx = ideal_low_pass.prepare_dft(bgr, preserve_color=True)
    assert ctx.color_mode == "ycrcb_luminance"
    assert ctx.cr_channel is not None and not ctx.cr_channel.flags.writeable
    assert ctx.cb_channel is not None and not ctx.cb_channel.flags.writeable

    res_10 = ideal_low_pass.apply_ideal_low_pass(ctx, cutoff_radius=10)
    res_45 = ideal_low_pass.apply_ideal_low_pass(ctx, cutoff_radius=45)

    for res in (res_10, res_45):
        out = res.processed_image
        assert out.shape == bgr.shape
        assert out.ndim == 3 and out.shape[2] == 3
        assert out.dtype == np.uint8
        assert res.color_mode == "ycrcb_luminance"
        # Spectra and mask remain 2D grayscale even for color inputs
        assert res.spectrum_before.ndim == 2
        assert res.spectrum_centered.ndim == 2
        assert res.low_pass_mask.ndim == 2
        assert res.filtered_spectrum.ndim == 2

    # Verify original BGR image is unmodified and hues stayed in correct quadrants (no channel swap)
    assert np.array_equal(bgr, snap)
    out45 = res_45.processed_image
    # Red top-left quadrant has R > B
    assert float(out45[20:40, 20:50, 2].mean()) > float(out45[20:40, 20:50, 0].mean()) + 80
    # Blue bottom-left quadrant has B > R
    assert float(out45[80:100, 20:50, 0].mean()) > float(out45[80:100, 20:50, 2].mean()) + 80
    # Green top-right quadrant has G > B and G > R
    assert float(out45[20:40, 100:130, 1].mean()) > float(out45[20:40, 100:130, 0].mean()) + 60
    assert float(out45[20:40, 100:130, 1].mean()) > float(out45[20:40, 100:130, 2].mean()) + 60

    # Chrominance (Cr, Cb) stays preserved in YCrCb space
    src_ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    out_ycrcb = cv2.cvtColor(out45, cv2.COLOR_BGR2YCrCb)
    cr_diff = float(np.mean(np.abs(src_ycrcb[:, :, 1].astype(np.int16) - out_ycrcb[:, :, 1].astype(np.int16))))
    cb_diff = float(np.mean(np.abs(src_ycrcb[:, :, 2].astype(np.int16) - out_ycrcb[:, :, 2].astype(np.int16))))
    assert cr_diff <= 2.5 and cb_diff <= 2.5

    # Changing D0 updates spatial output genuinely using cached DFT
    assert not np.array_equal(res_10.processed_image, out45)


def test_grayscale_and_bgra_alpha_preservation() -> None:
    bgr = _multi_hue_bgr_image()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_res = ideal_low_pass.apply(gray, cutoff_radius=25)
    assert gray_res.processed_image.shape == gray.shape
    assert gray_res.processed_image.ndim == 2
    assert gray_res.color_mode == "grayscale"

    # Explicit preserve_color=False on RGB reproduces academic grayscale output
    forced_gray = ideal_low_pass.apply(bgr, cutoff_radius=25, preserve_color=False)
    assert forced_gray.processed_image.ndim == 2
    assert np.array_equal(forced_gray.processed_image, gray_res.processed_image)

    # 4-channel BGRA preserves alpha untouched
    alpha = np.full((120, 160), 180, dtype=np.uint8)
    alpha[:40, :40] = 64
    bgra = np.dstack([bgr, alpha])
    bgra_res = ideal_low_pass.apply(bgra, cutoff_radius=25, preserve_color=True)
    assert bgra_res.color_mode == "ycrcb_luminance_alpha"
    assert bgra_res.processed_image.shape == bgra.shape
    assert np.array_equal(bgra_res.processed_image[:, :, 3], alpha)


def test_gui_dft_color_preservation_and_mode_switch_cache_invalidation() -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    window = MainWindow()
    window.image_state.set_auto_run_enabled(False)
    bgr = _multi_hue_bgr_image()
    window.image_state.set_image(bgr, "multi_hue.png")
    window.navigate_to("ideal_low_pass_dft")
    dft_page = window.get_tool_page("ideal_low_pass_dft")

    # Prepare with color preserved -> 3-channel output, grayscale spectra
    assert dft_page.preserve_color_checkbox.isEnabled()  # type: ignore[attr-defined]
    assert dft_page.preserve_color_checkbox.isChecked()  # type: ignore[attr-defined]
    assert dft_page.run_operation() is True
    rgb_out = dft_page.get_result_image()
    assert rgb_out is not None and rgb_out.shape == bgr.shape
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]

    # Updating D0 keeps color output without incrementing _prepare_count
    dft_page.apply_cutoff(12)  # type: ignore[attr-defined]
    updated = dft_page.get_result_image()
    assert updated is not None and updated.shape == bgr.shape
    assert not np.array_equal(rgb_out, updated)
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]

    # Switching ImageState to Grayscale invalidates cache and outputs 2D grayscale
    assert window.image_state.set_input_mode("grayscale") is True
    app.processEvents()
    assert dft_page._dft_context is None  # type: ignore[attr-defined]
    assert not dft_page.preserve_color_checkbox.isEnabled()  # type: ignore[attr-defined]
    assert dft_page.run_operation() is True
    gray_out = dft_page.get_result_image()
    assert gray_out is not None and gray_out.shape == bgr.shape[:2]

    window.close()
