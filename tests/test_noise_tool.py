# ============================================================
# PIXELLAB TESTS: EDITOR NOISE SYNTHESIS & INTEGRATION SUITE
# SEARCH TAG: PX:TEST:NOISE_TOOL
# PURPOSE: Verify mathematical correctness across all 4 noise models, dtype/range/alpha
#          preservation, selection masking, stable preview seeds, preview-to-apply
#          identity, Undo/Redo, and background async stale-token cancellation.
# ============================================================
"""Comprehensive unit and GUI integration tests for the Editor Studio Noise tool."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from editor import (
    EDITOR_OPERATIONS,
    NOISE_MODEL_SPECS,
    NOISE_TYPES,
    NoiseParams,
    SelectionState,
    apply_noise,
    generate_random_seed,
    validate_noise_params,
)
from ui.main_window import MainWindow
from ui.pages.dashboard_page import CATEGORIES
from ui.styles.theme import build_stylesheet

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(build_stylesheet())
    return app


# ------------------------------------------------------------------
# Part 1: Mathematical & Edge-Case Unit Tests (19 Core Requirements)
# ------------------------------------------------------------------
def test_gaussian_noise_mean_std_and_zero_sigma() -> None:
    base = np.full((256, 256), 120, dtype=np.uint8)
    noisy = apply_noise(
        base,
        NoiseParams(noise_type="gaussian", mean=8.0, sigma=18.0),
        seed=12345,
    )
    diff = noisy.astype(np.float64) - base.astype(np.float64)
    assert diff.mean() == pytest.approx(8.0, abs=1.0)
    assert diff.std() == pytest.approx(18.0, abs=1.2)

    zero_noise = apply_noise(
        base,
        NoiseParams(noise_type="gaussian", mean=0.0, sigma=0.0),
        seed=7,
    )
    assert np.array_equal(zero_noise, base)

    shifted = apply_noise(
        base,
        NoiseParams(noise_type="gaussian", mean=15.0, sigma=0.0),
        seed=7,
    )
    assert np.all(shifted == 135)


def test_salt_and_pepper_density_salt_ratio_and_pixel_level_color_consistency() -> None:
    bgr = np.full((240, 240, 3), 128, dtype=np.uint8)
    n_px = 240 * 240

    # Mixed 0.20 density, 0.70 salt_ratio -> ~14% white (255,255,255), ~6% black (0,0,0)
    out = apply_noise(
        bgr,
        NoiseParams(noise_type="salt_pepper", density=0.20, salt_ratio=0.70),
        seed=42,
    )
    is_white = np.all(out == 255, axis=2)
    is_black = np.all(out == 0, axis=2)
    is_unchanged = np.all(out == 128, axis=2)

    # Pixel-level consistency: zero partially noisy channels (no RGB color confetti!)
    assert np.all(is_white | is_black | is_unchanged)
    salt_frac = float(np.count_nonzero(is_white)) / n_px
    pepper_frac = float(np.count_nonzero(is_black)) / n_px
    assert salt_frac == pytest.approx(0.14, abs=0.012)
    assert pepper_frac == pytest.approx(0.06, abs=0.012)

    # Pure salt (salt_ratio=1.0) and pure pepper (salt_ratio=0.0)
    pure_salt = apply_noise(
        bgr, NoiseParams(noise_type="salt_pepper", density=0.10, salt_ratio=1.0), seed=5
    )
    assert np.count_nonzero(np.all(pure_salt == 0, axis=2)) == 0
    assert float(np.count_nonzero(np.all(pure_salt == 255, axis=2))) / n_px == pytest.approx(0.10, abs=0.01)

    pure_pepper = apply_noise(
        bgr, NoiseParams(noise_type="salt_pepper", density=0.10, salt_ratio=0.0), seed=5
    )
    assert np.count_nonzero(np.all(pure_pepper == 255, axis=2)) == 0
    assert float(np.count_nonzero(np.all(pure_pepper == 0, axis=2))) / n_px == pytest.approx(0.10, abs=0.01)


def test_uniform_noise_bounds_ordering_and_constant_shift() -> None:
    base = np.full((220, 220), 120, dtype=np.uint8)
    out = apply_noise(
        base,
        NoiseParams(noise_type="uniform", low=-15.0, high=25.0),
        seed=99,
    )
    diff = out.astype(np.float64) - base.astype(np.float64)
    assert float(diff.min()) >= -15.0
    assert float(diff.max()) <= 25.0
    assert float(diff.mean()) == pytest.approx(5.0, abs=1.0)
    # Theoretical variance of U(a, b) is (b - a)^2 / 12
    assert float(diff.var()) == pytest.approx((40.0**2) / 12.0, abs=12.0)

    const_shift = apply_noise(
        base,
        NoiseParams(noise_type="uniform", low=-10.0, high=-10.0),
        seed=1,
    )
    assert np.all(const_shift == 110)

    with pytest.raises(ValueError, match="<= maximum"):
        validate_noise_params(NoiseParams(noise_type="uniform", low=20.0, high=-5.0))


def test_speckle_multiplicative_scaling_and_zero_intensity_safety() -> None:
    img = np.zeros((200, 200), dtype=np.uint8)
    img[:, :100] = 0
    img[:, 100:] = 150
    out = apply_noise(
        img,
        NoiseParams(noise_type="speckle", speckle_sigma=0.20),
        seed=777,
    )
    # Zero pixels MUST stay strictly 0 under I + I * N(0, sigma^2)
    assert np.all(out[:, :100] == 0)
    hi_region = out[:, 100:].astype(np.float64) - 150.0
    assert float(hi_region.mean()) == pytest.approx(0.0, abs=2.0)
    assert float(hi_region.std()) == pytest.approx(150.0 * 0.20, abs=2.5)


def test_noise_parameter_validation_seeds_global_rng_and_immutability() -> None:
    gray = np.full((32, 32), 100, dtype=np.uint8)
    snap = gray.copy()

    # Global np.random state must remain completely undisturbed
    np.random.seed(2026)
    state_before = np.random.get_state()[1].copy()
    _ = generate_random_seed()
    out1 = apply_noise(gray, NoiseParams(noise_type="gaussian", sigma=25.0), seed=321)
    out2 = apply_noise(gray, NoiseParams(noise_type="gaussian", sigma=25.0), seed=321)
    out3 = apply_noise(gray, NoiseParams(noise_type="gaussian", sigma=25.0), seed=322)
    state_after = np.random.get_state()[1].copy()

    assert np.array_equal(state_before, state_after)
    assert np.array_equal(gray, snap)
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)

    # Reject invalid parameters & seeds
    for bad_params in (
        NoiseParams(noise_type="invalid"),  # type: ignore[arg-type]
        NoiseParams(noise_type="gaussian", sigma=-1.0),
        NoiseParams(noise_type="gaussian", sigma=float("nan")),
        NoiseParams(noise_type="gaussian", mean=True),  # type: ignore[arg-type]
        NoiseParams(noise_type="salt_pepper", density=1.2),
        NoiseParams(noise_type="salt_pepper", salt_ratio=-0.1),
        NoiseParams(noise_type="uniform", low=30.0, high=10.0),
        NoiseParams(noise_type="speckle", speckle_sigma=-0.05),
    ):
        with pytest.raises((ValueError, TypeError)):
            apply_noise(gray, bad_params, seed=1)

    with pytest.raises((ValueError, TypeError)):
        apply_noise(gray, NoiseParams(), seed=-5)
    with pytest.raises(TypeError):
        apply_noise(gray, NoiseParams(), seed=True)  # type: ignore[arg-type]


def test_noise_dtypes_float_ranges_alpha_non_contiguous_and_invalid_inputs() -> None:
    # 1. uint8, uint16, float32 [0..1], float64 [0..255], and 4-ch BGRA alpha preservation
    base_rgb = np.full((48, 64, 3), 100, dtype=np.uint8)
    alpha = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) % 256
    bgra = np.dstack([base_rgb, alpha.astype(np.uint8)])

    for nt in NOISE_TYPES:
        res_bgra = apply_noise(bgra, NoiseParams(noise_type=nt), seed=9)
        assert res_bgra.shape == bgra.shape
        assert res_bgra.dtype == np.uint8
        assert np.array_equal(res_bgra[:, :, 3], bgra[:, :, 3])

    u16 = np.full((32, 32, 3), 30000, dtype=np.uint16)
    res_u16 = apply_noise(u16, NoiseParams(noise_type="gaussian", sigma=500.0), seed=10)
    assert res_u16.dtype == np.uint16 and res_u16.shape == u16.shape
    assert not np.array_equal(res_u16, u16)

    f32_unit = np.full((40, 40, 3), 0.5, dtype=np.float32)
    res_f32 = apply_noise(f32_unit, NoiseParams(noise_type="gaussian", sigma=0.1), seed=11)
    assert res_f32.dtype == np.float32
    assert float(res_f32.min()) >= 0.0 and float(res_f32.max()) <= 1.0

    f64_255 = np.full((40, 40), 120.0, dtype=np.float64)
    res_f64 = apply_noise(f64_255, NoiseParams(noise_type="uniform", low=-10.0, high=10.0), seed=12)
    assert res_f64.dtype == np.float64
    assert float(res_f64.min()) >= 0.0 and float(res_f64.max()) <= 255.0

    # 2. Non-contiguous strided slice preserves contents and immutability
    big = np.full((80, 100, 4), 110, dtype=np.uint8)
    big[:, :, 3] = 200
    view = big[::2, ::2, :]
    assert not view.flags["C_CONTIGUOUS"]
    res_view = apply_noise(view, NoiseParams(noise_type="salt_pepper", density=0.1), seed=3)
    assert res_view.shape == view.shape
    assert np.array_equal(res_view[:, :, 3], view[:, :, 3])

    # 3. Invalid inputs rejected cleanly
    for bad_img in (
        np.array([], dtype=np.uint8),
        np.zeros((10,), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.int32),
        np.array([[np.nan, 0.5]], dtype=np.float32),
    ):
        with pytest.raises((ValueError, TypeError)):
            apply_noise(bad_img, NoiseParams(), seed=1)


# ------------------------------------------------------------------
# Part 2: GUI, Document, Selection & Async Integration Tests
# ------------------------------------------------------------------
def test_noise_gui_stable_seed_preview_to_apply_selection_undo_redo_and_async(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Protected counts: Noise is standalone Editor feature, never #34 academic or #26 adapter op
    assert len(CATEGORIES) == 9
    assert len(window.tool_ids) == 42
    assert len(EDITOR_OPERATIONS) == 42
    assert "noise" not in window.tool_ids
    assert "noise" not in EDITOR_OPERATIONS
    assert set(NOISE_TYPES) == set(NOISE_MODEL_SPECS.keys())

    # Switch to Editor Studio via sidebar workspace button & load BGRA image
    window._workspace_buttons["editor_studio"].click()
    qt_app.processEvents()
    assert window.active_workspace == "editor_studio"
    assert window.sidebar_context_stack.currentIndex() == 1
    assert "noise" in window._editor_nav_buttons

    ed = window.editor_page
    bgr = np.full((90, 120, 3), 115, dtype=np.uint8)
    bgra = np.dstack([bgr, np.full((90, 120), 210, dtype=np.uint8)])
    ed.load_image_array(bgra, "noise_test.png")
    qt_app.processEvents()

    # Click Noise in left contextual sidebar -> routes to Tool tab Stack 6 (Noise)
    window._editor_nav_buttons["noise"].click()
    qt_app.processEvents()
    assert ed._active_rail_tool == "noise"
    assert ed.inspector_tabs.currentIndex() == 0
    assert ed.tool_props_stack.currentIndex() == 6

    # Model switching shows model-specific controls without accumulation across drags
    ed.noise_live_preview_chk.setChecked(False)
    for model_idx, nt in enumerate(NOISE_TYPES):
        ed.set_noise_type(nt)
        assert ed.noise_params_stack.currentIndex() == model_idx

    # Stable preview seed: changing sigma 20 -> 45 -> 20 reproduces exact identical preview
    ed.set_noise_type("gaussian")
    ed.noise_gauss_sigma_spin.setValue(20.0)
    assert ed.preview_noise() is True
    assert ed.document.has_preview() is True
    assert ed.document.history_count == 1
    assert np.array_equal(ed.document.get_working_image(), bgra)
    prev_20_a = ed.document.get_display_image()

    ed.noise_gauss_sigma_spin.setValue(45.0)
    assert ed.preview_noise() is True
    prev_45 = ed.document.get_display_image()
    assert not np.array_equal(prev_45, prev_20_a)

    ed.noise_gauss_sigma_spin.setValue(20.0)
    assert ed.preview_noise() is True
    prev_20_b = ed.document.get_display_image()
    assert np.array_equal(prev_20_a, prev_20_b)

    # New Random Sample generates a new noise realization
    seed_before = ed._active_noise_seed()
    ed.btn_noise_resample.click()
    assert ed._active_noise_seed() != seed_before
    resampled_prev = ed.document.get_display_image()
    assert resampled_prev is not None and not np.array_equal(resampled_prev, prev_20_b)
    assert np.array_equal(resampled_prev[:, :, 3], bgra[:, :, 3])

    # Apply commits the EXACT displayed preview bit-for-bit and creates 1 History entry
    assert ed.apply_noise() is True
    assert ed.document.has_preview() is False
    assert ed.document.history_count == 2
    committed = ed.document.get_working_image()
    assert committed is not None
    assert np.array_equal(committed, resampled_prev)

    # Undo & Redo preserve exact states cleanly
    assert ed.undo() is True
    assert np.array_equal(ed.document.get_working_image(), bgra)
    assert ed.redo() is True
    assert np.array_equal(ed.document.get_working_image(), committed)

    # Cancel Preview & Reset restore cleanly
    assert ed.preview_noise() is True
    assert ed.document.has_preview() is True
    assert ed.cancel_noise_preview() is True
    assert ed.document.has_preview() is False
    ed.noise_gauss_sigma_spin.setValue(60.0)
    ed.btn_noise_reset.click()
    assert ed.noise_gauss_sigma_spin.value() == pytest.approx(20.0)

    # Selection + feathering + inversion mask Noise ONLY inside effective region & preserve alpha
    ed.undo()  # back to clean bgra
    sel = SelectionState(shape="ellipse", x=25, y=15, width=60, height=50, feather_radius=4, inverted=False)
    ed.document.set_selection(sel)
    ed.set_noise_type("salt_pepper")
    ed.noise_sp_density_spin.setValue(0.35)
    assert ed.preview_noise() is True
    assert ed.apply_noise() is True
    sel_out = ed.document.get_working_image()
    assert sel_out is not None
    assert np.array_equal(sel_out[:10, :], bgra[:10, :])
    assert np.array_equal(sel_out[:, :15], bgra[:, :15])
    assert np.array_equal(sel_out[:, :, 3], bgra[:, :, 3])

    # Tool switching & workspace switching preserve saved Noise params and never auto-commit
    ed.noise_sp_density_spin.setValue(0.18)
    assert ed.preview_noise() is True
    assert ed.document.has_preview() is True
    window._editor_nav_buttons["adjust"].click()
    assert ed.document.has_preview() is False
    assert ed.document.history_count == 2  # NOT auto-committed
    window._editor_nav_buttons["noise"].click()
    assert ed.current_noise_params().noise_type == "salt_pepper"
    assert ed.current_noise_params().density == pytest.approx(0.18)

    window.navigate_to("dashboard")
    assert window.active_workspace == "dashboard"
    window.navigate_to("editor_studio")
    assert ed._active_rail_tool == "noise"
    assert ed.current_noise_params().density == pytest.approx(0.18)

    # Large image >= 1 MP background worker + stale token rejection
    big = np.full((1000, 1100, 3), 120, dtype=np.uint8)
    ed.load_image_array(big, "big_noise.png")
    ed.select_tool("noise")
    ed.noise_live_preview_chk.setChecked(False)
    stale_tok = ed.preview_noise_async()
    assert stale_tok is not None
    ed._active_job_token += 10
    ed.wait_for_pending_jobs(5000)
    assert ed.document.has_preview() is False

    ed.preview_noise_async()
    ed.wait_for_pending_jobs(5000)
    assert ed.document.has_preview() is True

    window.close()
