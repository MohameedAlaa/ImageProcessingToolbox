# ============================================================
# PIXELLAB TESTS: AUTO RUN EXECUTION & LAZY CACHING SUITE
# SEARCH TAG: PX:TEST:AUTO_RUN
# PURPOSE: Verify per-tool Auto Run on entry, debounced parameter updates,
#          lazy (revision, mode, tool_id, params) cache reuse, DFT context reuse,
#          manual fallback when Auto Run is disabled, and invalid-param guards.
# ============================================================
"""Automated tests for PixelLab's consistent Auto Run execution engine."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core.image_io import save_image
from operations.geometry import rotation
from ui.main_window import MainWindow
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


def _wait_until(
    qt_app: QApplication,
    predicate: Callable[[], bool],
    *,
    timeout_ms: int = 1800,
) -> bool:
    """Pump Qt events until ``predicate()`` returns True or timeout expires."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        qt_app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qt_app.processEvents()
    return predicate()


def _wait_ms(qt_app: QApplication, duration_ms: int) -> None:
    deadline = time.monotonic() + (duration_ms / 1000.0)
    while time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)


def _new_window(qt_app: QApplication) -> MainWindow:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()
    return window


def test_auto_run_enabled_by_default_and_synced_across_all_pages(
    qt_app: QApplication,
) -> None:
    window = _new_window(qt_app)
    assert window.image_state.auto_run_enabled is True

    rot_page = window.get_tool_page("rotation")
    dft_page = window.get_tool_page("ideal_low_pass_dft")
    assert rot_page.auto_run_checkbox.isChecked() is True
    assert dft_page.auto_run_checkbox.isChecked() is True
    assert rot_page.run_btn.text() == "Recalculate"
    assert dft_page.run_btn.text() == "Recalculate"

    # Disabling Auto Run on one page synchronizes ImageState and all 25 tool pages
    rot_page.auto_run_checkbox.setChecked(False)
    qt_app.processEvents()
    assert window.image_state.auto_run_enabled is False
    assert dft_page.auto_run_checkbox.isChecked() is False
    assert rot_page.run_btn.text() == "Run Now"
    assert dft_page.run_btn.text() == "Prepare & Run"

    # Re-enabling restores Recalculate mode
    dft_page.auto_run_checkbox.setChecked(True)
    qt_app.processEvents()
    assert window.image_state.auto_run_enabled is True
    assert rot_page.auto_run_checkbox.isChecked() is True
    assert rot_page.run_btn.text() == "Recalculate"

    window.close()


def test_lazy_execution_runs_active_tool_only_and_reuses_cache_on_revisit(
    qt_app: QApplication,
) -> None:
    window = _new_window(qt_app)
    window.image_state.load_rgb_sample()
    _wait_ms(qt_app, 40)

    # Loading an image on Dashboard must NOT batch-run all 25 tools
    for tid in window.tool_ids:
        assert window.get_tool_page(tid)._execution_count == 0

    # Entering a tool runs only that tool once
    window.navigate_to("traditional_filter")
    trad_page = window.get_tool_page("traditional_filter")
    assert _wait_until(qt_app, lambda: trad_page._execution_count == 1 and trad_page.has_result())

    for tid in window.tool_ids:
        if tid != "traditional_filter":
            assert window.get_tool_page(tid)._execution_count == 0

    # Entering a second tool runs only that second tool
    window.navigate_to("rotation")
    rot_page = window.get_tool_page("rotation")
    assert _wait_until(qt_app, lambda: rot_page._execution_count == 1 and rot_page.has_result())

    # Revisiting Traditional Filter with unchanged image, mode, and params reuses cache
    window.navigate_to("traditional_filter")
    _wait_ms(qt_app, 120)
    assert trad_page._execution_count == 1
    assert trad_page.has_result()
    assert trad_page.is_cache_valid() is True

    window.close()


def test_input_change_and_mode_switch_invalidate_cache_and_rerun_active_tool(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = _new_window(qt_app)
    window.image_state.load_rgb_sample()

    window.navigate_to("histogram_equalization")
    eq_page = window.get_tool_page("histogram_equalization")
    assert _wait_until(qt_app, lambda: eq_page._execution_count == 1)
    rgb_out = eq_page.get_result_image()
    assert rgb_out is not None and rgb_out.ndim == 3

    # Switching RGB -> Grayscale while active invalidates and re-runs immediately
    eq_page.input_mode_bar.btn_mode_gray.click()
    assert _wait_until(qt_app, lambda: eq_page._execution_count == 2)
    gray_out = eq_page.get_result_image()
    assert gray_out is not None and gray_out.ndim == 2

    # Move away to Dashboard, change image revision, ensure inactive eq_page stays un-run until revisited
    window.navigate_to("dashboard")
    new_img = np.full((80, 96, 3), 40, dtype=np.uint8)
    new_img[20:60, 24:72] = (50, 140, 220)
    p = tmp_path / "fresh_input.png"
    save_image(new_img, p)
    window.load_image_from_path(p)
    _wait_ms(qt_app, 100)
    assert eq_page._execution_count == 2
    assert eq_page.has_result() is False

    # Revisit triggers fresh execution against new revision
    window.navigate_to("histogram_equalization")
    assert _wait_until(qt_app, lambda: eq_page._execution_count == 3)
    new_out = eq_page.get_result_image()
    assert new_out is not None and new_out.shape == (80, 96, 3)

    window.close()


def test_debounced_parameter_updates_scaling_and_non_cumulative_rotation(
    qt_app: QApplication,
) -> None:
    window = _new_window(qt_app)
    src = np.zeros((100, 140, 3), dtype=np.uint8)
    src[20:80, 30:110] = (30, 160, 240)
    window.image_state.set_image(src, "geom_test.png")

    window.navigate_to("rotation")
    rot_page = window.get_tool_page("rotation")
    assert _wait_until(qt_app, lambda: rot_page._execution_count == 1)

    # Rapid parameter edits coalesce into a single debounced update from original source
    rot_page.angle_spin.setValue(15.0)  # type: ignore[attr-defined]
    rot_page.angle_spin.setValue(30.0)  # type: ignore[attr-defined]
    rot_page.angle_spin.setValue(90.0)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: rot_page._execution_count == 2)
    _wait_ms(qt_app, 100)
    assert rot_page._execution_count == 2
    expected_rot = rotation.apply(src, angle=90.0, scale=1.0)
    assert np.array_equal(rot_page.get_result_image(), expected_rot)

    # Scaling Custom Mode + X factor auto-executes and updates output shape cleanly
    window.navigate_to("scaling")
    scale_page = window.get_tool_page("scaling")
    assert _wait_until(qt_app, lambda: scale_page._execution_count == 1)
    assert scale_page.get_result_image().shape == (100, 140, 3)  # type: ignore[union-attr]

    scale_page.custom_radio.click()  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: scale_page._execution_count == 2)
    scale_page.scale_x_spin.setValue(0.5)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: scale_page._execution_count == 3)
    assert scale_page.get_result_image().shape == (50, 70, 3)  # type: ignore[union-attr]

    window.close()


def test_dft_auto_prepare_caches_forward_transform_across_d0_and_revisit(
    qt_app: QApplication,
) -> None:
    window = _new_window(qt_app)
    img = np.zeros((110, 140, 3), dtype=np.uint8)
    img[15:95, 25:115] = (40, 120, 235)
    img[::5, :] = 220
    window.image_state.set_image(img, "dft_autorun.png")

    window.navigate_to("ideal_low_pass_dft")
    dft_page = window.get_tool_page("ideal_low_pass_dft")
    assert _wait_until(qt_app, lambda: dft_page._prepare_count == 1 and dft_page.has_result())  # type: ignore[attr-defined]
    out_d30 = dft_page.get_result_image()
    assert out_d30 is not None and out_d30.shape == (110, 140, 3)

    # Changing D0 filters from cached forward DFT WITHOUT bumping _prepare_count
    dft_page.d0_slider.setValue(8)  # type: ignore[attr-defined]
    assert _wait_until(
        qt_app,
        lambda: dft_page.get_result_image() is not None
        and not np.array_equal(dft_page.get_result_image(), out_d30),
    )
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]

    # Navigating away and returning with D0=8 keeps _prepare_count == 1 (cache hit!)
    window.navigate_to("dashboard")
    qt_app.processEvents()
    window.navigate_to("ideal_low_pass_dft")
    _wait_ms(qt_app, 120)
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]
    assert dft_page._execution_count == 1

    # Unchecking Preserve Color invalidates forward DFT and auto-re-prepares 2D grayscale
    dft_page.preserve_color_checkbox.setChecked(False)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: dft_page._prepare_count == 2)  # type: ignore[attr-defined]
    gray_out = dft_page.get_result_image()
    assert gray_out is not None and gray_out.shape == (110, 140)

    window.close()


def test_manual_mode_and_invalid_threshold_guard_and_image_info_cache(
    qt_app: QApplication,
) -> None:
    window = _new_window(qt_app)
    window.image_state.load_rgb_sample()
    window.image_state.set_auto_run_enabled(False)

    # In manual mode, entering a page does not execute until clicking Run Now
    window.navigate_to("sobel_horizontal")
    sobel_page = window.get_tool_page("sobel_horizontal")
    _wait_ms(qt_app, 120)
    assert sobel_page._execution_count == 0
    assert not sobel_page.has_result()
    assert sobel_page.run_btn.text() == "Run Now"

    sobel_page.run_btn.click()
    qt_app.processEvents()
    assert sobel_page._execution_count == 1
    assert sobel_page.has_result()

    # Re-enable Auto Run -> navigate to GrayLevelSlicing -> invalid Lower >= Upper skips auto-run safely
    window.image_state.set_auto_run_enabled(True)
    window.navigate_to("gray_level_slicing")
    slice_page = window.get_tool_page("gray_level_slicing")
    assert _wait_until(qt_app, lambda: slice_page._execution_count == 1)

    slice_page.lower_spin.setValue(220)  # type: ignore[attr-defined]
    _wait_ms(qt_app, 130)
    assert not slice_page._threshold_warning.isHidden()  # type: ignore[attr-defined]
    assert slice_page.has_valid_parameters() is False
    assert slice_page._execution_count == 1

    slice_page.lower_spin.setValue(90)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: slice_page._execution_count == 2)
    assert slice_page._threshold_warning.isHidden()  # type: ignore[attr-defined]

    # ImageInfoPage auto-runs on entry, responds to coord change, and caches revisit
    window.navigate_to("image_info")
    info_page = window.get_tool_page("image_info")
    assert _wait_until(qt_app, lambda: info_page._execution_count == 1)
    assert info_page._meta_fields["channels"].text() != "—"  # type: ignore[attr-defined]

    info_page.row_spin.setValue(5)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: info_page._execution_count == 2)
    window.navigate_to("dashboard")
    qt_app.processEvents()
    window.navigate_to("image_info")
    _wait_ms(qt_app, 120)
    assert info_page._execution_count == 2

    # Threshold Segmentation debounced slider updates & Dilation threshold auto-run
    window.navigate_to("threshold_segmentation")
    thr_page = window.get_tool_page("threshold_segmentation")
    assert _wait_until(qt_app, lambda: thr_page._execution_count == 1)
    thr_page.threshold_slider.setValue(140)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: thr_page._execution_count == 2)

    window.navigate_to("dilation")
    dil_page = window.get_tool_page("dilation")
    assert _wait_until(qt_app, lambda: dil_page._execution_count == 1)
    dil_page.threshold_spin.setValue(90)  # type: ignore[attr-defined]
    assert _wait_until(qt_app, lambda: dil_page._execution_count == 2)

    window.close()
