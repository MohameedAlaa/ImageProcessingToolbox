# ============================================================
# PIXELLAB TESTS: 18-LAB ACADEMIC COVERAGE & GUI PARITY SUITE
# SEARCH TAG: PX:TEST:LABS_COVERAGE
# PURPOSE: Verify Lab 02-18 algorithm upgrades and GUI interactions end-to-end.
# ============================================================
"""Regression tests for 18-Lab academic coverage gaps and upgraded GUI pages."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from operations.basics import image_info, min_max_intensity
from operations.geometry import scaling
from operations.histogram import histogram_calculation
from operations.intensity import gray_level_slicing
from operations.morphology import dilation, erosion, structuring_element
from operations.segmentation import threshold_segmentation
from operations.smoothing import gaussian_filter, max_filter, median_filter, min_filter
from ui.main_window import MainWindow


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_lab02_image_info_reports_size_bytes_and_opencv_depth() -> None:
    bgr = np.zeros((24, 40, 3), dtype=np.uint8)
    info = image_info.apply(bgr)
    assert info["size_bytes"] == 24 * 40 * 3
    assert info["opencv_depth"] == 0
    assert info["opencv_depth_label"] == "CV_8U"


def test_lab03_min_max_reports_dynamic_range() -> None:
    gray = np.array([[25, 100], [180, 215]], dtype=np.uint8)
    res = min_max_intensity.apply(gray)
    assert res["min_intensity"] == 25
    assert res["max_intensity"] == 215
    assert res["dynamic_range"] == 190


def test_lab04_scaling_roi_zoom_and_odd_truncation() -> None:
    img = np.arange(55 * 71, dtype=np.uint8).reshape(55, 71)
    zoomed = scaling.zoom_image(img, xzoom=2.0, yzoom=2.0, fx=2.0, fy=2.0)
    # Matches int(rows // 2) = 27, int(cols // 2) = 35 -> doubled to 54 x 70
    assert zoomed.shape == (54, 70)

    asym = scaling.apply(
        img,
        mode=scaling.MODE_ROI_ZOOM,
        scale_x=1.5,
        scale_y=2.0,
        roi_div_x=2.0,
        roi_div_y=2.0,
    )
    dims = scaling.predict_output_dimensions(
        55, 71, mode=scaling.MODE_ROI_ZOOM, scale_x=1.5, scale_y=2.0, roi_div_x=2.0, roi_div_y=2.0
    )
    assert dims["crop_width"] == 35
    assert dims["crop_height"] == 27
    assert asym.shape == (dims["output_height"], dims["output_width"]) == (54, 52)


def test_lab05_detect_object_highlights_ge_threshold_and_preserves_below() -> None:
    gray = np.array([[10, 149, 150, 200, 255]], dtype=np.uint8)
    snap = gray.copy()
    det = histogram_calculation.detect_object(gray)

    assert det["threshold"] == 150
    out = det["output_image"]
    assert np.array_equal(out, np.array([[10, 149, 255, 255, 255]], dtype=np.uint8))
    assert det["highlighted_pixels"] == 3
    assert det["detected"] is True
    assert np.array_equal(gray, snap)

    low_det = histogram_calculation.detect_object(np.full((8, 8), 80, dtype=np.uint8), threshold=150)
    assert low_det["detected"] is False
    assert np.all(low_det["output_image"] == 80)


def test_lab11_gray_level_slicing_preserve_and_suppress_modes() -> None:
    assert gray_level_slicing.DEFAULT_LOWER == 100
    assert gray_level_slicing.DEFAULT_UPPER == 200

    arr = np.array([[50, 100, 101, 150, 199, 200, 240]], dtype=np.uint8)
    pres = gray_level_slicing.apply(arr)
    assert np.array_equal(pres, np.array([[50, 100, 255, 255, 255, 200, 240]], dtype=np.uint8))

    supp = gray_level_slicing.apply(arr, mode=gray_level_slicing.MODE_SUPPRESS, outside_value=15)
    assert np.array_equal(supp, np.array([[15, 15, 255, 255, 255, 15, 15]], dtype=np.uint8))


def test_gui_18_labs_controls_and_outputs(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    window.image_state.set_auto_run_enabled(False)

    img = np.full((64, 80, 3), 90, dtype=np.uint8)
    img[10:30, 10:35] = (180, 180, 180)
    img[40:55, 45:70] = (10, 20, 30)
    window.image_state.set_image(img, "labs18_gui.png")
    qt_app.processEvents()

    # Gaussian 3x3 / 16
    window.navigate_to("gaussian_filter")
    g_page = window.get_tool_page("gaussian_filter")
    assert g_page.run_operation() is True
    assert np.array_equal(g_page.get_result_image(), gaussian_filter.apply(img))

    # Median Academic + Legacy OpenCV preset
    window.navigate_to("median_filter")
    med_page = window.get_tool_page("median_filter")
    assert med_page.run_operation() is True
    assert np.array_equal(med_page.get_result_image(), median_filter.apply(img, ksize=3))
    med_page.legacy_preset_button.click()  # type: ignore[attr-defined]
    assert med_page.ksize_combo.currentData() == 7  # type: ignore[attr-defined]
    assert med_page.opencv_checkbox.isChecked()  # type: ignore[attr-defined]
    assert med_page.run_operation() is True
    assert np.array_equal(
        med_page.get_result_image(),
        median_filter.apply(img, ksize=7, mode=median_filter.MODE_OPENCV),
    )

    # Min / Max
    window.navigate_to("min_filter")
    min_p = window.get_tool_page("min_filter")
    assert min_p.run_operation() is True
    assert np.array_equal(min_p.get_result_image(), min_filter.apply(img))

    window.navigate_to("max_filter")
    max_p = window.get_tool_page("max_filter")
    assert max_p.run_operation() is True
    assert np.array_equal(max_p.get_result_image(), max_filter.apply(img))

    # Histogram Bright Object Detection preserves pixels < 150
    window.navigate_to("histogram_calculation")
    h_page = window.get_tool_page("histogram_calculation")
    h_page.detect_checkbox.setChecked(True)  # type: ignore[attr-defined]
    assert h_page.run_operation() is True
    h_out = h_page.get_result_image()
    assert np.array_equal(h_out, histogram_calculation.detect_object(img, 150)["output_image"])
    assert 90 in np.unique(h_out)
    h_page.reset_parameters()
    assert not h_page.detect_checkbox.isChecked()  # type: ignore[attr-defined]

    # Scaling ROI Zoom
    window.navigate_to("scaling")
    s_page = window.get_tool_page("scaling")
    s_page.roi_radio.setChecked(True)  # type: ignore[attr-defined]
    s_page._on_mode_changed()  # type: ignore[attr-defined]
    s_page.aspect_ratio_checkbox.setChecked(False)  # type: ignore[attr-defined]
    s_page.scale_x_spin.setValue(2.0)  # type: ignore[attr-defined]
    s_page.scale_y_spin.setValue(2.0)  # type: ignore[attr-defined]
    s_page.roi_div_x_spin.setValue(2.0)  # type: ignore[attr-defined]
    s_page.roi_div_y_spin.setValue(2.0)  # type: ignore[attr-defined]
    assert s_page.run_operation() is True
    assert s_page.get_result_image().shape == (64, 80, 3)  # type: ignore[union-attr]

    # Gray Level Slicing Preserve & Suppress
    window.navigate_to("gray_level_slicing")
    gl_page = window.get_tool_page("gray_level_slicing")
    gl_page.mode_combo.setCurrentIndex(1)  # type: ignore[attr-defined]
    gl_page.outside_spin.setValue(10)  # type: ignore[attr-defined]
    assert gl_page.run_operation() is True
    assert np.array_equal(
        gl_page.get_result_image(),
        gray_level_slicing.apply(img, mode="suppress", outside_value=10),
    )

    # Power Gamma presets & DFT presets
    window.navigate_to("power_gamma")
    pg_page = window.get_tool_page("power_gamma")
    pg_page.gamma_preset_buttons[0.5].click()  # type: ignore[attr-defined]
    assert pg_page.exp_spin.value() == pytest.approx(0.5)  # type: ignore[attr-defined]

    window.navigate_to("ideal_low_pass_dft")
    dft_page = window.get_tool_page("ideal_low_pass_dft")
    # On 64x80 image, max_radius is clamped to min(m, n)//2
    dft_page.d0_preset_buttons[100].click()  # type: ignore[attr-defined]
    assert dft_page.d0_spin.value() == dft_page.d0_spin.maximum()  # type: ignore[attr-defined]

    large_img = np.full((256, 256, 3), 120, dtype=np.uint8)
    window.image_state.set_image(large_img, "labs18_large.png")
    qt_app.processEvents()
    dft_page.d0_preset_buttons[100].click()  # type: ignore[attr-defined]
    assert dft_page.d0_spin.value() == 100  # type: ignore[attr-defined]
    dft_page.d0_preset_buttons[30].click()  # type: ignore[attr-defined]
    assert dft_page.d0_spin.value() == 30  # type: ignore[attr-defined]
    window.image_state.set_image(img, "labs18_gui.png")
    qt_app.processEvents()

    # Morphology Legacy preset T=50 & Segmentation default T=128
    window.navigate_to("dilation")
    d_page = window.get_tool_page("dilation")
    assert d_page.threshold_spin.value() == structuring_element.DEFAULT_THRESHOLD == 128  # type: ignore[attr-defined]
    d_page.legacy_preset_button.click()  # type: ignore[attr-defined]
    assert d_page.threshold_spin.value() == 50  # type: ignore[attr-defined]

    assert erosion.apply_detailed(img)["threshold"] == 128
    assert threshold_segmentation.DEFAULT_THRESHOLD == 128

    window.close()
