# ============================================================
# PIXELLAB TESTS: PYSIDE6 GUI INTEGRATION SUITE
# SEARCH TAG: PX:TEST:GUI_INTEGRATION
# PURPOSE: Verify MainWindow navigation, all 25 tool pages, Reset, and gray_image.jpg save.
# ============================================================
"""PySide6 GUI integration tests covering MainWindow, Dashboard, and all 25 tools."""

from __future__ import annotations

import os
from pathlib import Path
import struct

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFrame, QMessageBox, QScrollArea

from core.image_io import load_image, save_image
from ui.main_window import MainWindow
from ui.pages.dashboard_page import CATEGORIES
from ui.styles.theme import build_stylesheet
from ui.widgets.branding import branding_asset_path

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(build_stylesheet())
    return app


def _make_sample_bgr() -> np.ndarray:
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    img[:, :, 0] = 40
    img[:, :, 1] = 150
    img[:, :, 2] = 210
    img[20:80, 30:90] = (90, 180, 240)
    img[0, 0] = (10, 20, 30)
    return img


def test_all_categories_and_tools_registered(qt_app: QApplication) -> None:
    window = MainWindow()
    assert len(CATEGORIES) == 9
    assert len(window.tool_ids) == 42
    assert any(cat.key == "frequency_domain" and cat.title == "Frequency Domain" for cat in CATEGORIES)
    assert any(cat.key == "morphology" and cat.title == "Morphological Operations" for cat in CATEGORIES)
    assert any(cat.key == "segmentation" and cat.title == "Segmentation" for cat in CATEGORIES)
    for new_tid in (
        "gaussian_filter",
        "median_filter",
        "min_filter",
        "max_filter",
        "dilation",
        "erosion",
        "log_segmentation",
        "threshold_segmentation",
    ):
        assert new_tid in window.tool_ids

    # Operations disabled before loading an image
    for tid in window.tool_ids:
        page = window.get_tool_page(tid)
        assert not page.run_btn.isEnabled()
        assert not page.save_btn.isEnabled()

    window.close()


def test_full_gui_workflow_color_and_grayscale(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    sample_bgr = _make_sample_bgr()
    sample_path = tmp_path / "sample.png"
    save_image(sample_bgr, sample_path)

    assert window.load_image_from_path(sample_path)
    original_snapshot = window.image_state.get_image()
    assert original_snapshot is not None

    # Navigate and execute all 25 tools on color image
    for tid in window.tool_ids:
        window.navigate_to(tid)
        page = window.get_tool_page(tid)
        assert page.run_btn.isEnabled()
        assert page.run_operation() is True

        if tid != "image_info":
            assert page.has_result()
            assert page.save_btn.isEnabled()
            assert page.processed_viewer.has_image()

        # Verify original image remains untouched
        assert np.array_equal(window.image_state.get_image(), original_snapshot)

    # Verify parameter modification + Reset on representative pages
    rot_page = window.get_tool_page("rotation")
    rot_page.angle_spin.setValue(90.0)  # type: ignore[attr-defined]
    rot_page.reset_parameters()
    assert rot_page.angle_spin.value() == 45.0  # type: ignore[attr-defined]

    slice_page = window.get_tool_page("gray_level_slicing")
    slice_page.lower_spin.setValue(50)  # type: ignore[attr-defined]
    slice_page.upper_spin.setValue(150)  # type: ignore[attr-defined]
    slice_page.reset_parameters()
    assert slice_page.lower_spin.value() == 100  # type: ignore[attr-defined]  # Lab 11 default A
    assert slice_page.upper_spin.value() == 200  # type: ignore[attr-defined]

    # Verify saving Grayscale Conversion output as gray_image.jpg
    gray_page = window.get_tool_page("grayscale_conversion")
    window.navigate_to("grayscale_conversion")
    gray_page.run_operation()
    out_file = tmp_path / "gray_image.jpg"
    saved = gray_page.save_result_to_path(out_file)
    assert saved.is_file()
    reloaded = load_image(saved)
    assert reloaded.ndim == 2

    # Also test running tools on a pure grayscale image
    gray_input = np.full((64, 64), 120, dtype=np.uint8)
    gray_input[16:48, 16:48] = 170
    window.image_state.set_image(gray_input, "memory_gray.png")
    for tid in ("image_info", "min_max_intensity", "histogram_equalization", "combined_edges"):
        window.navigate_to(tid)
        assert window.get_tool_page(tid).run_operation() is True

    window.close()


def test_scaling_dual_modes_aspect_lock_and_no_horizontal_overflow(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1180, 740)
    window.show()
    qt_app.processEvents()

    # Load 1267x660 image matching real-world screenshot dimensions
    wide_img = np.zeros((660, 1267, 3), dtype=np.uint8)
    wide_img[:330, :633] = (20, 180, 240)
    window.image_state.set_image(wide_img, "wide_sample.png")
    window.navigate_to("scaling")
    qt_app.processEvents()

    scale_page = window.get_tool_page("scaling")
    # 1. Academic Mode (default): fixed top-left half crop (633x330) -> 1266x660
    assert scale_page.academic_radio.isChecked()  # type: ignore[attr-defined]
    assert not scale_page.custom_controls_widget.isEnabled()  # type: ignore[attr-defined]
    assert "633 × 330" in scale_page._prediction_label.text()  # type: ignore[attr-defined]
    assert "1266 × 660" in scale_page._prediction_label.text()  # type: ignore[attr-defined]
    assert scale_page.run_operation() is True
    assert scale_page.get_result_image().shape == (660, 1266, 3)  # type: ignore[union-attr]

    # 2. Custom Mode with Maintain Aspect Ratio ON (default) and bounds [0.25, 4.0]
    scale_page.custom_radio.click()  # type: ignore[attr-defined]
    qt_app.processEvents()
    assert scale_page.custom_controls_widget.isEnabled()  # type: ignore[attr-defined]
    assert scale_page.aspect_ratio_checkbox.isChecked()  # type: ignore[attr-defined]
    assert scale_page.scale_x_spin.minimum() == 0.25  # type: ignore[attr-defined]
    assert scale_page.scale_x_spin.maximum() == 4.0  # type: ignore[attr-defined]
    assert scale_page.scale_y_spin.minimum() == 0.25  # type: ignore[attr-defined]
    assert scale_page.scale_y_spin.maximum() == 4.0  # type: ignore[attr-defined]

    scale_page.scale_x_spin.setValue(0.25)  # type: ignore[attr-defined]
    assert scale_page.scale_y_spin.value() == 0.25  # type: ignore[attr-defined]
    assert "317 × 165" in scale_page._prediction_label.text()  # type: ignore[attr-defined]
    assert scale_page.run_operation() is True
    assert scale_page.get_result_image().shape == (165, 317, 3)  # type: ignore[union-attr]

    # 3. Custom Mode with Maintain Aspect Ratio OFF -> independent X and Y
    scale_page.aspect_ratio_checkbox.setChecked(False)  # type: ignore[attr-defined]
    scale_page.scale_x_spin.setValue(0.50)  # type: ignore[attr-defined]
    scale_page.scale_y_spin.setValue(2.00)  # type: ignore[attr-defined]
    assert scale_page.scale_x_spin.value() == 0.50  # type: ignore[attr-defined]
    assert scale_page.scale_y_spin.value() == 2.00  # type: ignore[attr-defined]
    assert "634 × 1320" in scale_page._prediction_label.text()  # type: ignore[attr-defined]
    assert scale_page.run_operation() is True
    assert scale_page.get_result_image().shape == (1320, 634, 3)  # type: ignore[union-attr]

    # 4. Reset restores Academic Mode and default 1.00 locked controls
    scale_page.reset_parameters()
    assert scale_page.academic_radio.isChecked()  # type: ignore[attr-defined]
    assert scale_page.aspect_ratio_checkbox.isChecked()  # type: ignore[attr-defined]
    assert scale_page.scale_x_spin.value() == 1.0  # type: ignore[attr-defined]
    assert scale_page.scale_y_spin.value() == 1.0  # type: ignore[attr-defined]

    # 5. Verify zero horizontal overflow at minimum width 1180x740
    qt_app.processEvents()
    viewport_w = scale_page.scroll_area.viewport().width()
    assert scale_page.save_btn.geometry().right() <= viewport_w
    assert scale_page.processed_viewer.geometry().right() <= viewport_w
    assert scale_page.academic_panel.geometry().right() <= viewport_w

    window.close()


def test_official_branding_assets_and_dashboard_layout(qt_app: QApplication) -> None:
    logo_path = branding_asset_path("pixellab_logo.png")
    icon_png_path = branding_asset_path("pixellab_icon.png")
    icon_ico_path = branding_asset_path("pixellab_icon.ico")
    assert logo_path.is_file()
    assert icon_png_path.is_file()
    assert icon_ico_path.is_file()

    data = icon_ico_path.read_bytes()
    reserved, ico_type, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, ico_type) == (0, 1)
    ico_sizes = [
        (
            256 if struct.unpack_from("<BB", data, 6 + idx * 16)[0] == 0 else struct.unpack_from("<BB", data, 6 + idx * 16)[0],
            256 if struct.unpack_from("<BB", data, 6 + idx * 16)[1] == 0 else struct.unpack_from("<BB", data, 6 + idx * 16)[1],
        )
        for idx in range(count)
    ]
    for req in ((16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)):
        assert req in ico_sizes

    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1380, 860)
    window.show()
    qt_app.processEvents()

    assert not window.windowIcon().isNull()
    header_px = window.header_brand_icon.pixmap()
    assert header_px is not None and not header_px.isNull()
    dash_px = window.dashboard_page.brand_logo_label.pixmap()
    assert dash_px is not None and not dash_px.isNull()

    scroll = window.dashboard_page.findChild(QScrollArea)
    assert scroll is not None
    assert scroll.widget().width() <= scroll.viewport().width()

    wide_img = np.zeros((660, 1267, 3), dtype=np.uint8)
    window.image_state.set_image(wide_img, "wide_dashboard_check.png")
    qt_app.processEvents()
    preview_card = window.dashboard_page._preview_card
    assert preview_card._title_label.width() >= preview_card._title_label.sizeHint().width()
    assert preview_card._meta_label.width() >= preview_card._meta_label.sizeHint().width()

    window.resize(1180, 740)
    qt_app.processEvents()
    hero_card = window.dashboard_page.findChild(QFrame, "HeroCard")
    assert hero_card is not None
    assert hero_card.minimumSizeHint().width() + 40 <= scroll.viewport().width()

    window.close()


def test_studio_shell_search_comparison_inspector_and_responsive_resolutions(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    sample = _make_sample_bgr()
    window.image_state.set_image(sample, "studio_sample.png")

    # 1. Collapsible left sidebar + live inline tool filter
    assert not window.sidebar_collapsed
    window.toggle_sidebar()
    assert window.sidebar_collapsed
    assert window.sidebar_frame.width() == window.COLLAPSED_SIDEBAR_WIDTH
    window.toggle_sidebar()
    assert not window.sidebar_collapsed
    assert window.sidebar_frame.width() == window.EXPANDED_SIDEBAR_WIDTH

    window.sidebar_search_input.setText("sobel")
    qt_app.processEvents()
    assert not window._nav_buttons["sobel_horizontal"].isHidden()
    assert not window._nav_buttons["sobel_vertical"].isHidden()
    assert window._nav_buttons["rotation"].isHidden()
    window.sidebar_search_input.clear()
    qt_app.processEvents()
    assert not window._nav_buttons["rotation"].isHidden()

    # 2. Ctrl+K Quick Tool Search palette matches by name and keyword; disable Auto Run to test manual Run CTA
    window.image_state.set_auto_run_enabled(False)
    matches = window._search_dialog.filter_entries("gamma")
    assert any(m.tool_id == "power_gamma" for m in matches)
    window._search_dialog._apply_filter("combined")
    assert window._search_dialog.activate_current()
    assert window._active_key == "combined_edges"

    # 3. Run tool -> header Export enables, Diagnostics & ComparisonCanvas modes work
    edges_page = window.get_tool_page("combined_edges")
    assert not window.header_save_btn.isEnabled()
    assert edges_page.run_operation() is True
    assert window.header_save_btn.isEnabled()
    assert edges_page.inspector_tabs.count() == 3

    edges_page.comparison_canvas.set_view_mode("original")
    assert not edges_page.original_viewer.isHidden()
    assert edges_page.processed_viewer.isHidden()
    edges_page.comparison_canvas.set_view_mode("processed")
    assert edges_page.original_viewer.isHidden()
    assert not edges_page.processed_viewer.isHidden()
    edges_page.comparison_canvas.set_view_mode("side_by_side")
    assert not edges_page.original_viewer.isHidden()
    assert not edges_page.processed_viewer.isHidden()

    # Toggle right Inspector visibility cleanly
    edges_page.set_inspector_visible(False)
    assert edges_page.inspector_panel.isHidden()
    edges_page.set_inspector_visible(True)
    assert not edges_page.inspector_panel.isHidden()

    # 4. Verify zero horizontal overflow across ALL 33 tool pages + Dashboard at all 4 resolutions
    resolutions = [(1180, 740), (1366, 768), (1600, 900), (1920, 1080)]
    check_pages = ["dashboard", *window.tool_ids]
    for w, h in resolutions:
        window.resize(w, h)
        window.show()
        for page_key in check_pages:
            window.navigate_to(page_key)
            qt_app.processEvents()
            page_widget = window.dashboard_page if page_key == "dashboard" else window.get_tool_page(page_key)
            sa = page_widget.scroll_area  # type: ignore[attr-defined]
            assert sa.widget().width() <= sa.viewport().width(), (
                f"{page_key} overflowed horizontally at {w}x{h}: "
                f"{sa.widget().width()} > {sa.viewport().width()}"
            )
            if page_key != "dashboard":
                tool_page = window.get_tool_page(page_key)
                tab_bar = tool_page.inspector_tabs.tabBar()
                assert tab_bar.tabRect(2).right() <= tool_page.inspector_tabs.width(), (
                    f"{page_key} inspector Diagnostics tab clipped at {w}x{h}: "
                    f"{tab_bar.tabRect(2).right()} > {tool_page.inspector_tabs.width()}"
                )

    window.close()


def test_frequency_domain_ideal_low_pass_gui_workflow(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modal_calls: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda _parent, title, _text: modal_calls.append(title) or QMessageBox.StandardButton.Ok),
    )

    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()

    # 1. Frequency Domain appears in sidebar navigation and search finds Ideal Low-Pass Filter
    assert "ideal_low_pass_dft" in window._nav_buttons
    matches = window._search_dialog.filter_entries("ideal low")
    assert any(m.tool_id == "ideal_low_pass_dft" for m in matches)

    # 2. Navigate via Search & verify controls disabled before loading image
    window.image_state.set_auto_run_enabled(False)
    window._search_dialog._apply_filter("ideal low")
    assert window._search_dialog.activate_current()
    assert window._active_key == "ideal_low_pass_dft"

    dft_page = window.get_tool_page("ideal_low_pass_dft")
    assert not dft_page.run_btn.isEnabled()
    assert not dft_page.d0_slider.isEnabled()  # type: ignore[attr-defined]
    assert not dft_page.d0_spin.isEnabled()  # type: ignore[attr-defined]

    # Running without an image shows info dialog and returns False cleanly without crashing
    assert dft_page.run_operation() is False
    assert modal_calls == ["No Image Loaded"]

    # 3. Load a high-contrast patterned image -> Prepare Spectrum executes forward DFT ONCE
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[20:100, 30:130] = (232, 96, 40)
    img[::6, :] = 240
    sample_path = tmp_path / "dft_input.png"
    save_image(img, sample_path)
    assert window.load_image_from_path(sample_path)
    qt_app.processEvents()

    assert dft_page.run_btn.isEnabled()
    assert not dft_page.d0_slider.isEnabled()  # type: ignore[attr-defined]

    assert dft_page.run_operation() is True
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]
    assert dft_page.d0_slider.isEnabled()  # type: ignore[attr-defined]
    assert dft_page.d0_spin.isEnabled()  # type: ignore[attr-defined]
    assert dft_page.spectrum_before_viewer.has_image()  # type: ignore[attr-defined]
    assert dft_page.spectrum_centered_viewer.has_image()  # type: ignore[attr-defined]
    assert dft_page.mask_viewer.has_image()  # type: ignore[attr-defined]
    assert dft_page.filtered_spectrum_viewer.has_image()  # type: ignore[attr-defined]
    assert dft_page.processed_viewer.has_image()

    first_out = dft_page.get_result_image()
    assert first_out is not None and first_out.shape == (120, 160, 3)

    # 4. Adjusting D0 slider/spinbox syncs both controls and REUSES cached forward DFT
    dft_page.d0_slider.setValue(8)  # type: ignore[attr-defined]
    assert dft_page.d0_spin.value() == 8  # type: ignore[attr-defined]
    qt_app.processEvents()
    dft_page._debounce_timer.stop()  # type: ignore[attr-defined]
    dft_page._apply_from_cache()  # type: ignore[attr-defined]
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]
    updated_out = dft_page.get_result_image()
    assert updated_out is not None and not np.array_equal(first_out, updated_out)

    # Reset restores default D0 = 30 without re-running forward DFT
    dft_page.reset_parameters()
    assert dft_page.d0_spin.value() == 30  # type: ignore[attr-defined]
    assert dft_page.d0_slider.value() == 30  # type: ignore[attr-defined]
    assert dft_page._prepare_count == 1  # type: ignore[attr-defined]

    # 5. Save Result writes valid color image to disk
    out_file = tmp_path / "dft_filtered.png"
    saved = dft_page.save_result_to_path(out_file)
    assert saved.is_file()
    reloaded = load_image(saved)
    assert reloaded.shape == (120, 160, 3)

    # Academic Grayscale option (uncheck Preserve Color) produces 2D grayscale output
    dft_page.preserve_color_checkbox.setChecked(False)  # type: ignore[attr-defined]
    assert dft_page.run_operation() is True
    gray_mode_out = dft_page.get_result_image()
    assert gray_mode_out is not None and gray_mode_out.shape == (120, 160)

    # 6. Loading a different image invalidates previous DFT cache and disables radius controls
    other = np.full((64, 64), 100, dtype=np.uint8)
    window.image_state.set_image(other, "other_gray.png")
    qt_app.processEvents()
    assert dft_page._dft_context is None  # type: ignore[attr-defined]
    assert not dft_page.d0_slider.isEnabled()  # type: ignore[attr-defined]
    assert not dft_page.spectrum_before_viewer.has_image()  # type: ignore[attr-defined]
    assert not dft_page.processed_viewer.has_image()

    window.close()


def test_five_new_toolbox_pages_controls_isolation_and_outputs(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    window.image_state.set_auto_run_enabled(False)

    # Synthetic input containing distinct intensities for binary/threshold separation
    img = np.full((96, 128, 3), 25, dtype=np.uint8)
    img[20:76, 32:96] = (40, 140, 230)
    img[40:56, 54:74] = (250, 250, 250)
    window.image_state.set_image(img, "new_ops_gui.png")
    qt_app.processEvents()

    # 1. Median Filter (Lab 15 Academic Manual default ksize=3; Extended Color optional)
    window.navigate_to("median_filter")
    med_page = window.get_tool_page("median_filter")
    assert med_page.ksize_combo.currentData() == 3  # type: ignore[attr-defined]
    assert not med_page.color_mode_checkbox.isChecked()  # type: ignore[attr-defined]
    assert med_page.run_operation() is True
    assert med_page.get_result_image().ndim == 2  # type: ignore[union-attr]
    med_page.color_mode_checkbox.setChecked(True)  # type: ignore[attr-defined]
    assert med_page.run_operation() is True
    assert med_page.get_result_image().ndim == 3  # type: ignore[union-attr]
    med_page.reset_parameters()
    assert med_page.ksize_combo.currentData() == 3  # type: ignore[attr-defined]
    assert not med_page.color_mode_checkbox.isChecked()  # type: ignore[attr-defined]
    assert not med_page.opencv_checkbox.isChecked()  # type: ignore[attr-defined]

    # 2. Morphological Dilation & Erosion have independent parameters & Binary Input preview
    window.navigate_to("dilation")
    dil_page = window.get_tool_page("dilation")
    assert dil_page.threshold_spin.value() == 128  # type: ignore[attr-defined]
    assert dil_page.se_width_spin.value() == 9  # type: ignore[attr-defined]
    assert dil_page.se_height_spin.value() == 9  # type: ignore[attr-defined]
    assert dil_page.run_operation() is True
    assert dil_page.binary_viewer.has_image()  # type: ignore[attr-defined]
    dil_out = dil_page.get_result_image()

    dil_page.threshold_spin.setValue(90)  # type: ignore[attr-defined]
    window.navigate_to("erosion")
    ero_page = window.get_tool_page("erosion")
    # Independent parameter state preserved
    assert ero_page.threshold_spin.value() == 128  # type: ignore[attr-defined]
    assert ero_page.se_width_spin.value() == 9  # type: ignore[attr-defined]
    assert ero_page.run_operation() is True
    assert ero_page.binary_viewer.has_image()  # type: ignore[attr-defined]
    ero_out = ero_page.get_result_image()
    assert dil_out is not None and ero_out is not None
    assert int(np.count_nonzero(dil_out)) > int(np.count_nonzero(ero_out))

    # 3. LoG Edge-Based Segmentation
    window.navigate_to("log_segmentation")
    log_page = window.get_tool_page("log_segmentation")
    assert log_page.run_operation() is True
    acad_log = log_page.get_result_image()
    log_page.mode_combo.setCurrentIndex(1)  # type: ignore[attr-defined]
    assert log_page.run_operation() is True
    signed_log = log_page.get_result_image()
    assert acad_log is not None and signed_log is not None
    assert not np.array_equal(acad_log, signed_log)

    # 4. Threshold-Based Segmentation (Lab 18 default T=128, full range 0..255, optional Legacy T=100 0..200)
    window.navigate_to("threshold_segmentation")
    thr_page = window.get_tool_page("threshold_segmentation")
    assert thr_page.threshold_spin.value() == 128  # type: ignore[attr-defined]
    assert thr_page.threshold_slider.maximum() == 255  # type: ignore[attr-defined]
    assert thr_page.extend_range_checkbox.isChecked() is True  # type: ignore[attr-defined]
    assert thr_page.run_operation() is True
    thr_page.extend_range_checkbox.setChecked(False)  # type: ignore[attr-defined]
    assert thr_page.threshold_slider.maximum() == 200  # type: ignore[attr-defined]
    thr_page.legacy_preset_button.click()  # type: ignore[attr-defined]
    assert thr_page.threshold_spin.value() == 100  # type: ignore[attr-defined]
    assert thr_page.threshold_slider.maximum() == 200  # type: ignore[attr-defined]
    assert thr_page.run_operation() is True
    thr_page.reset_parameters()
    assert thr_page.threshold_spin.value() == 128  # type: ignore[attr-defined]
    assert thr_page.threshold_slider.maximum() == 255  # type: ignore[attr-defined]

    window.close()
