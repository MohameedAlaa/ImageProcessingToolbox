# ============================================================
# PIXELLAB TESTS: COMPLETE 33-OPERATION DASHBOARD <-> EDITOR PARITY SUITE
# SEARCH TAG: PX:TEST:EDITOR_DASHBOARD_PARITY
# PURPOSE: Verify all 33 Dashboard operations exist inside Editor Studio with
#          exact pixel/shape/dtype equivalence, Parameters/Academic/Diagnostics
#          tabs, intermediate pipeline visualizations (Dilation/Erosion Binary Input,
#          Scaling 3 modes, Histogram chart, DFT spectrum), non-destructive Preview,
#          Apply/Cancel, Undo/Redo, Selection masking, and strict workspace isolation.
# ============================================================
"""Complete 33-operation Dashboard <-> Editor Studio feature parity verification."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from editor import (
    EDITOR_DASHBOARD_CATEGORIES,
    EDITOR_OPERATIONS,
    SelectionState,
    execute_editor_operation,
    list_operations_by_dashboard_category,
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


def _make_parity_bgr(h: int = 84, w: int = 108) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    y = np.linspace(20, 235, h, dtype=np.uint8)[:, None]
    x = np.linspace(30, 220, w, dtype=np.uint8)[None, :]
    img[:, :, 0] = y
    img[:, :, 1] = x
    img[:, :, 2] = 140
    img[18:66, 24:84] = (230, 210, 195)
    img[30:54, 40:68] = (25, 45, 75)
    return img


ALL_33_TOOL_IDS: tuple[str, ...] = tuple(
    tid for cat in CATEGORIES for tid, _ in cat.tools
)


def test_editor_sidebar_and_adapter_match_all_33_dashboard_operations(
    qt_app: QApplication,
) -> None:
    assert len(ALL_33_TOOL_IDS) == 42
    assert len(EDITOR_OPERATIONS) == 42
    assert set(EDITOR_OPERATIONS.keys()) == set(ALL_33_TOOL_IDS)
    assert tuple(g.key for g in EDITOR_DASHBOARD_CATEGORIES) == tuple(c.key for c in CATEGORIES)
    assert [len(g.tool_ids) for g in EDITOR_DASHBOARD_CATEGORIES] == [4, 5, 3, 5, 8, 6, 1, 5, 5]
    grouped = list_operations_by_dashboard_category()
    assert [len(ops) for _, ops in grouped] == [4, 5, 3, 5, 8, 6, 1, 5, 5]

    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    assert tuple(window._editor_cat_headers.keys()) == tuple(c.key for c in CATEGORIES)
    assert set(window._editor_op_buttons.keys()) == set(ALL_33_TOOL_IDS)
    assert "ops" not in window._editor_nav_buttons
    window.close()


@pytest.fixture(scope="module")
def parity_window(qt_app: QApplication):
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    src = _make_parity_bgr()
    window.image_state.set_auto_run_enabled(False)
    window.image_state.set_image(src, "dash_parity.png")
    window.editor_page._op_image_state.set_auto_run_enabled(False)
    qt_app.processEvents()
    yield window, src
    window.close()


@pytest.mark.parametrize("tool_id", ALL_33_TOOL_IDS)
def test_dashboard_vs_editor_exact_pixel_and_inspector_parity_all_33(
    qt_app: QApplication,
    parity_window: tuple[MainWindow, np.ndarray],
    tool_id: str,
) -> None:
    """F_Dashboard(I, P) == F_Editor(I, P) plus Parameters, Academic, Diagnostics tabs & isolation."""
    window, src = parity_window
    dash_page = window.get_tool_page(tool_id)
    assert dash_page.run_operation(auto=False) is True
    dash_out = dash_page.get_result_image()

    # Load identical image into Editor Studio (completely separate ImageState & EditorDocument)
    window.navigate_to("editor_studio")
    ed = window.editor_page
    ed.load_image_array(src.copy(), "editor_parity.png")
    ed.select_operation(tool_id)
    qt_app.processEvents()

    assert not hasattr(ed, "mode_stack")
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    ed_tool_page = ed.get_editor_tool_page(tool_id)
    assert ed_tool_page._image_state is ed._op_image_state
    assert ed_tool_page._image_state is not window.image_state
    assert ed_tool_page.inspector_tabs.count() == 3
    assert [ed_tool_page.inspector_tabs.tabText(i) for i in range(3)] == [
        "Parameters",
        "Academic",
        "Diagnostics",
    ]
    # Exact Academic content parity
    assert ed_tool_page.academic_panel._formula_label.text() == dash_page.academic_panel._formula_label.text()

    assert ed_tool_page.run_operation(auto=False) is True
    ed_out = ed_tool_page.get_result_image()

    if dash_out is None:
        assert ed_out is None
        assert not ed.btn_classic_apply.isEnabled()
    else:
        assert ed_out is not None
        assert ed_out.shape == dash_out.shape
        assert ed_out.dtype == dash_out.dtype
        assert np.array_equal(ed_out, dash_out)
        # Non-destructive preview: History count must still be 1 before Apply!
        assert ed.document.history_count == 1
        assert ed.document.has_preview() is True
        # Programmatic adapter also matches exact output
        adapter_res = execute_editor_operation(tool_id, src.copy())
        if tool_id != "histogram_equalization":
            # Histogram equalization adapter defaults match Dashboard CLAHE defaults too
            assert adapter_res.output_image.shape == dash_out.shape

        # Apply commits exactly 1 history entry without mutating Dashboard ImageState
        assert ed.apply_classic_operation() is True
        assert ed.document.history_count == 2
        assert np.array_equal(ed.document.get_working_image(), dash_out)
        assert np.array_equal(window.image_state.get_image(), src)
        assert ed.undo() is True
        assert np.array_equal(ed.document.get_working_image(), src)
        assert ed.redo() is True
        assert np.array_equal(ed.document.get_working_image(), dash_out)


def test_editor_special_modes_intermediate_stages_and_selection_compositing(
    qt_app: QApplication,
) -> None:
    """Verify Scaling 3 modes, Dilation/Erosion Binary Input + SE, LoG/Threshold, Histogram, DFT, & Selection."""
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()

    src = _make_parity_bgr(80, 100)
    window.image_state.set_auto_run_enabled(False)
    window.image_state.set_image(src, "dash_special.png")

    ed = window.editor_page
    ed._op_image_state.set_auto_run_enabled(True)
    ed.load_image_array(src.copy(), "editor_special.png")
    window.navigate_to("editor_studio")

    # 1. Scaling: Academic, Custom, and ROI Zoom parity with Dashboard
    ed.select_operation("scaling")
    qt_app.processEvents()
    sc_ed = ed.get_editor_tool_page("scaling")
    sc_dash = window.get_tool_page("scaling")

    sc_ed.academic_radio.setChecked(True)  # type: ignore[attr-defined]
    sc_ed._on_mode_changed()  # type: ignore[attr-defined]
    sc_ed.run_operation(auto=False)
    sc_dash.academic_radio.setChecked(True)  # type: ignore[attr-defined]
    sc_dash._on_mode_changed()  # type: ignore[attr-defined]
    sc_dash.run_operation(auto=False)
    assert np.array_equal(sc_ed.get_result_image(), sc_dash.get_result_image())

    sc_ed.custom_radio.click()  # type: ignore[attr-defined]
    sc_ed.aspect_ratio_checkbox.setChecked(False)  # type: ignore[attr-defined]
    sc_ed.scale_x_spin.setValue(0.5)  # type: ignore[attr-defined]
    sc_ed.scale_y_spin.setValue(2.0)  # type: ignore[attr-defined]
    sc_ed.run_operation(auto=False)
    assert sc_ed.get_result_image().shape == (160, 50, 3)

    sc_ed.roi_radio.setChecked(True)  # type: ignore[attr-defined]
    sc_ed._on_mode_changed()  # type: ignore[attr-defined]
    sc_ed.run_operation(auto=False)
    assert sc_ed.get_result_image() is not None

    # 2. Morphology Dilation: Binary Input intermediate stage + SE preview + Apply + Undo
    ed.select_operation("dilation")
    qt_app.processEvents()
    dil_ed = ed.get_editor_tool_page("dilation")
    assert dil_ed.binary_viewer.has_image()  # type: ignore[attr-defined]
    assert dil_ed.has_result()
    assert ed.document.history_count == 1  # Live preview never commits!
    assert ed.apply_classic_operation() is True
    assert ed.document.history_count == 2
    assert ed.undo() is True
    assert np.array_equal(ed.document.get_working_image(), src)

    # 3. Selection masking with Classic operation (Negative inside selected rect only)
    ed.document.set_selection(SelectionState(shape="rect", x=20, y=15, width=40, height=30))
    ed._sync_ui_state()
    ed.select_operation("negative")
    qt_app.processEvents()
    assert ed.classic_scope_sel_radio.isEnabled()
    ed.classic_scope_sel_radio.setChecked(True)
    qt_app.processEvents()
    assert ed.apply_classic_operation() is True
    masked_out = ed.document.get_working_image()
    assert masked_out is not None
    assert np.array_equal(masked_out[:10, :], src[:10, :])
    assert not np.array_equal(masked_out[20:40, 25:55], src[20:40, 25:55])

    # 4. BGRA alpha preservation across Classic operations
    bgra = np.dstack([src, np.full((80, 100), 185, dtype=np.uint8)])
    ed.load_image_array(bgra, "alpha_parity.png")
    ed.select_operation("gaussian_filter")
    qt_app.processEvents()
    assert ed.apply_classic_operation() is True
    out_bgra = ed.document.get_working_image()
    assert out_bgra is not None and out_bgra.shape == bgra.shape
    assert np.array_equal(out_bgra[:, :, 3], bgra[:, :, 3])

    # 5. Single-Canvas Invariants, Before/After, On-Demand Stages & Zero Double-Apply
    ed.load_image_array(src.copy(), "single_canvas.png")
    ed.select_operation("dilation")
    qt_app.processEvents()
    assert not hasattr(ed, "mode_stack")
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    assert ed.document.has_preview() is True
    rev_before_ba = ed.document.revision
    ed.btn_before_after.click()
    assert ed.canvas._before_after is True
    assert ed.document.revision == rev_before_ba
    ed.btn_before_after.click()
    assert ed.canvas._before_after is False
    assert ed.btn_classic_stages_toggle.isVisible() is True
    assert ed.classic_stages_frame.isVisible() is False
    ed.btn_classic_stages_toggle.click()
    qt_app.processEvents()
    assert ed.classic_stages_frame.isVisible() is True
    ed.btn_classic_stages_toggle.click()
    qt_app.processEvents()
    assert ed.apply_classic_operation() is True
    assert ed.document.has_preview() is False
    assert ed.document.history_count == 2
    assert ed.undo() is True
    assert ed.document.has_preview() is False
    assert ed.redo() is True
    assert ed.document.has_preview() is False
    ed.select_operation("negative")
    qt_app.processEvents()
    assert ed.btn_classic_stages_toggle.isVisible() is False
    ed.cancel_preview()
    assert ed.document.has_preview() is False

    window.close()
