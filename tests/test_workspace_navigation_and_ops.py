# ============================================================
# PIXELLAB TESTS: UNIFIED WORKSPACE NAVIGATION & PIXELLAB OPS SUITE
# SEARCH TAG: PX:TEST:WORKSPACE_NAV_AND_OPS
# PURPOSE: Verify 3 permanent workspaces, contextual sidebars, state isolation,
#          Inspector routing, Ctrl+K global search, redesigned PixelLab Ops (25),
#          and zero overflow across all 4 desktop resolutions.
# ============================================================
"""Tests for 3-workspace navigation, Inspector routing, Ctrl+K search, and Ops redesign."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from editor import (
    EDITOR_DASHBOARD_CATEGORIES,
    EDITOR_OPERATIONS,
    list_operations_by_category,
    search_editor_operations,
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


def test_three_workspace_switcher_contextual_sidebars_and_state_isolation(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # 1. Exact 3 permanent top-level workspaces + protected counts
    assert tuple(window._workspace_buttons.keys()) == (
        "dashboard",
        "editor_studio",
        "plate_recognition",
    )
    assert len(CATEGORIES) == 9
    assert len(window.tool_ids) == 33
    assert len(EDITOR_OPERATIONS) == 33

    # 2. Dashboard contextual sidebar has 9 collapsible categories & 33 tools
    assert window.active_workspace == "dashboard"
    assert window.sidebar_context_stack.currentIndex() == 0
    window.toggle_category("basics")
    assert window._nav_buttons["image_info"].isHidden()
    window.toggle_category("basics")
    assert not window._nav_buttons["image_info"].isHidden()

    # 3. Editor Studio has 3-column layout (NO duplicate left vertical tool rail inside EditorStudioPage)
    window._workspace_buttons["editor_studio"].click()
    qt_app.processEvents()
    assert window.active_workspace == "editor_studio"
    assert window.sidebar_context_stack.currentIndex() == 1
    assert window.stack.currentWidget() is window.editor_page
    assert set(window._editor_nav_buttons.keys()) == {
        "pan",
        "select",
        "crop",
        "rotate",
        "flip",
        "resize",
        "adjust",
        "noise",
    }
    assert "ops" not in window._editor_nav_buttons
    assert window.editor_page.tool_rail_buttons == window._editor_nav_buttons
    assert len(window._editor_op_buttons) == 33
    assert window.editor_page.op_nav_buttons == window._editor_op_buttons
    # Contextual filter finds Noise by Gaussian keyword & Classic op by DFT keyword
    window.sidebar_search_input.setText("gaussian")
    qt_app.processEvents()
    assert not window._editor_nav_buttons["noise"].isHidden()
    assert window._editor_nav_buttons["crop"].isHidden()
    window.sidebar_search_input.clear()
    qt_app.processEvents()

    # 4. State isolation across all 3 workspaces
    tb_img = np.full((64, 80, 3), 90, dtype=np.uint8)
    ed_img = np.full((70, 90, 3), 160, dtype=np.uint8)
    window.image_state.set_image(tb_img, "tb_iso.png")
    window.editor_page.load_image_array(ed_img, "ed_iso.png")
    window.editor_page.select_tool("noise")
    window.editor_page.noise_gauss_sigma_spin.setValue(33.0)

    window._workspace_buttons["plate_recognition"].click()
    qt_app.processEvents()
    assert window.active_workspace == "plate_recognition"
    assert window.sidebar_context_stack.currentIndex() == 2
    assert window._breadcrumb_label.text() == "Plate OCR"
    assert not window.plate_recognition_page.has_image()

    window._workspace_buttons["dashboard"].click()
    qt_app.processEvents()
    assert np.array_equal(window.image_state.get_image(), tb_img)

    window._workspace_buttons["editor_studio"].click()
    qt_app.processEvents()
    assert np.array_equal(window.editor_page.document.get_working_image(), ed_img)
    assert window.editor_page.noise_gauss_sigma_spin.value() == pytest.approx(33.0)

    window.close()


def test_inspector_routing_global_search_and_ops_redesign(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    ed = window.editor_page
    img = np.full((96, 128, 3), 130, dtype=np.uint8)
    img[20:60, 30:90] = (40, 170, 220)
    ed.load_image_array(img, "ops_routing.png")

    # 1. Explicit tool-to-Inspector routing contract (3 tabs: Tool, Adjust, History)
    assert ed.inspector_tabs.count() == 3
    for tkey, expected_stack in (
        ("pan", 0),
        ("crop", 1),
        ("rotate", 2),
        ("flip", 3),
        ("resize", 4),
        ("select", 5),
        ("noise", 6),
    ):
        ed.select_tool(tkey)
        assert ed.inspector_tabs.currentIndex() == 0
        assert ed.tool_props_stack.currentIndex() == expected_stack
    ed.select_tool("adjust")
    assert ed.inspector_tabs.currentIndex() == 1
    ed.select_tool("history")
    assert ed.inspector_tabs.currentIndex() == 2

    # Inspector collapse & expand works cleanly
    ed.btn_toggle_inspector.setChecked(False)
    qt_app.processEvents()
    assert ed.inspector_panel.isHidden()
    ed.btn_toggle_inspector.setChecked(True)
    qt_app.processEvents()
    assert not ed.inspector_panel.isHidden()

    # 2. Global Ctrl+K Search spans Dashboard, Editor Studio tools/Noise, Classic ops, and OCR
    dlg = window._search_dialog
    assert any(e.tool_id == "editor:noise" for e in dlg.filter_entries("noise"))
    assert any(e.tool_id == "plate_recognition" for e in dlg.filter_entries("arabic plate"))
    assert any(e.tool_id == "sobel_horizontal" for e in dlg.filter_entries("sobel"))
    assert any(e.tool_id == "editor_op:sobel_horizontal" for e in dlg.filter_entries("sobel"))
    assert not any(e.tool_id == "editor:ops" for e in dlg.filter_entries("pixellab ops"))

    dlg._apply_filter("Noise")
    assert dlg.activate_current() is True
    assert window.active_workspace == "editor_studio"
    assert ed._active_rail_tool == "noise"
    assert ed.tool_props_stack.currentIndex() == 6

    # 3. Unified LEFT Sidebar Classic Processing: 9 Dashboard categories (all 33 ops with full parity)
    grouped = list_operations_by_category()
    assert len(grouped) == 9
    assert sum(len(v) for v in grouped.values()) == 33
    assert len(EDITOR_DASHBOARD_CATEGORIES) == 9
    assert [len(g.tool_ids) for g in EDITOR_DASHBOARD_CATEGORIES] == [3, 5, 2, 5, 8, 5, 1, 2, 2]
    assert tuple(window._editor_cat_headers.keys()) == tuple(c.key for c in CATEGORIES)
    assert [len(window._editor_cat_tool_ids[c.key]) for c in CATEGORIES] == [3, 5, 2, 5, 8, 5, 1, 2, 2]
    assert not hasattr(ed, "ops_view_stack")

    assert len(search_editor_operations("sobel edge")) >= 3
    assert len(search_editor_operations("ideal dft")) == 1

    window.sidebar_search_input.setText("ideal dft")
    qt_app.processEvents()
    visible_ops = [tid for tid, btn in window._editor_op_buttons.items() if not btn.isHidden()]
    assert visible_ops == ["ideal_low_pass_dft"]
    window._editor_op_buttons["ideal_low_pass_dft"].click()
    qt_app.processEvents()
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    dft_ed_page = ed.get_editor_tool_page("ideal_low_pass_dft")
    assert dft_ed_page.inspector_tabs.count() == 3
    assert window._editor_op_buttons["ideal_low_pass_dft"].property("active") == "true"

    window.sidebar_search_input.clear()
    qt_app.processEvents()
    visible_after_clear = [tid for tid, btn in window._editor_op_buttons.items() if not btn.isHidden()]
    assert len(visible_after_clear) == 33

    # 4. Zero overflow across ALL 4 resolutions with Noise & embedded Classic Dashboard page
    for w, h in ((1180, 740), (1366, 768), (1600, 900), (1920, 1080)):
        window.resize(w, h)
        window.navigate_to("editor_studio")
        ed.select_tool("noise")
        for nt in ("gaussian", "salt_pepper", "uniform", "speckle"):
            ed.set_noise_type(nt)
            qt_app.processEvents()
            sa = ed.inspector_tabs.currentWidget()
            assert sa.widget().width() <= sa.viewport().width(), (  # type: ignore[union-attr]
                f"Noise {nt} overflowed at {w}x{h}"
            )
        ed.select_operation("histogram_equalization")
        qt_app.processEvents()
        eq_page = ed.get_editor_tool_page("histogram_equalization")
        for tab_idx in range(3):
            eq_page.inspector_tabs.setCurrentIndex(tab_idx)
            qt_app.processEvents()
            sa_ops = eq_page.inspector_tabs.currentWidget()
            assert sa_ops.widget().width() <= sa_ops.viewport().width(), (  # type: ignore[union-attr]
                f"Classic page tab {tab_idx} overflowed at {w}x{h}"
            )
        assert ed.btn_toggle_inspector.geometry().right() <= ed.width(), (
            f"Editor toolbar overflowed at {w}x{h}"
        )

    window.close()
