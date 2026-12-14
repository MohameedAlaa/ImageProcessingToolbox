# ============================================================
# PIXELLAB TESTS: MASTER UI/UX REDESIGN & NAVIGATION CONTRACT
# SEARCH TAG: PX:TEST:UI_UX_MASTER_MISSION
# PURPOSE: Verify Plate OCR canonical naming, collapsed sidebar hygiene,
#          9-category Editor Ops accordion & Detail back-navigation state,
#          Noise Inspector layout & controls, Plate OCR right-panel scroll/wrap,
#          and strict three-workspace runtime isolation.
# ============================================================
"""Regression tests for the PixelLab Master UI/UX Engineering Mission."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from editor import EDITOR_DASHBOARD_CATEGORIES, EDITOR_OPERATIONS, list_operations_by_dashboard_category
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


def test_plate_ocr_renaming_and_collapsed_sidebar_hygiene(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # 1. User-facing visible workspace labels must say "Plate OCR", never "Arabic Plate OCR"
    ws_btn = window._workspace_buttons["plate_recognition"]
    assert ws_btn.text().strip() == "Plate OCR"
    assert "Plate OCR" in ws_btn.toolTip()

    plate_titles = [
        lbl.text()
        for lbl in window.plate_recognition_page.findChildren(QLabel)
        if lbl.objectName() == "PageTitle"
    ]
    assert "Plate OCR" in plate_titles
    assert all("Arabic Plate OCR" not in t for t in plate_titles)

    for key in ("dashboard", "editor_studio", "plate_recognition"):
        window.navigate_to(key)
        qt_app.processEvents()
        assert "Arabic Plate OCR" not in window._breadcrumb_label.text()

    # Search entry displays Plate OCR while legacy "Arabic Plate OCR" still resolves
    matches_new = window._search_dialog.filter_entries("Plate OCR")
    matches_legacy = window._search_dialog.filter_entries("Arabic Plate OCR")
    assert any(m.tool_id == "plate_recognition" and m.title == "Plate OCR" for m in matches_new)
    assert any(m.tool_id == "plate_recognition" and m.title == "Plate OCR" for m in matches_legacy)

    # 2. Collapsing sidebar hides _ocr_info_card, headers, search, and clears text cleanly
    for key in ("plate_recognition", "editor_studio", "dashboard"):
        window.navigate_to(key)
        window.set_sidebar_collapsed(True)
        qt_app.processEvents()
        assert window.sidebar_frame.width() == window.COLLAPSED_SIDEBAR_WIDTH
        assert window._ocr_info_card.isHidden()
        assert window._sidebar_search_wrap.isHidden()
        for wkey, btn in window._workspace_buttons.items():
            assert btn.text() == ""
            assert btn.property("collapsed") == "true"
            assert bool(btn.toolTip())
            assert not btn.isHidden()
        if key == "editor_studio":
            assert all(hdr.isHidden() for hdr in window._editor_cat_headers.values())
            assert all(lbl.isHidden() for lbl in window._editor_cat_empty_labels.values())
            assert all(b.text() == "" and bool(b.toolTip()) for b in window._editor_op_buttons.values())
        window.set_sidebar_collapsed(False)
        qt_app.processEvents()
        if key == "plate_recognition":
            assert not window._ocr_info_card.isHidden()
        assert ws_btn.property("collapsed") == "false"
        assert ws_btn.text().strip() == "Plate OCR"

    window.close()


def test_editor_ops_9_category_accordion_state_and_isolation(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Exact 9 categories matching Dashboard order & exact 25 Editor operations
    assert tuple(g.key for g in EDITOR_DASHBOARD_CATEGORIES) == tuple(c.key for c in CATEGORIES)
    assert tuple(g.title for g in EDITOR_DASHBOARD_CATEGORIES) == tuple(c.title for c in CATEGORIES)
    assert tuple(g.icon for g in EDITOR_DASHBOARD_CATEGORIES) == tuple(c.icon for c in CATEGORIES)
    assert [len(g.tool_ids) for g in EDITOR_DASHBOARD_CATEGORIES] == [3, 5, 2, 5, 4, 5, 1, 0, 0]
    assert sum(len(g.tool_ids) for g in EDITOR_DASHBOARD_CATEGORIES) == len(EDITOR_OPERATIONS) == 25

    ed = window.editor_page
    tb_src = np.full((60, 80, 3), 85, dtype=np.uint8)
    ed_src = np.full((72, 96, 3), 150, dtype=np.uint8)
    ed_src[15:55, 20:70] = (50, 140, 210)
    window.image_state.set_image(tb_src, "toolbox_ref.png")
    ed.load_image_array(ed_src, "editor_ref.png")
    window.navigate_to("editor_studio")
    qt_app.processEvents()

    # Exact LEFT sidebar 9 categories matching Dashboard order; 24 distinct Classic ops (flipping consolidated into Flip)
    visible_grouped = list_operations_by_dashboard_category(include_consolidated=False)
    assert [len(ops) for _, ops in visible_grouped] == [3, 4, 2, 5, 4, 5, 1, 0, 0]
    assert len(window._editor_op_buttons) == 24
    assert "ops" not in window._editor_nav_buttons
    assert not hasattr(ed, "ops_view_stack")
    assert ed.inspector_tabs.count() == 3

    for grp in EDITOR_DASHBOARD_CATEGORIES:
        assert window.is_editor_category_expanded(grp.key) == (len(window._editor_cat_tool_ids[grp.key]) > 0)

    # Every Classic Processing category header & operation button must fit inside sidebar without right-edge clipping
    sb_inner_w = window._editor_nav_scroll.viewport().width() - 16
    for ckey, hdr_btn in window._editor_cat_headers.items():
        assert hdr_btn.sizeHint().width() <= sb_inner_w, (
            f"Editor category header '{ckey}' clips horizontally: {hdr_btn.sizeHint().width()} > {sb_inner_w}"
        )
    for tid, op_btn in window._editor_op_buttons.items():
        assert op_btn.sizeHint().width() <= sb_inner_w, (
            f"Editor op button '{tid}' clips horizontally: {op_btn.sizeHint().width()} > {sb_inner_w}"
        )

    # Toggling 0-op category displays restrained Dashboard workspace note in LEFT sidebar
    window.toggle_editor_category("morphology")
    qt_app.processEvents()
    assert window.is_editor_category_expanded("morphology")
    assert not window._editor_cat_empty_labels["morphology"].isHidden()
    assert "Dashboard workspace" in window._editor_cat_empty_labels["morphology"].text()
    window.toggle_editor_category("morphology")

    # Collapse Basics before search, verify search auto-expands & preserves pre-search state
    window.toggle_editor_category("basics")
    assert not window.is_editor_category_expanded("basics")
    window.sidebar_search_input.setText("grayscale conversion")
    qt_app.processEvents()
    assert [tid for tid, b in window._editor_op_buttons.items() if not b.isHidden()] == ["grayscale_conversion"]
    assert window.is_editor_category_expanded("basics")

    # Clicking an operation in LEFT sidebar opens Tool Inspector (stack 7) WITHOUT mutating EditorDocument
    rev_before = ed.document.revision
    window._editor_op_buttons["grayscale_conversion"].click()
    qt_app.processEvents()
    assert ed.inspector_tabs.currentIndex() == 0
    assert ed.tool_props_stack.currentIndex() == 7
    assert ed.document.revision == rev_before
    assert not ed.document.has_preview()
    assert ed.op_detail_category_label.text() == "Image Basics"
    assert window._breadcrumb_label.toolTip() == "Editor Studio / Grayscale Conversion"

    # Clearing search restores pre-search collapsed state for Basics
    window.sidebar_search_input.clear()
    qt_app.processEvents()
    assert not window.is_editor_category_expanded("basics")
    assert sum(1 for b in window._editor_op_buttons.values() if not b.isHidden()) == 24 - 3

    # Re-expand Basics, select Negative, Preview -> Cancel -> Apply -> Undo -> Redo
    window.toggle_editor_category("basics")
    window._editor_op_buttons["negative"].click()
    qt_app.processEvents()
    ed.btn_op_preview.click()
    assert ed.document.has_preview()
    ed.btn_op_cancel.click()
    assert not ed.document.has_preview()
    ed.btn_op_apply.click()
    assert ed.document.history_count == 2
    assert np.array_equal(window.image_state.get_image(), tb_src)  # Strict Dashboard isolation
    assert ed.undo() is True
    assert np.array_equal(ed.document.get_working_image(), ed_src)
    assert ed.redo() is True

    # Consolidated Flipping routes to canonical Flip tool (with Horizontal, Vertical, and Both Axes 180°)
    ed.select_operation("flipping")
    qt_app.processEvents()
    assert ed.tool_props_stack.currentIndex() == 3
    ed.btn_flip_both.click()
    assert ed.document.current_label == "Flip Both Axes"

    # No-match empty state card shows and clears cleanly in LEFT sidebar
    window.sidebar_search_input.setText("nonexistent_xyz_token")
    qt_app.processEvents()
    assert not window._editor_empty_search_card.isHidden()
    window.btn_editor_clear_search.click()
    qt_app.processEvents()
    assert window._editor_empty_search_card.isHidden()

    window.close()


def test_noise_inspector_controls_and_plate_ocr_right_panel_responsiveness(
    qt_app: QApplication,
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1180, 740)
    window.show()
    qt_app.processEvents()

    ed = window.editor_page
    img = np.full((80, 100, 3), 120, dtype=np.uint8)
    ed.load_image_array(img, "noise_ui.png")
    ed.select_tool("noise")
    ed.noise_live_preview_chk.setChecked(False)
    qt_app.processEvents()

    # Noise Lock Seed enables/disables seed spinbox cleanly
    assert not ed.noise_seed_spin.isEnabled()
    ed.noise_fixed_seed_chk.setChecked(True)
    assert ed.noise_seed_spin.isEnabled()
    ed.noise_fixed_seed_chk.setChecked(False)
    assert not ed.noise_seed_spin.isEnabled()

    # Uniform amplitude clamping a <= b
    ed.set_noise_type("uniform")
    ed.noise_uni_low_spin.setValue(40.0)
    assert ed.noise_uni_high_spin.value() >= 40.0
    ed.noise_uni_high_spin.setValue(-15.0)
    assert ed.noise_uni_low_spin.value() <= -15.0

    # Plate OCR right inspector scrolls independently and wraps long multi-line labels cleanly
    window.navigate_to("plate_recognition")
    page = window.plate_recognition_page
    page.rule_hint_value.setText("International Latin / Generic Alphanumeric Rule Verification Hint")
    page.char_conf_label.setText(
        "M:0.94  E:0.91  V:0.89  3:0.96  3:0.95  2:0.93  E:0.88  "
        "(8 chars total across synthetic bilingual validation batch)"
    )
    page.warnings_label.setText(
        "Automatic plate detector missed localization; explicit full-image fallback active."
    )

    for w, h in ((1180, 740), (1366, 768), (1600, 900), (1920, 1080)):
        window.resize(w, h)
        qt_app.processEvents()
        rsa = page.right_inspector_scroll
        assert rsa.widget().width() <= rsa.viewport().width(), (  # type: ignore[union-attr]
            f"Plate OCR right inspector horizontal overflow at {w}x{h}"
        )
        assert page.rule_hint_value.height() >= page.rule_hint_value.fontMetrics().height()
        assert page.char_conf_label.height() >= page.char_conf_label.fontMetrics().height()
        assert page.warnings_label.height() >= page.warnings_label.fontMetrics().height()

    window.close()


def test_theme_stylesheet_survives_unwritable_temp_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    import tempfile

    def _deny_temp() -> str:
        raise PermissionError("Simulated read-only temp directory")

    monkeypatch.setattr(tempfile, "gettempdir", _deny_temp)
    qss = build_stylesheet()
    assert "QMainWindow" in qss
    assert "QSpinBox" in qss
    assert "pixellab_qss_icons" not in qss
