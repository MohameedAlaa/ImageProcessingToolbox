# ============================================================
# PIXELLAB TESTS: ARABIC PLATE OCR NAVIGATION & SEARCH AUDIT
# SEARCH TAG: PX:TEST:ANPR_NAVIGATION_AUDIT
# PURPOSE: Verify APPLIED AI sidebar section, Quick Tool Search aliases,
#          keyboard navigation, missing-model safety, lazy ONNX init,
#          workspace state isolation, and Visual QA screenshots.
# ============================================================
"""Navigation, Quick Tool Search, initialization, and Visual QA audit tests for ANPR."""

from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from anpr.evaluation import generate_synthetic_vehicle_scene
from anpr.model_manager import ModelManager
from anpr.pipeline import ANPRPipeline
from core.image_io import save_image
from ui.main_window import APPLIED_AI_WORKSPACES, MainWindow
from ui.pages.dashboard_page import CATEGORIES
from ui.pages.plate_recognition_page import PlateRecognitionPage
from ui.styles.theme import build_stylesheet

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REQUIRED_SEARCH_QUERIES: tuple[str, ...] = (
    "Arabic Plate OCR",
    "Arabic Plate Recognition",
    "Plate Recognition",
    "License Plate",
    "OCR",
    "ANPR",
    "Plate",
)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(build_stylesheet())
    return app


def _pump_until(app: QApplication, predicate, timeout_sec: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def test_sidebar_applied_ai_registration_and_workspace_isolation(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Protected academic invariants remain intact
    assert len(CATEGORIES) == 9
    assert len(window.tool_ids) == 33
    assert "plate_recognition" not in window.tool_ids
    assert len(APPLIED_AI_WORKSPACES) == 1

    # Permanent 3-workspace switcher includes Dashboard, Editor Studio, and Arabic Plate OCR
    assert tuple(window._workspace_buttons.keys()) == (
        "dashboard",
        "editor_studio",
        "plate_recognition",
    )
    assert "applied_ai" in window._category_headers
    hdr = window._category_headers["applied_ai"]
    assert hdr.text() == "APPLIED AI"

    btn = window._nav_buttons["plate_recognition"]
    assert btn is window._workspace_buttons["plate_recognition"]
    assert btn.isEnabled()
    assert btn.text().strip() == "Arabic Plate OCR"
    assert not btn.isHidden()

    # Dashboard contextual sidebar must NOT contain academic APPLIED AI duplicates; OCR has its own context
    nav_container = window.sidebar_scroll_area.widget()
    nav_layout = nav_container.layout()
    assert nav_layout.indexOf(hdr) == -1
    assert window._ocr_nav_scroll.widget().layout().indexOf(hdr) >= 0

    # Startup must NOT eagerly load ONNX sessions
    page = window.plate_recognition_page
    assert page.pipeline.detector._session is None  # type: ignore[attr-defined]
    assert page.pipeline.ocr_engine._det_session is None  # type: ignore[attr-defined]
    assert page.pipeline.ocr_engine._rec_session is None  # type: ignore[attr-defined]

    # Clicking sidebar button opens PlateRecognitionPage, switches contextual sidebar, & updates breadcrumb
    btn.click()
    qt_app.processEvents()
    assert window._active_key == "plate_recognition"
    assert window.active_workspace == "plate_recognition"
    assert window.sidebar_context_stack.currentIndex() == 2
    assert window.stack.currentWidget() is page
    assert window._breadcrumb_label.text() == "Arabic Plate OCR"
    assert btn.property("active") == "true"

    # Switching back to Dashboard restores academic sidebar filter and search
    window.navigate_to("dashboard")
    assert window.sidebar_context_stack.currentIndex() == 0
    window.sidebar_search_input.setText("sobel")
    qt_app.processEvents()
    assert not window._nav_buttons["sobel_horizontal"].isHidden()
    window.sidebar_search_input.clear()
    qt_app.processEvents()

    # Switching to Editor Studio and Dashboard preserves isolated state
    ed_img = np.full((64, 64, 3), 125, dtype=np.uint8)
    window.editor_page.load_image_array(ed_img, "editor_isolation.png")
    window.navigate_to("plate_recognition")
    assert not page.has_image()
    window.navigate_to("editor_studio")
    assert window.editor_page.document.has_image()
    window.navigate_to("dashboard")
    assert window._active_key == "dashboard"

    # Zero horizontal overflow at all 4 required breakpoints
    window.navigate_to("plate_recognition")
    for w, h in [(1180, 740), (1366, 768), (1600, 900), (1920, 1080)]:
        window.resize(w, h)
        qt_app.processEvents()
        sa = page.scroll_area
        assert sa.widget().width() <= sa.viewport().width()

    window.close()


def test_quick_tool_search_aliases_keyboard_and_navigation(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    dlg = window._search_dialog

    # Empty search includes Dashboard/Workspaces + all 33 academic tools + Applied AI
    all_entries = dlg.filter_entries("")
    assert len(all_entries) >= 35

    # Existing academic searches remain functional
    assert any(e.tool_id == "power_gamma" for e in dlg.filter_entries("gamma"))
    assert any(e.tool_id == "sobel_horizontal" for e in dlg.filter_entries("sobel"))

    # All 7 required ANPR search queries match Arabic Plate OCR under Applied AI and navigate
    for query in REQUIRED_SEARCH_QUERIES:
        window.navigate_to("dashboard")
        matches = dlg.filter_entries(query)
        assert any(
            m.tool_id == "plate_recognition"
            and m.title == "Arabic Plate OCR"
            and m.category == "Applied AI"
            for m in matches
        ), f"Query {query!r} missing Arabic Plate OCR under Applied AI"

        dlg.search_input.setText(query)
        qt_app.processEvents()
        # Select the plate_recognition item if another academic item precedes it
        for row in range(dlg.results_list.count()):
            item = dlg.results_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == "plate_recognition":
                dlg.results_list.setCurrentRow(row)
                break
        assert dlg.activate_current()
        assert window._active_key == "plate_recognition"
        assert window.stack.currentWidget() is window.plate_recognition_page
        assert window._breadcrumb_label.text() == "Arabic Plate OCR"

    # Keyboard Up/Down, Enter, and Escape handling in search dialog
    window.navigate_to("dashboard")
    dlg.search_input.setText("OCR")
    qt_app.processEvents()
    enter_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    assert dlg.eventFilter(dlg.search_input, enter_ev) is True
    assert window._active_key == "plate_recognition"

    dlg.search_input.setText("sobel")
    qt_app.processEvents()
    down_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
    up_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
    assert dlg.eventFilter(dlg.search_input, down_ev) is True
    assert dlg.results_list.currentRow() == 1
    assert dlg.eventFilter(dlg.search_input, up_ev) is True
    assert dlg.results_list.currentRow() == 0

    esc_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    dlg.keyPressEvent(esc_ev)

    window.close()


def test_plate_page_initializes_safely_when_models_missing(
    qt_app: QApplication, tmp_path: Path
) -> None:
    empty_mgr = ModelManager(search_dirs=[tmp_path])
    missing_pipe = ANPRPipeline(model_manager=empty_mgr)
    page = PlateRecognitionPage(pipeline=missing_pipe)
    page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    page.show()
    qt_app.processEvents()

    assert page.model_status_pill.text() == "Models Missing"
    assert page.download_models_btn.isVisible()
    assert page.download_models_btn.isEnabled()

    # Loading an image still works; running without models surfaces clear error banner safely
    sample = np.full((120, 240, 3), 160, dtype=np.uint8)
    assert page.load_image_array(sample, "missing_model_probe.png")
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy)
    assert page.banner_frame.isVisible()
    assert "Missing verified ONNX model" in page.banner_label.text()
    page.close()


@pytest.mark.real_model
def test_capture_navigation_and_search_visual_qa_screenshots(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """Capture the 7 live Visual QA screenshots proving sidebar, search, and OCR rendering."""
    update_docs = os.environ.get("PIXELLAB_UPDATE_SCREENSHOTS") == "1"
    shot_dir = Path("docs/screenshots/anpr_nav") if update_docs else (tmp_path / "anpr_nav_shots")
    shot_dir.mkdir(parents=True, exist_ok=True)

    window = MainWindow()
    if not update_docs:
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # 1. Sidebar showing permanent Workspaces switcher with Arabic Plate OCR
    window.sidebar_scroll_area.verticalScrollBar().setValue(0)
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "01_sidebar_applied_ai_section.png"))

    # 2. OCR workspace opened by clicking sidebar button
    window._nav_buttons["plate_recognition"].click()
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "02_workspace_opened_from_sidebar.png"))

    # 3 & 4. Quick Tool Search popups (Arabic Plate OCR and OCR)
    window.navigate_to("dashboard")
    dlg = window._search_dialog
    dlg.search_input.setText("Arabic Plate OCR")
    dlg.show()
    qt_app.processEvents()
    dlg.grab().save(str(shot_dir / "03_quick_search_arabic_plate_ocr.png"))

    dlg.search_input.setText("OCR")
    qt_app.processEvents()
    dlg.grab().save(str(shot_dir / "04_quick_search_ocr.png"))

    # 5. Workspace opened from Quick Tool Search
    assert dlg.activate_current()
    dlg.hide()
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "05_workspace_opened_from_search.png"))

    # 6 & 7. Loaded vehicle image + RTL Arabic recognition result
    scene, _ = generate_synthetic_vehicle_scene([("أ ب ج", "4521")], condition="clean")
    car_path = tmp_path / "egypt_nav_qa.png"
    save_image(scene, car_path)
    page = window.plate_recognition_page
    assert page.load_image_from_path(car_path)
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "06_workspace_loaded_vehicle.png"))

    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    qt_app.processEvents()
    assert page.current_result is not None and len(page.current_result.plates) == 1
    assert page.current_result.plates[0].display_arabic_text == "أ ب ج ٤٥٢١"
    window.grab().save(str(shot_dir / "07_arabic_rtl_recognition_result.png"))

    for i in range(1, 8):
        matches = list(shot_dir.glob(f"{i:02d}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 1000

    window.close()
