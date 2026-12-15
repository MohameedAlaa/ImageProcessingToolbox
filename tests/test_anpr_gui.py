# ============================================================
# PIXELLAB TESTS: ANPR PYSIDE6 GUI & VISUAL QA SUITE
# SEARCH TAG: PX:TEST:ANPR_GUI
# PURPOSE: Verify isolated workspace navigation, async background inference,
#          Arabic RTL display & editability, manual ROI, multi-plate selection,
#          overflow safety across 4 resolutions, and capture Visual QA screenshots.
# ============================================================
"""PySide6 GUI tests and Visual QA screenshot capture for Arabic Plate Recognition."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication

from anpr.evaluation import generate_synthetic_vehicle_scene, render_egyptian_plate_crop
from anpr.models import BoundingBox, CharacterConfidence, OCRResult, PlateDetection, PreprocessedVariant
from anpr.pipeline import ANPRPipeline
from core.image_io import save_image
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


def _pump_until(app: QApplication, predicate, timeout_sec: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def test_anpr_gui_isolation_navigation_manual_edit_and_responsive_layouts(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Toolbox invariants remain completely intact
    assert len(CATEGORIES) == 9
    assert len(window.tool_ids) == 42
    assert "plate_recognition" not in window.tool_ids
    assert "plate_recognition" in window._nav_buttons

    # Search palette discovers Arabic Plate Recognition
    matches = window._search_dialog.filter_entries("arabic")
    assert any(m.tool_id == "plate_recognition" for m in matches)

    # Set a Toolbox image first to prove Plate Recognition workspace stays isolated
    tb_img = np.full((64, 64, 3), 90, dtype=np.uint8)
    window.image_state.set_image(tb_img, "toolbox_guard.png")
    window.navigate_to("plate_recognition")
    qt_app.processEvents()

    page = window.plate_recognition_page
    assert not page.has_image()
    assert not page.run_btn.isEnabled()
    assert page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert page.edit_result_input.layoutDirection() == Qt.LayoutDirection.RightToLeft

    # Swap in a fast mock pipeline for deterministic UI interaction + low-conf checks
    class _FastMockDet:
        name = "MockDet"

        def is_ready(self) -> bool:
            return True

        def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25) -> list[PlateDetection]:
            del image, conf_threshold
            return [
                PlateDetection(BoundingBox(40, 40, 220, 120), 0.92),
                PlateDetection(BoundingBox(280, 40, 460, 120), 0.61),
            ]

    class _FastMockOCR:
        name = "MockOCR"

        def is_ready(self) -> bool:
            return True

        def recognize(
            self, variants: list[PreprocessedVariant], *, is_arabic_plate: bool = True
        ) -> OCRResult:
            del is_arabic_plate
            return OCRResult(
                raw_text="1234 | ج ب أ",
                logical_text="أ ب ج 1234",
                confidence=0.55,  # triggers low-confidence warning badge
                char_confidences=[CharacterConfidence("أ", 0.55)],
                selected_variant=variants[0].name,
                preprocessed_image=variants[0].image,
                engine_name=self.name,
            )

    page._pipeline = ANPRPipeline(detector=_FastMockDet(), ocr_engine=_FastMockOCR())  # type: ignore[arg-type]

    sample_path = tmp_path / "two_cars.png"
    save_image(np.full((240, 520, 3), 150, dtype=np.uint8), sample_path)
    assert page.load_image_from_path(sample_path)
    assert np.array_equal(window.image_state.get_image(), tb_img)

    # Background recognition execution
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    assert page.plates_list.count() == 2
    assert page.low_conf_badge.isVisible()
    assert page.raw_ocr_value.text() == "1234 | ج ب أ"

    # Multi-plate switching + manual text edit preserving raw OCR
    page.select_plate(1)
    assert page.plates_list.currentRow() == 1
    page.edit_result_input.setText("س ص ع ٨٥٢")
    assert page.plates_list.count() == 2
    assert page.raw_ocr_value.text() == "1234 | ج ب أ"
    assert page.arabic_result_label.text() == "س ص ع ٨٥٢"
    assert page.edit_diff_label.isVisible()

    # Copy + Export JSON & crops
    page.copy_plate_text()
    assert QApplication.clipboard().text() == "س ص ع ٨٥٢"
    export_json = page.export_results_to_path(tmp_path / "anpr_export.json")
    assert export_json.is_file()
    parsed = json.loads(export_json.read_text(encoding="utf-8"))
    assert parsed["plate_count"] == 2

    # Responsive zero-horizontal-overflow and real-geometry checks across all 5 required resolutions
    # (expanded + collapsed sidebar, long filename, active manual-edit + multi-plate content)
    page.edit_result_input.setText("س ص ع ٨٥٢ · long_plate_check")
    page._set_loaded_image(
        np.full((240, 520, 3), 150, dtype=np.uint8),
        page._image_meta.__class__(
            source_path="very_long_vehicle_license_plate_scene_example_2026_cairo.png",
            width=520,
            height=240,
            channels=3,
            dtype="uint8",
            file_size_bytes=123456,
        ),
    )
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    for collapsed in (False, True):
        window.set_sidebar_collapsed(collapsed)
        for w, h in [(1180, 740), (1366, 768), (1600, 900), (1703, 900), (1920, 1080)]:
            window.resize(w, h)
            for _ in range(3):
                qt_app.processEvents()
            sa = page.scroll_area
            rs = page.right_inspector_scroll
            assert sa.widget().width() <= sa.viewport().width(), (
                f"plate_recognition scroll_area overflowed at {w}x{h} (collapsed={collapsed}): "
                f"{sa.widget().width()} > {sa.viewport().width()}"
            )
            assert sa.horizontalScrollBar().maximum() == 0 and sa.horizontalScrollBar().value() == 0
            assert rs.widget().width() <= rs.viewport().width(), (
                f"plate_recognition right_inspector overflowed at {w}x{h} (collapsed={collapsed}): "
                f"{rs.widget().width()} > {rs.viewport().width()}"
            )
            assert rs.horizontalScrollBar().maximum() == 0
            sb_right = window.sidebar_frame.mapTo(window, QPoint(window.sidebar_frame.width(), 0)).x()
            for left_w in (page.upload_btn, page.canvas, page.crop_viewer):
                lx = left_w.mapTo(window, QPoint(0, 0)).x()
                assert lx >= sb_right, f"Left clipping at {w}x{h}: {lx} < sidebar right {sb_right}"
            for right_w in (page.export_btn, page.copy_btn, page.revert_edit_btn):
                rx = right_w.mapTo(window, QPoint(right_w.width(), 0)).x()
                assert rx <= window.width(), f"Right clipping at {w}x{h}: {rx} > {window.width()}"
    window.set_sidebar_collapsed(False)
    qt_app.processEvents()

    # Narrow container stacks splitter vertically (< 820 px content width) with zero overflow
    page.resize(720, 700)
    for _ in range(3):
        qt_app.processEvents()
    assert page.main_splitter.orientation() == Qt.Orientation.Vertical
    assert page.scroll_area.horizontalScrollBar().maximum() == 0

    # Reset clears results cleanly
    page.reset_recognition()
    assert not page.has_result()
    assert page.plates_list.count() == 0
    window.close()


@pytest.mark.real_model
def test_capture_visual_qa_screenshots_with_real_onnx_models(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """Render live real-ONNX GUI states and verify Visual QA screenshots + recognition outputs."""
    update_docs = os.environ.get("PIXELLAB_UPDATE_SCREENSHOTS") == "1"
    shot_dir = Path("docs/screenshots/anpr") if update_docs else (tmp_path / "anpr_shots")
    shot_dir.mkdir(parents=True, exist_ok=True)

    window = MainWindow()
    if not update_docs:
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    window.navigate_to("plate_recognition")
    qt_app.processEvents()

    page = window.plate_recognition_page

    # 1. Empty workspace
    window.grab().save(str(shot_dir / "01_empty_workspace.png"))

    # Prepare single vehicle image
    scene1, _ = generate_synthetic_vehicle_scene([("أ ب ج", "4521")], condition="clean")
    p1 = tmp_path / "egypt_car_1.png"
    save_image(scene1, p1)
    page.load_image_from_path(p1)
    qt_app.processEvents()

    # 2. Uploaded vehicle image
    window.grab().save(str(shot_dir / "02_uploaded_vehicle.png"))

    # Run real ONNX recognition and verify actual Arabic OCR output
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result(), timeout_sec=20.0)
    qt_app.processEvents()
    assert page.current_result is not None and len(page.current_result.plates) == 1
    assert page.current_result.plates[0].display_arabic_text == "أ ب ج ٤٥٢١"

    # 3-6. Detected plate bbox, original crop, corrected/preprocessed crop, Arabic OCR result
    window.grab().save(str(shot_dir / "03_detected_plate_bbox.png"))
    page.crop_viewer.grab().save(str(shot_dir / "04_original_plate_crop.png"))
    page.preprocessed_viewer.grab().save(str(shot_dir / "05_corrected_preprocessed_plate.png"))
    window.grab().save(str(shot_dir / "06_arabic_ocr_result.png"))

    # 7. Manual crop selection on tilted plate
    tilted_scene, tilted_gts = generate_synthetic_vehicle_scene([("م ن ه", "9182")], condition="tilted")
    p_tilt = tmp_path / "egypt_tilted.png"
    save_image(tilted_scene, p_tilt)
    page.load_image_from_path(p_tilt)
    page.manual_select_btn.setChecked(True)
    page.canvas.set_manual_bbox(tilted_gts[0].bbox)
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "07_manual_crop_selection.png"))

    # Run manual region & edit result for screenshot 8
    page.manual_select_btn.setChecked(False)
    assert page.run_manual_region(tilted_gts[0].bbox) is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result(), timeout_sec=20.0)
    assert page.current_result is not None and len(page.current_result.plates) == 1
    assert page.current_result.plates[0].normalized_text != ""
    page.edit_result_input.setText("م ن ه ٩١٨٢")
    qt_app.processEvents()
    window.grab().save(str(shot_dir / "08_manual_text_correction.png"))

    # 9. Multiple plate results
    scene_multi, _ = generate_synthetic_vehicle_scene(
        [("أ ب ج", "1234"), ("س ص ع", "852")], condition="clean"
    )
    p_multi = tmp_path / "egypt_two_cars.png"
    save_image(scene_multi, p_multi)
    page.load_image_from_path(p_multi)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result(), timeout_sec=20.0)
    qt_app.processEvents()
    assert page.current_result is not None and len(page.current_result.plates) == 2
    window.grab().save(str(shot_dir / "09_multiple_plates.png"))

    # 10. No detection state (blank road scene)
    blank_scene = np.full((480, 640, 3), 75, dtype=np.uint8)
    p_blank = tmp_path / "no_plate.png"
    save_image(blank_scene, p_blank)
    page.load_image_from_path(p_blank)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result(), timeout_sec=20.0)
    qt_app.processEvents()
    assert page.current_result is not None and len(page.current_result.plates) == 0
    window.grab().save(str(shot_dir / "10_low_conf_or_no_detection.png"))

    # Verify all 10 screenshots exist and are non-empty
    for i in range(1, 11):
        matches = list(shot_dir.glob(f"{i:02d}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 1000

    # Also verify direct crop upload in GUI works with real model
    crop = render_egyptian_plate_crop("أ ب ج", "4521")
    p_crop = tmp_path / "direct_crop.png"
    save_image(crop, p_crop)
    page.load_image_from_path(p_crop)
    page.direct_crop_checkbox.setChecked(True)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result(), timeout_sec=20.0)
    assert page.current_result is not None and len(page.current_result.plates) == 1
    assert page.current_result.plates[0].display_arabic_text == "أ ب ج ٤٥٢١"

    window.close()
