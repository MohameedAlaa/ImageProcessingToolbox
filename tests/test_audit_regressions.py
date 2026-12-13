# ============================================================
# PIXELLAB TESTS: A-TO-Z AUDIT REGRESSION SUITE
# SEARCH TAG: PX:TEST:AUDIT_REGRESSIONS
# PURPOSE: Verify fixes for concurrency, cancellation, model integrity,
#          crop bounds, core/operation edge cases, search, and shutdown.
# ============================================================
"""Regression tests covering defects discovered during the A-to-Z engineering audit."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from anpr.exceptions import ModelIntegrityError
from anpr.model_manager import VERIFIED_MODELS, ModelManager
from anpr.models import BoundingBox, CharacterConfidence, OCRResult, PlateDetection, PreprocessedVariant
from anpr.normalizer import normalize_plate_text
from anpr.ocr_engine import PaddleOnnxArabicOCREngine, visual_ltr_to_logical
from anpr.perspective import correct_plate_perspective
from anpr.pipeline import ANPRPipeline
from anpr.validator import PlateFormatRule, validate_plate_text
from core.image_io import load_image, save_image
from core.validation import ensure_grayscale
from editor import basic_edits
from editor.selection import SelectionState
from operations.edges import diagonal_edge, laplacian, sobel_horizontal, sobel_vertical
from operations.frequency_domain import ideal_low_pass
from operations.geometry import rotation, skewing, translation
from operations.histogram import histogram_calculation
from operations.intensity import bit_plane_slicing, power_gamma
from ui.main_window import MainWindow
from ui.pages.plate_recognition_page import PlateRecognitionPage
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


def _pump_until(app: QApplication, predicate, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


# ------------------------------------------------------------------
# Core & Academic Operation Robustness
# ------------------------------------------------------------------
def test_core_ensure_grayscale_supports_float64_color_and_load_image_guards(tmp_path: Path) -> None:
    bgr_f64 = np.full((16, 20, 3), 0.5, dtype=np.float64)
    bgr_f64[:, :, 0] = 0.2
    bgr_f64[:, :, 1] = 0.6
    bgr_f64[:, :, 2] = 0.8
    gray_f64 = ensure_grayscale(bgr_f64)
    assert gray_f64.dtype == np.float64
    assert gray_f64.shape == (16, 20)
    assert np.allclose(gray_f64, 0.114 * 0.2 + 0.587 * 0.6 + 0.299 * 0.8)

    bgra_f64 = np.dstack([bgr_f64, np.ones((16, 20), dtype=np.float64)])
    gray_bgra = ensure_grayscale(bgra_f64)
    assert np.allclose(gray_bgra, gray_f64)

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_image(empty_file)

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-a-valid-png-payload")
    with pytest.raises(ValueError, match="Unable to decode"):
        load_image(corrupt_file)

    bgra = np.zeros((10, 12, 4), dtype=np.uint8)
    bgra[:, :] = (10, 20, 30, 128)
    alpha_path = tmp_path / "alpha_test.png"
    save_image(bgra, alpha_path)
    assert load_image(alpha_path, preserve_alpha=False).shape == (10, 12, 3)
    assert load_image(alpha_path, preserve_alpha=True).shape == (10, 12, 4)


def test_academic_operations_reject_non_finite_params_and_handle_float64() -> None:
    img = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    with pytest.raises(ValueError):
        translation.apply(img, tx=float("nan"), ty=0.0)
    with pytest.raises(ValueError):
        rotation.apply(img, angle=45.0, scale=float("nan"))
    with pytest.raises(ValueError):
        skewing.apply(img, skew_offset=float("inf"))
    with pytest.raises(ValueError):
        power_gamma.apply(img, exponent=float("nan"))

    # Float64 inputs must work across edges, histogram_calculation, bit_plane_slicing, and DFT BGRA
    img_f64 = np.linspace(0.0, 255.0, 32 * 32, dtype=np.float64).reshape(32, 32)
    for mod in (laplacian, sobel_horizontal, sobel_vertical, diagonal_edge):
        out_edge = mod.apply(img_f64)
        assert out_edge.dtype == np.uint8 and out_edge.shape == (32, 32)

    hist_res = histogram_calculation.apply(img_f64)
    assert hist_res["histogram"].shape == (256,)
    assert hist_res["total_pixels"] == 32 * 32

    bit_out = bit_plane_slicing.apply(img_f64, mask=64)
    assert bit_out.dtype == np.uint8 and set(np.unique(bit_out)).issubset({0, 255})

    bgra_u16 = np.full((24, 24, 4), 40000, dtype=np.uint16)
    dft_res = ideal_low_pass.apply(bgra_u16, cutoff_radius=8, preserve_color=True)
    assert dft_res.processed_image.dtype == np.uint8
    assert dft_res.processed_image.shape == (24, 24, 4)


# ------------------------------------------------------------------
# ANPR Pipeline & Model Integrity Regressions
# ------------------------------------------------------------------
def test_anpr_arabic_ltr_multiple_spaces_normalizer_header_and_custom_rules() -> None:
    # Multi-space and hyphen-separated Arabic runs must still reverse properly
    logical_spaces, _ = visual_ltr_to_logical("1234 ج  ب  أ")
    assert logical_spaces == "1234 أ  ب  ج"
    logical_dash, _ = visual_ltr_to_logical("ج-ب-أ")
    assert logical_dash == "أ-ب-ج"

    # Real plate whose only letters are م ص ر must NOT be wiped out
    real_plate = normalize_plate_text("مصر ١٢٣")
    assert real_plate.arabic_letters == "م ص ر"
    assert real_plate.digits_western == "123"
    assert real_plate.header_tokens_removed == []

    # Header "مصر" alongside EGYPT or other plate letters IS stripped
    with_header = normalize_plate_text("مصر | EGYPT س ص ع 456")
    assert with_header.arabic_letters == "س ص ع"
    assert "مصر" in with_header.header_tokens_removed

    # Custom rules use their own allowed_letters instead of hardcoded Egyptian set
    custom_rule = PlateFormatRule(
        rule_id="custom_test",
        description="Custom Gulf Plate",
        digit_count=3,
        letter_count=2,
        allowed_letters=frozenset({"ح", "ت"}),
    )
    norm_custom = normalize_plate_text("ح ت 123")
    val_custom = validate_plate_text(norm_custom, rules=(custom_rule,))
    assert val_custom.status == "valid"
    assert val_custom.warnings == []

    # Tilted crop affine deskew expansion retains full rotated canvas instead of clipping
    tilted_base = np.full((80, 180, 3), 240, dtype=np.uint8)
    cv2.line(tilted_base, (8, 22), (172, 22), (20, 20, 20), 2)
    cv2.line(tilted_base, (8, 56), (172, 56), (20, 20, 20), 2)
    rot_m = cv2.getRotationMatrix2D((90, 40), 10.0, 1.0)
    tilted = cv2.warpAffine(tilted_base, rot_m, (180, 80), borderValue=(240, 240, 240))
    persp = correct_plate_perspective(tilted)
    assert persp.applied is True
    assert persp.method == "affine deskew rotation"
    assert persp.corrected_image.shape[0] > 80 and persp.corrected_image.shape[1] > 180


def test_anpr_integrity_ready_check_and_download_guards(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Corrupted model files must cause is_ready() == False and show integrity error in UI
    for spec in VERIFIED_MODELS.values():
        (tmp_path / spec.filename).write_bytes(b"tampered")

    mgr = ModelManager(search_dirs=[tmp_path])
    assert mgr.all_models_available(verify_hash=True) is False

    pipe = ANPRPipeline(model_manager=mgr)
    assert pipe.detector.is_ready() is False
    assert pipe.ocr_engine.is_ready() is False

    page = PlateRecognitionPage(pipeline=pipe)
    page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    page.show()
    qt_app.processEvents()
    assert page.model_status_pill.text() == "Model Integrity Error"
    assert page.download_models_btn.isVisible()
    page.close()

    # Excessive download size must be rejected mid-stream before EOF
    class _FakeResp:
        def __init__(self) -> None:
            self.headers = {"Content-Length": "999999999"}
            self._emitted = 0

        def read(self, n: int = 65536) -> bytes:
            if self._emitted > 30_000_000:
                return b""
            self._emitted += n
            return b"x" * n

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeOpener:
        def open(self, req, timeout=60.0):
            del req, timeout
            return _FakeResp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    with pytest.raises(ModelIntegrityError, match="exceeded maximum allowed limit"):
        mgr.download_missing_models(consent=True, target_dir=tmp_path)


def test_anpr_cancel_and_reload_rejects_stale_worker(qt_app: QApplication) -> None:
    gate = threading.Event()

    class _SlowDet:
        name = "SlowDet"

        def is_ready(self) -> bool:
            return True

        def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25):
            del image, conf_threshold
            gate.wait(timeout=3.0)
            return [PlateDetection(BoundingBox(10, 10, 100, 50), 0.9)]

    class _StubOCR:
        name = "StubOCR"

        def is_ready(self) -> bool:
            return True

        def recognize(self, variants: list[PreprocessedVariant], *, is_arabic_plate: bool = True):
            del is_arabic_plate
            return OCRResult(
                raw_text="1234 ج ب أ",
                logical_text="أ ب ج 1234",
                confidence=0.95,
                char_confidences=[CharacterConfidence("أ", 0.95)],
                selected_variant=variants[0].name,
                preprocessed_image=variants[0].image,
                engine_name=self.name,
            )

    page = PlateRecognitionPage(pipeline=ANPRPipeline(detector=_SlowDet(), ocr_engine=_StubOCR()))  # type: ignore[arg-type]
    page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    page.load_image_array(np.full((120, 200, 3), 120, dtype=np.uint8), "slow.png")
    assert page.run_recognition() is True
    assert page.is_busy is True

    # Cancel while slow inference is running, then release the worker
    page.cancel_recognition()
    assert page.is_busy is False
    gate.set()
    assert page._thread_pool.waitForDone(3000)
    qt_app.processEvents()
    # Stale result from cancelled worker MUST be rejected
    assert page.has_result() is False
    assert page.plates_list.count() == 0
    page.close()


# ------------------------------------------------------------------
# Editor Studio & MainWindow Regressions
# ------------------------------------------------------------------
def test_editor_crop_bounds_selection_reset_noop_and_stale_async_token(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1280, 800)
    window.show()
    window.navigate_to("editor_studio")
    ed = window.editor_page

    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    ed.load_image_array(img, "bounds.png")

    # 1. Right/bottom edge crop drag must always remain within bounds and succeed
    ed.tool_rail_buttons["crop"].click()
    qt_app.processEvents()
    canvas = ed.canvas
    ir = canvas._image_draw_rect()
    edge_pos = QPointF(ir.right() + 20.0, ir.bottom() + 20.0)
    canvas.mousePressEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            edge_pos,
            edge_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseMove,
            QPointF(edge_pos.x() + 15.0, edge_pos.y() + 15.0),
            QPointF(edge_pos.x() + 15.0, edge_pos.y() + 15.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            edge_pos,
            edge_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    rect = canvas.get_crop_rect()
    assert rect is not None
    x, y, w, h = rect
    assert 0 <= x < 160 and 0 <= y < 120
    assert x + w <= 160 and y + h <= 120
    assert basic_edits.crop_image(img, x, y, w, h).size > 0

    # 2. Single-click selection clear resets inverted=False
    ed.document.set_selection(SelectionState(shape="rect", x=5, y=5, width=30, height=30, inverted=True))
    canvas.set_selection(ed.document.selection)
    canvas._drag_kind = "sel_new"
    canvas._selection = SelectionState(shape="rect", x=5, y=5, width=1, height=1, inverted=True)
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            ir.center(),
            ir.center(),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert canvas._selection.shape == "none"
    assert canvas._selection.inverted is False

    # 3. reset_all() clears preview on unmodified working image & apply_adjustments skips identity
    ed.select_operation("negative")
    ed.preview_selected_operation()
    assert ed.document.has_preview()
    assert ed.apply_adjustments() is False  # neutral adjustments must not commit Negative preview as Adjustments
    assert ed.document.has_preview() is False

    ed.preview_selected_operation()
    assert ed.document.has_preview()
    ed.reset_all()
    assert ed.document.has_preview() is False
    assert ed.preview_banner.isHidden()

    # 4. Stale async token must NOT lock Editor UI in Processing state
    ed._set_processing_state(True, "Processing…")
    ed._active_job_token += 1
    ed.undo()
    assert ed._is_processing is False
    assert ed.processing_pill.text() == "Ready"

    # 5. Multi-word search & sidebar filter
    assert any(e.tool_id == "plate_recognition" for e in window._search_dialog.filter_entries("arabic ocr"))
    assert any(e.tool_id == "sobel_horizontal" for e in window._search_dialog.filter_entries("sobel edge"))
    window.sidebar_search_input.setText("editor crop")
    qt_app.processEvents()
    assert not window._nav_buttons["editor_studio"].isHidden()
    window.sidebar_search_input.clear()

    # 6. SkewingPage survives 1x1 image without raising
    window.image_state.set_image(np.array([[42]], dtype=np.uint8), "tiny_1x1.png")
    window.navigate_to("skewing")
    qt_app.processEvents()

    # 7. Clean closeEvent shutdown
    window.close()
