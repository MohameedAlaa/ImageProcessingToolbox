# ============================================================
# PIXELLAB TESTS: BILINGUAL ARABIC & ENGLISH ANPR SUITE
# SEARCH TAG: PX:TEST:ANPR_BILINGUAL
# PURPOSE: Verify bilingual script ID, Latin/Arabic/Mixed normalization & validation,
#          explicit detection/fallback/abstention states, real ONNX English + Arabic
#          recognition, UI RTL/LTR switching, concurrency recovery, and responsive QA.
# ============================================================
"""Comprehensive bilingual Arabic & English ANPR tests (unit, real ONNX, GUI & Visual QA)."""

from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from anpr.detector import PlateDetection
from anpr.evaluation import (
    evaluate_predictions,
    generate_synthetic_bilingual_scene,
    generate_synthetic_vehicle_scene,
    render_egyptian_plate_crop,
    render_latin_plate_crop,
    render_mixed_plate_crop,
)
from anpr.models import (
    BoundingBox,
    CharacterConfidence,
    OCRResult,
    PreprocessedVariant,
)
from anpr.normalizer import identify_script, normalize_plate_text
from anpr.ocr_engine import PaddleOnnxArabicOCREngine
from anpr.pipeline import ANPRPipeline
from anpr.validator import validate_plate_text
from core.image_io import save_image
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


def _pump_until(app: QApplication, predicate, timeout_sec: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


# ------------------------------------------------------------------
# 1. Script Identification & Non-Destructive Bilingual Normalization
# ------------------------------------------------------------------
def test_bilingual_script_identification_and_normalization_invariants() -> None:
    # Reported symptom case: Latin "M EV 332E" must NEVER lose letters or convert to Arabic digits
    lat = normalize_plate_text("M EV 332E")
    assert lat.script_type == "LATIN"
    assert lat.recognized_text == "M EV 332E"
    assert lat.normalized_text == "M EV 332E"
    assert lat.latin_text == "M EV 332E"
    assert lat.digits_western == "332"
    assert lat.digits_arabic_indic == ""
    assert lat.display_arabic_text == ""
    assert lat.raw_text == "M EV 332E"

    # Lowercase normalization + separator hyphen preservation + visual ambiguity never substituted
    lat_sep = normalize_plate_text("nyk-8492")
    assert lat_sep.script_type == "LATIN"
    assert lat_sep.recognized_text == "NYK-8492"
    assert any("lowercase" in n.lower() for n in lat_sep.notes)

    ambig = normalize_plate_text("O0 I1 B8 S5 Z2")
    assert ambig.script_type == "LATIN"
    assert ambig.recognized_text == "O0 I1 B8 S5 Z2"
    assert ambig.raw_text == "O0 I1 B8 S5 Z2"

    # An English plate literally containing "EGYPT" without Arabic context must NOT be wiped
    eng_egypt = normalize_plate_text("EGYPT 99")
    assert eng_egypt.script_type == "LATIN"
    assert eng_egypt.recognized_text == "EGYPT 99"

    # Arabic plate still uses RTL Arabic-Indic display and Western canonical normalized_text
    ar = normalize_plate_text("مصر | EGYPT أ ب ج ١٢٣٤")
    assert ar.script_type == "ARABIC"
    assert ar.display_arabic_text == "أ ب ج ١٢٣٤"
    assert ar.recognized_text == "أ ب ج ١٢٣٤"
    assert ar.normalized_text == "أ ب ج 1234"
    assert "EGYPT" in ar.header_tokens_removed and "مصر" in ar.header_tokens_removed

    # Mixed script keeps logical sequence intact without forcing either monolingual pipeline
    mix = normalize_plate_text("DXB 4521 أ ب ج")
    assert mix.script_type == "MIXED"
    assert mix.recognized_text == "DXB 4521 أ ب ج"
    assert mix.normalized_text == "DXB 4521 أ ب ج"
    assert mix.digits_arabic_indic == ""

    # Unknown script (Western digits alone or punctuation alone): no fabricated script or Arabic conversion
    unk_dig = normalize_plate_text("4521")
    assert unk_dig.script_type == "UNKNOWN"
    assert unk_dig.recognized_text == "4521"
    assert unk_dig.digits_arabic_indic == ""
    assert identify_script("---") == "UNKNOWN"


# ------------------------------------------------------------------
# 2. Script-Aware Validation Profiles & No Text Corruption
# ------------------------------------------------------------------
def test_validation_profiles_separate_egyptian_from_international_latin() -> None:
    lat = normalize_plate_text("M EV 332E")
    val_auto = validate_plate_text(lat, profile="auto")
    assert val_auto.status == "unverified"
    assert val_auto.profile == "international_latin"
    assert val_auto.matched_rule == "latin_generic_unverified"
    assert lat.recognized_text == "M EV 332E"

    val_egypt_forced = validate_plate_text(lat, profile="egypt_arabic")
    assert val_egypt_forced.status == "unknown"
    assert val_egypt_forced.profile == "egypt_arabic"
    assert any("Latin" in w for w in val_egypt_forced.warnings)
    assert lat.recognized_text == "M EV 332E"

    ar = normalize_plate_text("أ ب ج ١٢٣٤")
    assert validate_plate_text(ar, profile="auto").status == "valid"
    assert validate_plate_text(ar, profile="none").status == "unverified"
    assert validate_plate_text(ar, profile="international_latin").status == "unknown"

    mix = normalize_plate_text("DXB 4521 أ ب ج")
    val_mix = validate_plate_text(mix, profile="auto")
    assert val_mix.status == "unverified"
    assert val_mix.profile == "mixed_script"


# ------------------------------------------------------------------
# 3. Detection Status, Fallback Rules & Abstention Semantics
# ------------------------------------------------------------------
def test_detection_failure_full_fallback_and_abstention_contracts() -> None:
    scene = np.full((240, 480, 3), 130, dtype=np.uint8)

    class _Det:
        name = "TestDet"

        def __init__(self, boxes):
            self._boxes = boxes

        def is_ready(self) -> bool:
            return True

        def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25):
            del image, conf_threshold
            return list(self._boxes)

    class _OCR:
        name = "TestOCR"

        def __init__(self, text: str, conf: float | None):
            self._text = text
            self._conf = conf

        def is_ready(self) -> bool:
            return True

        def recognize(self, variants: list[PreprocessedVariant], *, is_arabic_plate: bool = True):
            del is_arabic_plate
            return OCRResult(
                raw_text=self._text,
                logical_text=self._text,
                confidence=self._conf,
                char_confidences=[
                    CharacterConfidence(c, self._conf or 0.0) for c in self._text if not c.isspace()
                ],
                selected_variant=variants[0].name,
                preprocessed_image=variants[0].image,
                engine_name=self.name,
            )

    # 1. Failed automatic detection -> explicit FAILED status & zero plates
    p_fail = ANPRPipeline(detector=_Det([]), ocr_engine=_OCR("M EV 332E", 0.9))  # type: ignore[arg-type]
    res_fail = p_fail.recognize_image(scene)
    assert res_fail.detection_status == "FAILED"
    assert res_fail.plates == []
    assert any("failed" in w.lower() for w in res_fail.warnings)

    # 2. Explicit Direct Crop (Full-Image Fallback) -> NEVER disguised as successful detection
    res_fb = p_fail.recognize_plate_crop_directly(scene)
    assert res_fb.detection_status == "FULL_IMAGE_FALLBACK"
    assert len(res_fb.plates) == 1
    pl_fb = res_fb.plates[0]
    assert pl_fb.detection_status == "FULL_IMAGE_FALLBACK"
    assert pl_fb.detection_source == "full_crop"
    assert pl_fb.detection_confidence is None
    assert any("fallback" in w.lower() for w in pl_fb.warnings)

    # 3. Very low OCR confidence triggers ABSTAINED; empty text triggers UNREADABLE
    det_ok = _Det([PlateDetection(BoundingBox(80, 70, 380, 160), 0.88)])
    p_abst = ANPRPipeline(detector=det_ok, ocr_engine=_OCR("ABC 123", 0.31))  # type: ignore[arg-type]
    res_abst = p_abst.recognize_image(scene, abstain_threshold=0.40)
    assert res_abst.plates[0].recognition_status == "ABSTAINED"
    assert res_abst.plates[0].abstained is True
    assert res_abst.plates[0].low_confidence is True

    p_unr = ANPRPipeline(detector=det_ok, ocr_engine=_OCR("", None))  # type: ignore[arg-type]
    res_unr = p_unr.recognize_image(scene)
    assert res_unr.plates[0].recognition_status == "UNREADABLE"
    assert res_unr.plates[0].abstained is True


# ------------------------------------------------------------------
# 4. Real ONNX Bilingual Benchmarks (Synthetic / Strictly Labeled)
# ------------------------------------------------------------------
@pytest.mark.real_model
def test_real_onnx_bilingual_english_and_mixed_benchmarks() -> None:
    """Evaluate real ONNX detector + OCR on synthetic English, Arabic, and Mixed scenes."""
    pipe = ANPRPipeline()
    assert pipe.detector.is_ready()
    assert pipe.ocr_engine.is_ready()

    # A. Separate Synthetic English End-to-End Vehicle Benchmark
    en_cases = [
        ([("BD51 SMR", "uk")], "clean"),
        ([("7TRJ244", "us")], "clean"),
        ([("ABC 1234", "plain")], "clean"),
        ([("NYK-8492", "uk")], "low_light"),
        ([("DXB A 45210", "plain")], "noise"),
        ([("KLM 9042", "plain"), ("BD51 SMR", "uk")], "clean"),
    ]
    en_samples = []
    for spec, cond in en_cases:
        scene, gts = generate_synthetic_bilingual_scene(spec, condition=cond)
        res = pipe.recognize_image(scene, conf_threshold=0.25)
        en_samples.append((gts, res))

    en_summary = evaluate_predictions(en_samples, dataset_source="synthetic_english_benchmark")
    assert en_summary.by_script["LATIN"]["gt_plates"] == 7
    assert en_summary.detection_precision == 1.0
    assert en_summary.detection_recall == 1.0
    assert en_summary.cer <= 0.15
    assert en_summary.exact_plate_match_accuracy >= 0.80
    assert all(
        pl.script_type == "LATIN" and pl.validation.status == "unverified"
        for _, r in en_samples
        for pl in r.plates
    )

    # B. Direct Bilingual Plate Crops: EU M EV 332E, Degraded blur/low_light, Arabic, & Mixed
    eu_crop = render_latin_plate_crop("M EV 332E", style="eu")
    res_eu = pipe.recognize_plate_crop_directly(eu_crop)
    assert res_eu.detection_status == "FULL_IMAGE_FALLBACK"
    assert res_eu.plates[0].script_type == "LATIN"
    assert "EV" in res_eu.plates[0].recognized_text and "332E" in res_eu.plates[0].recognized_text
    assert res_eu.plates[0].detection_confidence is None

    ar_crop = render_egyptian_plate_crop("أ ب ج", "4521")
    res_ar = pipe.recognize_plate_crop_directly(ar_crop)
    assert res_ar.plates[0].script_type == "ARABIC"
    assert res_ar.plates[0].display_arabic_text == "أ ب ج ٤٥٢١"
    assert res_ar.plates[0].validation.status == "valid"

    mix_crop = render_mixed_plate_crop("DXB 4521", "أ ب ج")
    res_mix = pipe.recognize_plate_crop_directly(mix_crop)
    assert res_mix.plates[0].script_type == "MIXED"
    assert "DXB" in res_mix.plates[0].recognized_text and "4521" in res_mix.plates[0].recognized_text
    assert res_mix.plates[0].validation.status == "unverified"


# ------------------------------------------------------------------
# 5. Bilingual GUI, Directionality, Recovery & Responsive QA
# ------------------------------------------------------------------
@pytest.mark.real_model
def test_bilingual_gui_direction_copy_profiles_recovery_and_visual_qa(
    qt_app: QApplication, tmp_path: Path
) -> None:
    qa_dir_env = os.environ.get("PIXELLAB_BILINGUAL_QA_DIR", "")
    shot_dir = Path(qa_dir_env) if qa_dir_env else (tmp_path / "bilingual_qa")
    shot_dir.mkdir(parents=True, exist_ok=True)

    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Bilingual search aliases discover the ANPR workspace cleanly
    for q in ("English Plate", "Bilingual Plate OCR", "Arabic Plate OCR"):
        matches = window._search_dialog.filter_entries(q)
        assert any(m.tool_id == "plate_recognition" for m in matches), f"Missing alias match for {q!r}"

    window.navigate_to("plate_recognition")
    page = window.plate_recognition_page
    qt_app.processEvents()

    # Empty state preserves default RTL readiness
    assert page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.RightToLeft

    # 1. English plate vehicle scene -> LTR layout, LATIN badge, exact clipboard copy
    en_scene, _ = generate_synthetic_bilingual_scene([("BD51 SMR", "uk")], condition="clean")
    p_en = tmp_path / "uk_car.png"
    save_image(en_scene, p_en)
    assert page.load_image_from_path(p_en)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    qt_app.processEvents()

    assert page.current_result is not None and len(page.current_result.plates) == 1
    pl_en = page.current_result.plates[0]
    assert pl_en.script_type == "LATIN"
    assert pl_en.recognized_text == "BD51 SMR"
    assert page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert page.edit_result_input.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert page.script_badge.text() == "LATIN"
    assert page.det_status_value.text() == "DETECTED"

    page.copy_plate_text()
    assert QApplication.clipboard().text() == "BD51 SMR"

    # Manual correction preserves raw_ocr_text
    raw_before = page.raw_ocr_value.text()
    page.edit_result_input.setText("BD51 XYZ")
    assert page.raw_ocr_value.text() == raw_before
    assert page.edit_diff_label.isVisible()
    window.grab().save(str(shot_dir / "01_english_ltr_result.png"))

    # 2. Direct Plate Crop (Full-Image Fallback) on EU plate "M EV 332E"
    eu_crop = render_latin_plate_crop("M EV 332E", style="eu")
    p_eu = tmp_path / "eu_direct.png"
    save_image(eu_crop, p_eu)
    page.load_image_from_path(p_eu)
    page.direct_crop_checkbox.setChecked(True)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    qt_app.processEvents()
    assert page.det_status_value.text() == "FULL_IMAGE_FALLBACK"
    assert "Fallback" in page.det_conf_value.text()
    assert page.banner_frame.isVisible()
    window.grab().save(str(shot_dir / "02_english_full_fallback.png"))

    # 3. Arabic Egyptian plate restores RTL layout & VALID Egyptian rule
    page.direct_crop_checkbox.setChecked(False)
    ar_scene, _ = generate_synthetic_vehicle_scene([("أ ب ج", "4521")], condition="clean")
    p_ar = tmp_path / "ar_car.png"
    save_image(ar_scene, p_ar)
    page.load_image_from_path(p_ar)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    qt_app.processEvents()
    assert page.script_badge.text() == "ARABIC"
    assert page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert page.validation_value.text() == "VALID"
    window.grab().save(str(shot_dir / "03_arabic_rtl_result.png"))

    # 4. Validation Profile combo (force Egyptian Arabic on English plate -> UNKNOWN without corrupting text)
    page.validation_profile_combo.setCurrentIndex(
        page.validation_profile_combo.findData("egypt_arabic")
    )
    page.load_image_from_path(p_en)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    assert page.current_result is not None
    assert page.current_result.plates[0].recognized_text == "BD51 SMR"
    assert page.validation_value.text() == "UNKNOWN"
    page.validation_profile_combo.setCurrentIndex(page.validation_profile_combo.findData("auto"))

    # 5. Cancellation & image replacement recovery during background inference
    assert page.run_recognition() is True
    page.cancel_recognition()
    assert not page.is_busy
    assert page.load_image_from_path(p_ar)
    assert page.run_btn.isEnabled()

    # 6. No plate detected -> explicit FAILED status
    blank = np.full((300, 500, 3), 85, dtype=np.uint8)
    p_blank = tmp_path / "blank_road.png"
    save_image(blank, p_blank)
    page.load_image_from_path(p_blank)
    assert page.run_recognition() is True
    assert _pump_until(qt_app, lambda: not page.is_busy and page.has_result())
    qt_app.processEvents()
    assert page.det_status_value.text() == "FAILED"
    assert page.banner_frame.isVisible()
    window.grab().save(str(shot_dir / "04_detection_failed.png"))

    # 7. Zero horizontal overflow at all 4 required breakpoints
    for w, h in [(1180, 740), (1366, 768), (1600, 900), (1920, 1080)]:
        window.resize(w, h)
        qt_app.processEvents()
        sa = page.scroll_area
        assert sa.widget().width() <= sa.viewport().width()

    window.close()
