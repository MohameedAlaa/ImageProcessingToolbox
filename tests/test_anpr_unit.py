# ============================================================
# PIXELLAB TESTS: ANPR UNIT TEST SUITE
# SEARCH TAG: PX:TEST:ANPR_UNIT
# PURPOSE: Verify input validation, bbox/extraction, perspective, preprocessing,
#          Arabic Unicode & digit normalization, format validation, serialization,
#          model integrity, and evaluation metrics.
# ============================================================
"""Unit tests for the PixelLab Arabic Vehicle License Plate Recognition modules."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.evaluation import (
    GroundTruthPlate,
    character_error_rate,
    evaluate_predictions,
    levenshtein_distance,
)
from anpr.exceptions import InvalidImageError, ModelIntegrityError, ModelNotFoundError
from anpr.extractor import extract_plate_crop
from anpr.input_validator import load_and_validate_image
from anpr.model_manager import ModelManager, compute_sha256
from anpr.models import (
    BoundingBox,
    CharacterConfidence,
    ImageMetadata,
    PipelineResult,
    PlateRecognitionResult,
)
from anpr.normalizer import normalize_plate_text, to_arabic_indic_digits, to_western_digits
from anpr.ocr_engine import visual_ltr_to_logical
from anpr.perspective import correct_plate_perspective
from anpr.preprocessor import build_preprocessing_variants, detect_egyptian_header_split_y
from anpr.validator import validate_plate_text
from core.image_io import save_image


def test_input_validation_valid_and_invalid_cases(tmp_path: Path) -> None:
    # 1. Valid BGR image saved with Unicode path
    img = np.full((120, 200, 3), 180, dtype=np.uint8)
    valid_path = tmp_path / "لوحة_1.png"
    save_image(img, valid_path)

    loaded, meta = load_and_validate_image(valid_path)
    assert loaded.shape == (120, 200, 3)
    assert meta.width == 200 and meta.height == 120 and meta.channels == 3
    # Source array immutability check
    loaded[0, 0] = (0, 0, 0)
    reloaded, _ = load_and_validate_image(valid_path)
    assert tuple(reloaded[0, 0]) == (180, 180, 180)

    # 2. Missing file, unsupported extension, empty file, corrupt bytes
    with pytest.raises(InvalidImageError):
        load_and_validate_image(tmp_path / "missing.png")

    txt_file = tmp_path / "bad.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(InvalidImageError):
        load_and_validate_image(txt_file)

    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(InvalidImageError):
        load_and_validate_image(empty_png)

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNGcorruptdata")
    with pytest.raises(InvalidImageError):
        load_and_validate_image(corrupt_png)

    # 3. Tiny / oversized bounds
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(InvalidImageError):
        load_and_validate_image(tiny)

    with pytest.raises(InvalidImageError):
        load_and_validate_image(valid_path, max_file_bytes=10)


def test_bounding_box_clamp_iou_and_extraction() -> None:
    b1 = BoundingBox(-10, -5, 110, 65)
    clamped = b1.clamp(100, 60)
    assert clamped == BoundingBox(0, 0, 100, 60)
    assert clamped.is_valid()
    assert BoundingBox(0, 0, 10, 10).iou(BoundingBox(0, 0, 10, 10)) == 1.0
    assert BoundingBox(0, 0, 10, 10).iou(BoundingBox(20, 20, 30, 30)) == 0.0

    scene = np.zeros((100, 160, 3), dtype=np.uint8)
    scene[30:70, 40:120] = (10, 200, 250)
    crop, padded = extract_plate_crop(scene, BoundingBox(40, 30, 120, 70), padding_ratio=0.05)
    assert padded.x1 < 40 and padded.x2 > 120
    assert crop.shape == (padded.height, padded.width, 3)

    # Boundary-edge plate extraction
    edge_crop, edge_padded = extract_plate_crop(scene, BoundingBox(0, 0, 40, 25), padding_ratio=0.1)
    assert edge_padded.x1 == 0 and edge_padded.y1 == 0
    assert edge_crop.size > 0


def test_perspective_correction_skips_aligned_and_corrects_tilted() -> None:
    # 1. Aligned plate with horizontal lines -> skipped without warping
    aligned = np.full((120, 260, 3), 240, dtype=np.uint8)
    cv2.rectangle(aligned, (8, 8), (252, 112), (20, 20, 20), 2)
    cv2.line(aligned, (12, 38), (248, 38), (20, 20, 20), 2)
    res_aligned = correct_plate_perspective(aligned)
    assert res_aligned.applied is False
    assert np.array_equal(res_aligned.corrected_image, aligned)

    # 2. Tilted plate (~8 degrees) -> deskewed
    tilted_base = np.full((140, 300, 3), 240, dtype=np.uint8)
    cv2.rectangle(tilted_base, (25, 25), (275, 115), (15, 15, 15), 3)
    cv2.line(tilted_base, (25, 55), (275, 55), (15, 15, 15), 3)
    rot_m = cv2.getRotationMatrix2D((150, 70), 8.0, 1.0)
    tilted = cv2.warpAffine(tilted_base, rot_m, (300, 140), borderValue=(240, 240, 240))
    res_tilted = correct_plate_perspective(tilted)
    assert res_tilted.applied is True
    assert abs(res_tilted.angle_deg) >= 3.0


def test_preprocessing_variants_and_header_detection() -> None:
    small_plate = np.full((60, 140, 3), 235, dtype=np.uint8)
    small_plate[:18, :] = (200, 90, 20)  # Blue top Egyptian header band
    small_plate[28:48, 20:60] = (20, 20, 20)
    snap = small_plate.copy()

    variants = build_preprocessing_variants(small_plate)
    names = [v.name for v in variants]
    assert "original_upscaled" in names
    assert "clahe_luminance_sharpened" in names
    assert "illumination_normalized" in names
    assert "body_header_stripped" in names
    assert all(v.image.shape[0] >= 80 for v in variants)
    assert np.array_equal(small_plate, snap)
    assert detect_egyptian_header_split_y(variants[0].image) is not None


def test_arabic_normalization_digits_and_no_letter_substitution() -> None:
    # Arabic-Indic digits
    n1 = normalize_plate_text("أ ب ج ١٢٣٤")
    assert n1.arabic_letters == "أ ب ج"
    assert n1.digits_western == "1234"
    assert n1.digits_arabic_indic == "١٢٣٤"
    assert n1.normalized_text == "أ ب ج 1234"
    assert n1.display_arabic_text == "أ ب ج ١٢٣٤"

    # Persian digits + noise + header tokens
    n2 = normalize_plate_text("مصر | EGYPT س صـ ع - ۴۵۶\u200f")
    assert n2.arabic_letters == "س ص ع"
    assert n2.digits_western == "456"
    assert n2.digits_arabic_indic == "٤٥٦"
    assert "مصر" in n2.header_tokens_removed
    assert n2.raw_text == "مصر | EGYPT س صـ ع - ۴۵۶\u200f"

    # Must NEVER silently substitute visually similar letters (e.g. ح != ج, ت != ب)
    n3 = normalize_plate_text("ح ت ث 987")
    assert n3.arabic_letters == "ح ت ث"
    assert to_western_digits("٠١٢۳۴۵6789") == "0123456789"
    assert to_arabic_indic_digits("0123456789") == "٠١٢٣٤٥٦٧٨٩"


def test_visual_ltr_to_logical_preserves_digits_and_reverses_arabic_runs() -> None:
    confs = [CharacterConfidence(ch, 0.9) for ch in "1234ج ب أ"]
    logical, log_confs = visual_ltr_to_logical("1234ج ب أ", confs)
    assert logical == "1234أ ب ج"
    assert len(log_confs) == len("1234أ ب ج")

    logical2, _ = visual_ltr_to_logical("ع ص س")
    assert logical2 == "س ص ع"

    logical3, _ = visual_ltr_to_logical("١٢٣٤")
    assert logical3 == "١٢٣٤"


def test_egyptian_format_validation_never_modifies_text() -> None:
    cairo = normalize_plate_text("س ص ع 754")
    v_cairo = validate_plate_text(cairo)
    assert v_cairo.status == "valid"
    assert v_cairo.matched_rule == "egypt_cairo"

    giza = normalize_plate_text("أ ب 1234")
    v_giza = validate_plate_text(giza)
    assert v_giza.status == "valid"
    assert v_giza.matched_rule == "egypt_giza"

    gov = normalize_plate_text("ك ل م 3064")
    v_gov = validate_plate_text(gov)
    assert v_gov.status == "valid"
    assert v_gov.matched_rule == "egypt_governorates"

    unknown_letter = normalize_plate_text("ح ث ذ 1234")
    v_unk = validate_plate_text(unknown_letter)
    assert v_unk.status == "unknown"
    assert unknown_letter.arabic_letters == "ح ث ذ"
    assert any("17-letter" in w for w in v_unk.warnings)

    empty = normalize_plate_text("")
    v_empty = validate_plate_text(empty)
    assert v_empty.status == "invalid"


def test_result_serialization_and_evaluation_metrics() -> None:
    crop = np.zeros((40, 90, 3), dtype=np.uint8)
    norm = normalize_plate_text("أ ب ج 1234")
    val = validate_plate_text(norm)
    plate = PlateRecognitionResult(
        plate_index=0,
        source_path="car.jpg",
        bbox=BoundingBox(10, 20, 100, 60),
        padded_bbox=BoundingBox(8, 18, 102, 62),
        detection_confidence=0.88,
        detection_source="auto",
        original_crop=crop,
        corrected_crop=crop,
        perspective_applied=False,
        perspective_method="aligned (skipped)",
        rotation_angle_deg=0.0,
        preprocessed_image=crop,
        selected_preprocess_variant="original_upscaled",
        raw_ocr_text="1234 | ج ب أ",
        logical_ocr_text="أ ب ج 1234",
        normalized_text=norm.normalized_text,
        display_arabic_text=norm.display_arabic_text,
        ocr_confidence=0.95,
        char_confidences=[CharacterConfidence("أ", 0.96)],
        normalization=norm,
        validation=val,
        edited_text="أ ب د ١٢٣٤",
    )
    res = PipelineResult(
        source_path="car.jpg",
        image_metadata=ImageMetadata("car.jpg", 640, 480, 3, "uint8", 12345),
        plates=[plate],
        timings_ms={"total_ms": 120.5},
        detector_name="TestDetector",
        ocr_engine_name="TestOCR",
    )
    serialized = res.to_serializable_dict()
    dumped = json.dumps(serialized, ensure_ascii=False)
    assert "أ ب ج 1234" in dumped
    assert serialized["plates"][0]["raw_ocr_text"] == "1234 | ج ب أ"
    assert serialized["plates"][0]["effective_text"] == "أ ب د ١٢٣٤"

    assert levenshtein_distance("ابج1234", "ابج1234") == 0
    assert character_error_rate("ابج123", "ابج1234") == pytest.approx(1.0 / 7.0)
    summary = evaluate_predictions(
        [([GroundTruthPlate(BoundingBox(10, 20, 100, 60), "أ ب ج", "1234")], res)]
    )
    assert summary.detection_precision == 1.0
    assert summary.detection_recall == 1.0
    assert summary.exact_plate_match_accuracy == 1.0
    assert summary.end_to_end_accuracy == 1.0


def test_model_manager_missing_integrity_and_no_silent_download(tmp_path: Path) -> None:
    empty_mgr = ModelManager(search_dirs=[tmp_path])
    with pytest.raises(ModelNotFoundError):
        empty_mgr.resolve_model_path("plate_detector")

    with pytest.raises(PermissionError):
        empty_mgr.download_missing_models(consent=False, target_dir=tmp_path)

    bad_file = tmp_path / "ch_PP-OCRv5_det_mobile.onnx"
    bad_file.write_bytes(b"corrupted weights")
    assert compute_sha256(bad_file)
    with pytest.raises(ModelIntegrityError):
        empty_mgr.resolve_model_path("text_detector", verify_hash=True)
