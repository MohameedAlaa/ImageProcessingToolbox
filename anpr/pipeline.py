# ============================================================
# PIXELLAB ANPR: END-TO-END RECOGNITION PIPELINE
# SEARCH TAG: PX:ANPR:PIPELINE
# PURPOSE: Orchestrate Stages 1-9 cleanly with replaceable detector/OCR interfaces.
# ============================================================
"""End-to-end 9-stage bilingual Arabic & English License Plate Recognition orchestrator."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from anpr.detector import PlateDetector, YoloV9OnnxPlateDetector
from anpr.extractor import extract_plate_crop
from anpr.input_validator import load_and_validate_image
from anpr.model_manager import ModelManager
from anpr.models import (
    BoundingBox,
    DetectionStatus,
    PipelineResult,
    PlateDetection,
    PlateRecognitionResult,
    RecognitionStatus,
)
from anpr.normalizer import normalize_plate_text
from anpr.ocr_engine import ArabicOCREngine, PaddleOnnxArabicOCREngine
from anpr.perspective import correct_plate_perspective
from anpr.preprocessor import build_preprocessing_variants
from anpr.validator import (
    EGYPT_STANDARD_RULES,
    PlateFormatRule,
    ValidationProfile,
    validate_plate_text,
)


def _source_to_detection_status(source: str) -> DetectionStatus:
    if source == "manual":
        return "MANUAL_ROI"
    if source == "full_crop":
        return "FULL_IMAGE_FALLBACK"
    return "DETECTED"


class ANPRPipeline:
    """Modular, locally executable bilingual Arabic/English ANPR pipeline."""

    def __init__(
        self,
        detector: PlateDetector | None = None,
        ocr_engine: ArabicOCREngine | None = None,
        model_manager: ModelManager | None = None,
        *,
        validation_rules: tuple[PlateFormatRule, ...] = EGYPT_STANDARD_RULES,
        validation_profile: ValidationProfile = "auto",
    ) -> None:
        self.model_manager = model_manager or ModelManager()
        self.detector: PlateDetector = detector or YoloV9OnnxPlateDetector(
            model_manager=self.model_manager
        )
        self.ocr_engine: ArabicOCREngine = ocr_engine or PaddleOnnxArabicOCREngine(
            model_manager=self.model_manager
        )
        self.validation_rules = validation_rules
        self.validation_profile: ValidationProfile = validation_profile

    def _process_single_detection(
        self,
        plate_index: int,
        image: np.ndarray,
        source_path: str,
        detection: PlateDetection,
        *,
        enable_perspective: bool,
        low_conf_threshold: float,
        abstain_threshold: float = 0.40,
        validation_profile: ValidationProfile | None = None,
    ) -> PlateRecognitionResult:
        # Stage 3: Safe plate extraction
        crop, padded_bbox = extract_plate_crop(image, detection.bbox)

        # Stage 4: Conservative perspective & deskew correction
        if enable_perspective:
            persp = correct_plate_perspective(crop)
        else:
            persp_img = crop.copy()
            from anpr.models import PerspectiveResult

            persp = PerspectiveResult(
                corrected_image=persp_img,
                applied=False,
                method="disabled",
                angle_deg=0.0,
            )

        # Stage 5: Adaptive preprocessing variants
        variants = build_preprocessing_variants(persp.corrected_image)

        # Stage 6: Bilingual Arabic/Latin OCR recognition
        ocr_res = self.ocr_engine.recognize(variants, is_arabic_plate=True)

        # Stage 7: Script-aware normalization & preservation
        norm_res = normalize_plate_text(ocr_res.logical_text)
        active_profile = validation_profile or self.validation_profile

        # Stage 8: Script-aware format validation (never modifies OCR output)
        val_res = validate_plate_text(
            norm_res,
            rules=self.validation_rules,
            profile=active_profile,
        )

        # Stage 9: Separate confidence, abstention & warning assembly
        # Operational abstention guard (< abstain_threshold); not calibrated on an external real-world dataset.
        warnings: list[str] = []
        det_status = _source_to_detection_status(detection.source)
        if detection.source == "full_crop":
            warnings.append(
                "Full-image fallback active: vehicle plate localization was bypassed (no detection confidence)."
            )
        warnings.extend(ocr_res.warnings)
        warnings.extend(val_res.warnings)

        recognized_txt = (
            norm_res.recognized_text
            or norm_res.display_arabic_text
            or norm_res.normalized_text
        )
        low_conf = False
        abstained = False
        rec_status: RecognitionStatus = "RECOGNIZED"

        if not recognized_txt:
            low_conf = True
            abstained = True
            rec_status = "UNREADABLE"
            warnings.append("Plate crop contained no readable Arabic letters, Latin letters, or digits.")
        elif ocr_res.confidence is None:
            low_conf = True
            rec_status = "LOW_CONFIDENCE"
            warnings.append("OCR confidence unavailable; verify recognized text manually.")
        elif ocr_res.confidence < abstain_threshold:
            low_conf = True
            abstained = True
            rec_status = "ABSTAINED"
            warnings.append(
                f"OCR confidence too low ({ocr_res.confidence * 100:.1f}% < "
                f"{abstain_threshold * 100:.0f}%); abstaining from confirmation."
            )
        elif ocr_res.confidence < low_conf_threshold:
            low_conf = True
            rec_status = "LOW_CONFIDENCE"
            warnings.append(
                f"Low OCR confidence ({ocr_res.confidence * 100:.1f}% < "
                f"{low_conf_threshold * 100:.0f}%); manual review recommended."
            )

        return PlateRecognitionResult(
            plate_index=plate_index,
            source_path=source_path,
            bbox=detection.bbox,
            padded_bbox=padded_bbox,
            detection_confidence=detection.confidence,
            detection_source=detection.source,
            original_crop=crop,
            corrected_crop=persp.corrected_image,
            perspective_applied=persp.applied,
            perspective_method=persp.method,
            rotation_angle_deg=persp.angle_deg,
            preprocessed_image=ocr_res.preprocessed_image,
            selected_preprocess_variant=ocr_res.selected_variant,
            raw_ocr_text=ocr_res.raw_text,
            logical_ocr_text=ocr_res.logical_text,
            normalized_text=norm_res.normalized_text,
            display_arabic_text=norm_res.display_arabic_text,
            ocr_confidence=ocr_res.confidence,
            char_confidences=ocr_res.char_confidences,
            normalization=norm_res,
            validation=val_res,
            warnings=warnings,
            low_confidence=low_conf,
            metadata={
                "variants_evaluated": [v.to_dict() for v in ocr_res.variants_evaluated],
                "perspective_corners": persp.corners,
                "ocr_engine": ocr_res.engine_name,
            },
            recognized_text=recognized_txt,
            script_type=norm_res.script_type,
            detection_status=det_status,
            recognition_status=rec_status,
            abstained=abstained,
        )

    def recognize_image(
        self,
        image_or_path: str | Path | np.ndarray,
        *,
        conf_threshold: float = 0.25,
        enable_perspective: bool = True,
        low_conf_threshold: float = 0.65,
        abstain_threshold: float = 0.40,
        validation_profile: ValidationProfile | None = None,
    ) -> PipelineResult:
        """Run full automatic detection + bilingual OCR on a vehicle image."""
        t_total = time.perf_counter()
        active_profile = validation_profile or self.validation_profile

        # Stage 1: Input validation
        t0 = time.perf_counter()
        image, meta = load_and_validate_image(image_or_path)
        t_input = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Dedicated license plate detection
        t1 = time.perf_counter()
        detections = self.detector.detect(image, conf_threshold=conf_threshold)
        t_det = (time.perf_counter() - t1) * 1000.0

        warnings: list[str] = []
        plates: list[PlateRecognitionResult] = []
        det_status: DetectionStatus = "DETECTED"
        t2 = time.perf_counter()

        if not detections:
            det_status = "FAILED"
            warnings.append(
                "Automatic plate localization failed (no license plate detected). "
                "Draw a Manual Select region or enable Direct Plate Crop (Full-Image Fallback)."
            )
        else:
            for idx, det in enumerate(detections):
                plates.append(
                    self._process_single_detection(
                        plate_index=idx,
                        image=image,
                        source_path=meta.source_path,
                        detection=det,
                        enable_perspective=enable_perspective,
                        low_conf_threshold=low_conf_threshold,
                        abstain_threshold=abstain_threshold,
                        validation_profile=active_profile,
                    )
                )

        t_ocr = (time.perf_counter() - t2) * 1000.0
        return PipelineResult(
            source_path=meta.source_path,
            image_metadata=meta,
            plates=plates,
            warnings=warnings,
            timings_ms={
                "input_validation_ms": t_input,
                "plate_detection_ms": t_det,
                "ocr_and_postprocess_ms": t_ocr,
                "total_ms": (time.perf_counter() - t_total) * 1000.0,
            },
            detector_name=self.detector.name,
            ocr_engine_name=self.ocr_engine.name,
            detection_status=det_status,
            validation_profile=active_profile,
        )

    def recognize_manual_region(
        self,
        image_or_path: str | Path | np.ndarray,
        bbox: BoundingBox,
        *,
        enable_perspective: bool = True,
        low_conf_threshold: float = 0.65,
        abstain_threshold: float = 0.40,
        validation_profile: ValidationProfile | None = None,
    ) -> PipelineResult:
        """Run Stages 3-9 on a user-selected manual plate region."""
        t_total = time.perf_counter()
        active_profile = validation_profile or self.validation_profile
        t0 = time.perf_counter()
        image, meta = load_and_validate_image(image_or_path)
        t_input = (time.perf_counter() - t0) * 1000.0

        clamped = bbox.clamp(meta.width, meta.height)
        det = PlateDetection(
            bbox=clamped,
            confidence=None,
            label="Manual Selection",
            source="manual",
        )
        t1 = time.perf_counter()
        plate = self._process_single_detection(
            plate_index=0,
            image=image,
            source_path=meta.source_path,
            detection=det,
            enable_perspective=enable_perspective,
            low_conf_threshold=low_conf_threshold,
            abstain_threshold=abstain_threshold,
            validation_profile=active_profile,
        )
        t_ocr = (time.perf_counter() - t1) * 1000.0

        return PipelineResult(
            source_path=meta.source_path,
            image_metadata=meta,
            plates=[plate],
            warnings=[],
            timings_ms={
                "input_validation_ms": t_input,
                "plate_detection_ms": 0.0,
                "ocr_and_postprocess_ms": t_ocr,
                "total_ms": (time.perf_counter() - t_total) * 1000.0,
            },
            detector_name="Manual ROI Selection",
            ocr_engine_name=self.ocr_engine.name,
            detection_status="MANUAL_ROI",
            validation_profile=active_profile,
        )

    def recognize_plate_crop_directly(
        self,
        image_or_path: str | Path | np.ndarray,
        *,
        enable_perspective: bool = True,
        low_conf_threshold: float = 0.65,
        abstain_threshold: float = 0.40,
        validation_profile: ValidationProfile | None = None,
    ) -> PipelineResult:
        """Run Stages 3-9 directly when the uploaded image is already a plate crop."""
        t_total = time.perf_counter()
        active_profile = validation_profile or self.validation_profile
        t0 = time.perf_counter()
        image, meta = load_and_validate_image(image_or_path)
        t_input = (time.perf_counter() - t0) * 1000.0

        det = PlateDetection(
            bbox=BoundingBox(0, 0, meta.width, meta.height),
            confidence=None,
            label="Full-Image Fallback",
            source="full_crop",
        )
        t1 = time.perf_counter()
        plate = self._process_single_detection(
            plate_index=0,
            image=image,
            source_path=meta.source_path,
            detection=det,
            enable_perspective=enable_perspective,
            low_conf_threshold=low_conf_threshold,
            abstain_threshold=abstain_threshold,
            validation_profile=active_profile,
        )
        t_ocr = (time.perf_counter() - t1) * 1000.0

        return PipelineResult(
            source_path=meta.source_path,
            image_metadata=meta,
            plates=[plate],
            warnings=[
                "Direct Plate Crop (Full-Image Fallback): automatic vehicle plate localization was bypassed."
            ],
            timings_ms={
                "input_validation_ms": t_input,
                "plate_detection_ms": 0.0,
                "ocr_and_postprocess_ms": t_ocr,
                "total_ms": (time.perf_counter() - t_total) * 1000.0,
            },
            detector_name="Direct Plate Crop (Full-Image Fallback)",
            ocr_engine_name=self.ocr_engine.name,
            detection_status="FULL_IMAGE_FALLBACK",
            validation_profile=active_profile,
        )
