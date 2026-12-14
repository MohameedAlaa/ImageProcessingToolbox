# ============================================================
# PIXELLAB ANPR: PUBLIC PACKAGE EXPORTS
# SEARCH TAG: PX:ANPR:PACKAGE
# PURPOSE: Expose modular Arabic License Plate Recognition services and data models.
# ============================================================
"""Modular Arabic Vehicle License Plate Recognition package for PixelLab."""

from __future__ import annotations

from anpr.detector import OpenCVHeuristicPlateDetector, PlateDetector, YoloV9OnnxPlateDetector
from anpr.evaluation import (
    EvaluationSummary,
    GroundTruthPlate,
    character_error_rate,
    evaluate_predictions,
    generate_synthetic_bilingual_scene,
    generate_synthetic_vehicle_scene,
    levenshtein_distance,
    render_egyptian_plate_crop,
    render_latin_plate_crop,
    render_mixed_plate_crop,
)
from anpr.exceptions import (
    ANPRError,
    InferenceError,
    InvalidImageError,
    ModelIntegrityError,
    ModelLoadError,
    ModelNotFoundError,
)
from anpr.extractor import extract_plate_crop
from anpr.input_validator import load_and_validate_image
from anpr.model_manager import VERIFIED_MODELS, ModelManager, ModelSpec
from anpr.models import (
    BoundingBox,
    CharacterConfidence,
    DetectionStatus,
    ImageMetadata,
    NormalizationResult,
    OCRResult,
    OCRVariantResult,
    PerspectiveResult,
    PipelineResult,
    PlateDetection,
    PlateRecognitionResult,
    PreprocessedVariant,
    RecognitionStatus,
    ScriptType,
    ValidationResult,
)
from anpr.normalizer import (
    identify_script,
    is_arabic_indic_digit,
    is_arabic_letter,
    is_latin_letter,
    normalize_plate_text,
    to_arabic_indic_digits,
    to_western_digits,
)
from anpr.ocr_engine import (
    ArabicOCREngine,
    BilingualOCREngine,
    PaddleOnnxArabicOCREngine,
    visual_ltr_to_logical,
)
from anpr.perspective import correct_plate_perspective
from anpr.pipeline import ANPRPipeline
from anpr.preprocessor import build_preprocessing_variants, detect_egyptian_header_split_y
from anpr.validator import (
    EGYPT_EXTENDED_ACCEPTED_LETTERS,
    EGYPT_OFFICIAL_LETTERS,
    EGYPT_STANDARD_RULES,
    PlateFormatRule,
    VALIDATION_PROFILES,
    ValidationProfile,
    validate_plate_text,
)

__all__ = [
    "ANPRError",
    "ANPRPipeline",
    "ArabicOCREngine",
    "BilingualOCREngine",
    "BoundingBox",
    "CharacterConfidence",
    "DetectionStatus",
    "EGYPT_EXTENDED_ACCEPTED_LETTERS",
    "EGYPT_OFFICIAL_LETTERS",
    "EGYPT_STANDARD_RULES",
    "EvaluationSummary",
    "GroundTruthPlate",
    "ImageMetadata",
    "InferenceError",
    "InvalidImageError",
    "ModelIntegrityError",
    "ModelLoadError",
    "ModelManager",
    "ModelNotFoundError",
    "ModelSpec",
    "NormalizationResult",
    "OCRResult",
    "OCRVariantResult",
    "OpenCVHeuristicPlateDetector",
    "PaddleOnnxArabicOCREngine",
    "PerspectiveResult",
    "PipelineResult",
    "PlateDetection",
    "PlateDetector",
    "PlateFormatRule",
    "PlateRecognitionResult",
    "PreprocessedVariant",
    "RecognitionStatus",
    "ScriptType",
    "VALIDATION_PROFILES",
    "VERIFIED_MODELS",
    "ValidationProfile",
    "ValidationResult",
    "YoloV9OnnxPlateDetector",
    "build_preprocessing_variants",
    "character_error_rate",
    "correct_plate_perspective",
    "detect_egyptian_header_split_y",
    "evaluate_predictions",
    "extract_plate_crop",
    "generate_synthetic_bilingual_scene",
    "generate_synthetic_vehicle_scene",
    "identify_script",
    "is_arabic_indic_digit",
    "is_arabic_letter",
    "is_latin_letter",
    "levenshtein_distance",
    "load_and_validate_image",
    "normalize_plate_text",
    "render_egyptian_plate_crop",
    "render_latin_plate_crop",
    "render_mixed_plate_crop",
    "to_arabic_indic_digits",
    "to_western_digits",
    "validate_plate_text",
    "visual_ltr_to_logical",
]
