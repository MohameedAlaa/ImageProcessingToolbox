# ============================================================
# PIXELLAB ANPR: STRUCTURED RESULT DATA MODELS
# SEARCH TAG: PX:ANPR:MODELS
# PURPOSE: Define immutable/structured data contracts and JSON-safe serialization.
# ============================================================
"""Structured data models for the PixelLab Arabic License Plate Recognition pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

DetectionSource = Literal["auto", "manual", "full_crop"]
DetectionStatus = Literal["DETECTED", "FAILED", "MANUAL_ROI", "FULL_IMAGE_FALLBACK"]
ScriptType = Literal["ARABIC", "LATIN", "MIXED", "UNKNOWN"]
ValidationStatus = Literal["valid", "invalid", "unknown", "unverified"]
RecognitionStatus = Literal[
    "RECOGNIZED",
    "LOW_CONFIDENCE",
    "ABSTAINED",
    "UNREADABLE",
    "DETECTION_FAILED",
]


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box ``(x1, y1, x2, y2)`` in original image space."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def is_valid(self, min_width: int = 1, min_height: int = 1) -> bool:
        return self.width >= min_width and self.height >= min_height

    def clamp(self, image_width: int, image_height: int) -> BoundingBox:
        """Return a bounding box clamped safely within ``[0, image_width] x [0, image_height]``."""
        if image_width <= 0 or image_height <= 0:
            return BoundingBox(0, 0, 0, 0)
        nx1 = max(0, min(int(self.x1), image_width))
        ny1 = max(0, min(int(self.y1), image_height))
        nx2 = max(nx1, min(int(self.x2), image_width))
        ny2 = max(ny1, min(int(self.y2), image_height))
        return BoundingBox(nx1, ny1, nx2, ny2)

    def iou(self, other: BoundingBox) -> float:
        """Compute Intersection-over-Union with another bounding box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter = inter_w * inter_h
        if inter <= 0:
            return 0.0
        union = self.area + other.area - inter
        return float(inter / union) if union > 0 else 0.0

    def to_dict(self) -> dict[str, int]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class ImageMetadata:
    """Validated metadata for an input vehicle or plate image."""

    source_path: str
    width: int
    height: int
    channels: int
    dtype: str
    file_size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlateDetection:
    """Single detected or manually selected license plate region."""

    bbox: BoundingBox
    confidence: float | None
    label: str = "License Plate"
    source: DetectionSource = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": self.bbox.to_dict(),
            "confidence": self.confidence,
            "label": self.label,
            "source": self.source,
        }


@dataclass(frozen=True)
class PerspectiveResult:
    """Output of Stage 4 perspective and alignment correction."""

    corrected_image: np.ndarray
    applied: bool
    method: str
    angle_deg: float
    corners: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class PreprocessedVariant:
    """One named preprocessing candidate produced from a plate crop."""

    name: str
    image: np.ndarray
    description: str
    is_header_stripped: bool = False


@dataclass(frozen=True)
class CharacterConfidence:
    """Per-character OCR probability emitted directly by CTC decoding."""

    char: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {"char": self.char, "confidence": round(float(self.confidence), 5)}


@dataclass(frozen=True)
class OCRVariantResult:
    """Recognition result produced for a single preprocessing variant."""

    variant_name: str
    raw_text: str
    logical_text: str
    confidence: float | None
    char_confidences: list[CharacterConfidence] = field(default_factory=list)
    latency_ms: float = 0.0
    text_boxes: list[BoundingBox] = field(default_factory=list)
    header_boxes_filtered: int = 0
    script_type: ScriptType = "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "raw_text": self.raw_text,
            "logical_text": self.logical_text,
            "confidence": self.confidence,
            "char_confidences": [c.to_dict() for c in self.char_confidences],
            "latency_ms": round(float(self.latency_ms), 2),
            "header_boxes_filtered": self.header_boxes_filtered,
            "script_type": self.script_type,
        }


@dataclass(frozen=True)
class OCRResult:
    """Final selected OCR output for a plate crop."""

    raw_text: str
    logical_text: str
    confidence: float | None
    char_confidences: list[CharacterConfidence]
    selected_variant: str
    preprocessed_image: np.ndarray
    variants_evaluated: list[OCRVariantResult] = field(default_factory=list)
    engine_name: str = ""
    warnings: list[str] = field(default_factory=list)
    script_type: ScriptType = "UNKNOWN"


@dataclass(frozen=True)
class NormalizationResult:
    """Output of Stage 7 script-aware Arabic, Latin, and numeric normalization."""

    raw_text: str
    normalized_text: str
    display_arabic_text: str
    arabic_letters: str
    digits_western: str
    digits_arabic_indic: str
    header_tokens_removed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    script_type: ScriptType = "UNKNOWN"
    latin_text: str = ""
    recognized_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationResult:
    """Output of Stage 8 configurable plate format validation."""

    status: ValidationStatus
    matched_rule: str | None
    governorate_hint: str | None
    warnings: list[str] = field(default_factory=list)
    letter_count: int = 0
    digit_count: int = 0
    profile: str = "egypt_arabic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlateRecognitionResult:
    """Complete structured output for one detected or manually selected plate."""

    plate_index: int
    source_path: str
    bbox: BoundingBox
    padded_bbox: BoundingBox
    detection_confidence: float | None
    detection_source: DetectionSource
    original_crop: np.ndarray
    corrected_crop: np.ndarray
    perspective_applied: bool
    perspective_method: str
    rotation_angle_deg: float
    preprocessed_image: np.ndarray
    selected_preprocess_variant: str
    raw_ocr_text: str
    logical_ocr_text: str
    normalized_text: str
    display_arabic_text: str
    ocr_confidence: float | None
    char_confidences: list[CharacterConfidence]
    normalization: NormalizationResult
    validation: ValidationResult
    warnings: list[str] = field(default_factory=list)
    low_confidence: bool = False
    edited_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    recognized_text: str = ""
    script_type: ScriptType = "UNKNOWN"
    detection_status: DetectionStatus = "DETECTED"
    recognition_status: RecognitionStatus = "RECOGNIZED"
    abstained: bool = False

    @property
    def manual_correction(self) -> str | None:
        """Alias for ``edited_text`` separating manual corrections from raw OCR."""
        return self.edited_text

    @manual_correction.setter
    def manual_correction(self, value: str | None) -> None:
        self.edited_text = value

    @property
    def effective_text(self) -> str:
        """Return user-corrected text if edited, otherwise recognized logical/display text."""
        if self.edited_text is not None:
            return self.edited_text
        return self.recognized_text or self.display_arabic_text or self.normalized_text

    def to_serializable_dict(self) -> dict[str, Any]:
        """Serialize all non-array fields into a JSON-compatible dictionary."""
        return {
            "plate_index": self.plate_index,
            "source_path": self.source_path,
            "bbox": self.bbox.to_dict(),
            "padded_bbox": self.padded_bbox.to_dict(),
            "detection_confidence": self.detection_confidence,
            "detection_source": self.detection_source,
            "detection_status": self.detection_status,
            "script_type": self.script_type,
            "recognition_status": self.recognition_status,
            "abstained": self.abstained,
            "perspective_applied": self.perspective_applied,
            "perspective_method": self.perspective_method,
            "rotation_angle_deg": round(float(self.rotation_angle_deg), 3),
            "selected_preprocess_variant": self.selected_preprocess_variant,
            "raw_ocr_text": self.raw_ocr_text,
            "logical_ocr_text": self.logical_ocr_text,
            "recognized_text": self.recognized_text,
            "normalized_text": self.normalized_text,
            "display_arabic_text": self.display_arabic_text,
            "edited_text": self.edited_text,
            "manual_correction": self.edited_text,
            "effective_text": self.effective_text,
            "ocr_confidence": self.ocr_confidence,
            "char_confidences": [c.to_dict() for c in self.char_confidences],
            "normalization": self.normalization.to_dict(),
            "validation": self.validation.to_dict(),
            "low_confidence": self.low_confidence,
            "warnings": list(self.warnings),
            "original_crop_shape": list(self.original_crop.shape),
            "corrected_crop_shape": list(self.corrected_crop.shape),
            "preprocessed_shape": list(self.preprocessed_image.shape),
            "metadata": self.metadata,
        }


@dataclass
class PipelineResult:
    """Top-level ANPR output for a full input image (supports 0, 1, or N plates)."""

    source_path: str
    image_metadata: ImageMetadata
    plates: list[PlateRecognitionResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    detector_name: str = ""
    ocr_engine_name: str = ""
    detection_status: DetectionStatus = "DETECTED"
    validation_profile: str = "auto"

    def to_serializable_dict(self) -> dict[str, Any]:
        """Serialize the complete pipeline output into a JSON-safe dictionary."""
        return {
            "source_path": self.source_path,
            "image_metadata": self.image_metadata.to_dict(),
            "detection_status": self.detection_status,
            "validation_profile": self.validation_profile,
            "plate_count": len(self.plates),
            "plates": [p.to_serializable_dict() for p in self.plates],
            "warnings": list(self.warnings),
            "timings_ms": {k: round(float(v), 2) for k, v in self.timings_ms.items()},
            "detector_name": self.detector_name,
            "ocr_engine_name": self.ocr_engine_name,
        }
