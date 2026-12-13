# ============================================================
# PIXELLAB TESTS: ANPR INTEGRATION SUITE (MOCKED + REAL ONNX)
# SEARCH TAG: PX:TEST:ANPR_INTEGRATION
# PURPOSE: Verify end-to-end 9-stage recognition with mocked engines AND live ONNX models.
# ============================================================
"""Integration tests for PixelLab's ANPRPipeline (mocked and real ONNX inference)."""

from __future__ import annotations

import numpy as np
import pytest

from anpr.evaluation import evaluate_predictions, generate_synthetic_vehicle_scene, render_egyptian_plate_crop
from anpr.exceptions import InvalidImageError
from anpr.models import (
    BoundingBox,
    CharacterConfidence,
    OCRResult,
    PlateDetection,
    PreprocessedVariant,
)
from anpr.pipeline import ANPRPipeline


class _MockDetector:
    name = "MockPlateDetector"

    def __init__(self, detections: list[PlateDetection]) -> None:
        self._detections = detections

    def is_ready(self) -> bool:
        return True

    def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25) -> list[PlateDetection]:
        del image, conf_threshold
        return list(self._detections)


class _MockOCREngine:
    name = "MockArabicOCR"

    def __init__(self, text: str, confidence: float | None) -> None:
        self._text = text
        self._confidence = confidence

    def is_ready(self) -> bool:
        return True

    def recognize(
        self, variants: list[PreprocessedVariant], *, is_arabic_plate: bool = True
    ) -> OCRResult:
        del is_arabic_plate
        return OCRResult(
            raw_text=self._text,
            logical_text=self._text,
            confidence=self._confidence,
            char_confidences=[
                CharacterConfidence(c, self._confidence or 0.0) for c in self._text if not c.isspace()
            ],
            selected_variant=variants[0].name,
            preprocessed_image=variants[0].image,
            engine_name=self.name,
        )


def test_mocked_pipeline_single_multi_none_manual_and_low_conf() -> None:
    scene = np.full((320, 640, 3), 120, dtype=np.uint8)
    scene[140:210, 220:420] = (240, 240, 240)

    # 1. Single plate + low confidence flagging
    pipe_low = ANPRPipeline(
        detector=_MockDetector([PlateDetection(BoundingBox(220, 140, 420, 210), 0.91)]),
        ocr_engine=_MockOCREngine("أ ب ج ١٢٣٤", 0.42),
    )
    res_low = pipe_low.recognize_image(scene, low_conf_threshold=0.65)
    assert len(res_low.plates) == 1
    p = res_low.plates[0]
    assert p.detection_confidence == 0.91
    assert p.ocr_confidence == 0.42
    assert p.low_confidence is True
    assert p.normalized_text == "أ ب ج 1234"
    assert p.validation.status == "valid"

    # Manual edit never overwrites raw_ocr_text
    p.edited_text = "أ ب د ١٢٣٤"
    assert p.raw_ocr_text == "أ ب ج ١٢٣٤"
    assert p.effective_text == "أ ب د ١٢٣٤"

    # 2. Multiple detected plates
    pipe_multi = ANPRPipeline(
        detector=_MockDetector(
            [
                PlateDetection(BoundingBox(40, 140, 200, 210), 0.85),
                PlateDetection(BoundingBox(420, 140, 580, 210), 0.78),
            ]
        ),
        ocr_engine=_MockOCREngine("س ص ع 754", 0.92),
    )
    res_multi = pipe_multi.recognize_image(scene)
    assert len(res_multi.plates) == 2
    assert all(pl.low_confidence is False for pl in res_multi.plates)

    # 3. No detection warning + manual region fallback
    pipe_none = ANPRPipeline(
        detector=_MockDetector([]),
        ocr_engine=_MockOCREngine("ك ل م 3064", 0.89),
    )
    res_none = pipe_none.recognize_image(scene)
    assert len(res_none.plates) == 0
    assert len(res_none.warnings) >= 1

    res_manual = pipe_none.recognize_manual_region(scene, BoundingBox(220, 140, 420, 210))
    assert len(res_manual.plates) == 1
    assert res_manual.plates[0].detection_source == "manual"
    assert res_manual.plates[0].detection_confidence is None
    assert res_manual.plates[0].normalized_text == "ك ل م 3064"

    # 4. Direct crop mode + invalid input handling
    res_direct = pipe_none.recognize_plate_crop_directly(scene[140:210, 220:420])
    assert len(res_direct.plates) == 1
    assert res_direct.plates[0].detection_source == "full_crop"

    with pytest.raises(InvalidImageError):
        pipe_none.recognize_image(np.zeros((4, 4, 3), dtype=np.uint8))


@pytest.mark.real_model
def test_real_onnx_pipeline_controlled_egyptian_benchmark() -> None:
    """Real ONNX model end-to-end test on controlled synthetic Egyptian plate scenes.

    Note: Synthetic scenes verify real ONNX model execution, pipeline integration,
    and Arabic decoding logic; they do not represent real-world street accuracy.
    """
    pipe = ANPRPipeline()
    assert pipe.detector.is_ready(), "Verified YOLOv9 plate detector ONNX model must be present."
    assert pipe.ocr_engine.is_ready(), "Verified PP-OCRv5 Arabic OCR ONNX models must be present."

    cases = [
        ([("أ ب ج", "4521")], "clean"),
        ([("س ص ع", "754")], "clean"),
        ([("ك ل م", "3064")], "low_light"),
        ([("ب د ر", "5219")], "noise"),
        ([("ط ع ف", "634")], "uneven_light"),
        ([("أ ب ج", "1234"), ("س ص ع", "852")], "clean"),
    ]
    samples = []
    for spec, cond in cases:
        scene, gts = generate_synthetic_vehicle_scene(spec, condition=cond)
        res = pipe.recognize_image(scene, conf_threshold=0.25)
        samples.append((gts, res))

    summary = evaluate_predictions(samples, dataset_source="synthetic_controlled_benchmark")
    assert summary.true_positives == 7
    assert summary.detection_precision == 1.0
    assert summary.detection_recall == 1.0
    assert summary.mean_iou >= 0.70
    assert summary.exact_plate_match_accuracy >= 0.85

    # Also verify real ONNX manual fallback on tilted plate + direct crop mode
    tilted_scene, tilted_gts = generate_synthetic_vehicle_scene(
        [("م ن ه", "9182")], condition="tilted"
    )
    res_tilted = pipe.recognize_manual_region(tilted_scene, tilted_gts[0].bbox)
    assert len(res_tilted.plates) == 1
    assert res_tilted.plates[0].perspective_applied is True
    assert res_tilted.plates[0].ocr_confidence is not None

    direct_crop = render_egyptian_plate_crop("أ ب ج", "4521")
    res_direct = pipe.recognize_plate_crop_directly(direct_crop)
    assert len(res_direct.plates) == 1
    assert res_direct.plates[0].normalized_text == "أ ب ج 4521"
