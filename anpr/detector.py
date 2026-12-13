# ============================================================
# PIXELLAB ANPR: STAGE 2 — LICENSE PLATE DETECTION
# SEARCH TAG: PX:ANPR:DETECTOR
# PURPOSE: Dedicated YOLOv9 ONNX license plate detector + explicit OpenCV heuristic fallback.
# ============================================================
"""Stage 2 license plate detection service with replaceable detector interface."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Protocol

import cv2
import numpy as np

from anpr.exceptions import InferenceError, ModelLoadError
from anpr.model_manager import ModelManager
from anpr.models import BoundingBox, PlateDetection

logger = logging.getLogger(__name__)


class PlateDetector(Protocol):
    """Replaceable service interface for license plate bounding-box detection."""

    name: str

    def is_ready(self) -> bool:
        """Return ``True`` if detector weights are initialized or available locally."""

    def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25) -> list[PlateDetection]:
        """Detect license plates in ``image`` and return clamped ``PlateDetection`` items."""


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _letterbox(
    im: np.ndarray,
    new_shape: tuple[int, int] = (384, 384),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    bordered = cv2.copyMakeBorder(
        im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return bordered, r, (dw, dh)


class YoloV9OnnxPlateDetector:
    """Dedicated YOLOv9 end-to-end ONNX license plate detector running via ONNX Runtime CPU."""

    name: str = "YOLOv9-T-384 License Plate Detector (ONNX CPU)"

    def __init__(
        self,
        model_path: str | Path | None = None,
        model_manager: ModelManager | None = None,
        *,
        input_size: tuple[int, int] = (384, 384),
        min_box_width: int = 12,
        min_box_height: int = 8,
    ) -> None:
        self._explicit_path = Path(model_path) if model_path is not None else None
        self._model_manager = model_manager or ModelManager()
        self._input_size = input_size
        self._min_box_width = min_box_width
        self._min_box_height = min_box_height
        self._lock = threading.Lock()
        self._session = None
        self._input_name: str = "images"

    def is_ready(self) -> bool:
        if self._session is not None:
            return True
        if self._explicit_path is not None:
            return self._explicit_path.is_file()
        item = self._model_manager.get_status(verify_hash=True)["plate_detector"]
        return bool(item["present"] and item["integrity_ok"])

    def _get_session(self):
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ModelLoadError("onnxruntime is required for YOLOv9 plate detection.") from exc

            if self._explicit_path is not None:
                path = self._explicit_path
                if not path.is_file():
                    raise ModelLoadError(f"Plate detector ONNX file not found: {path}")
            else:
                path = self._model_manager.resolve_model_path("plate_detector", verify_hash=True)

            try:
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 2
                sess = ort.InferenceSession(
                    str(path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = sess.get_inputs()[0].name
                self._session = sess
                logger.info("Initialized plate detector session from %s", path)
                return self._session
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(f"Failed to load plate detector ONNX model: {exc}") from exc

    def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25) -> list[PlateDetection]:
        """Run dedicated license plate detection on ``image`` and return validated detections."""
        sess = self._get_session()
        bgr = _ensure_bgr(image)
        img_h, img_w = bgr.shape[:2]

        letterboxed, ratio, (dw, dh) = _letterbox(bgr, self._input_size)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        tensor = (rgb.transpose((2, 0, 1)).astype(np.float32) / 255.0)[None, ...]

        try:
            outputs = sess.run(None, {self._input_name: tensor})
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Plate detection inference failed: {exc}") from exc

        if not outputs:
            return []

        preds = np.asarray(outputs[0])
        if preds.ndim == 3 and preds.shape[0] == 1:
            preds = preds[0]
        if preds.size == 0 or preds.ndim != 2 or preds.shape[1] < 7:
            return []

        detections: list[PlateDetection] = []
        for row in preds:
            if not np.all(np.isfinite(row[:7])):
                continue
            score = float(row[6])
            if score < conf_threshold:
                continue
            x1 = int(round((float(row[1]) - dw) / ratio))
            y1 = int(round((float(row[2]) - dh) / ratio))
            x2 = int(round((float(row[3]) - dw) / ratio))
            y2 = int(round((float(row[4]) - dh) / ratio))
            bbox = BoundingBox(x1, y1, x2, y2).clamp(img_w, img_h)
            if not bbox.is_valid(self._min_box_width, self._min_box_height):
                continue
            # Reject extreme non-plate full-frame artifacts (> 85% of image area)
            if bbox.area > 0.85 * img_w * img_h:
                continue
            detections.append(
                PlateDetection(
                    bbox=bbox,
                    confidence=round(score, 4),
                    label="License Plate",
                    source="auto",
                )
            )

        detections.sort(key=lambda d: (-(d.confidence or 0.0), d.bbox.y1, d.bbox.x1))
        return detections


class OpenCVHeuristicPlateDetector:
    """Classical OpenCV morphological/contour baseline detector (fallback/benchmark only).

    Note: Uses edge density + rectangular plate aspect ratio heuristics without deep weights.
    Confidence is returned as ``None`` because heuristics do not emit calibrated probabilities.
    """

    name: str = "OpenCV Contour Heuristic Baseline"

    def is_ready(self) -> bool:
        return True

    def detect(self, image: np.ndarray, *, conf_threshold: float = 0.25) -> list[PlateDetection]:
        del conf_threshold
        bgr = _ensure_bgr(image)
        img_h, img_w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.bilateralFilter(gray, 9, 50, 50)
        edges = cv2.Canny(blurred, 60, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_area = float(img_w * img_h)
        candidates: list[PlateDetection] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 45 or h < 18:
                continue
            aspect = w / float(h)
            area_frac = (w * h) / img_area
            if 1.5 <= aspect <= 5.0 and 0.002 <= area_frac <= 0.25:
                bbox = BoundingBox(x, y, x + w, y + h).clamp(img_w, img_h)
                if bbox.is_valid(24, 12):
                    candidates.append(
                        PlateDetection(
                            bbox=bbox,
                            confidence=None,
                            label="Plate Candidate (Heuristic)",
                            source="auto",
                        )
                    )
        candidates.sort(key=lambda d: -d.bbox.area)
        return candidates[:5]
