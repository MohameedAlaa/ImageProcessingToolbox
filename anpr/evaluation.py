# ============================================================
# PIXELLAB ANPR: EVALUATION METRICS & CONTROLLED BENCHMARK FIXTURES
# SEARCH TAG: PX:ANPR:EVALUATION
# PURPOSE: Compute detection IoU/precision/recall, CER, exact match, and synthetic test scenes.
# ============================================================
"""Reproducible evaluation metrics and controlled synthetic Egyptian plate scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from anpr.models import BoundingBox, PipelineResult
from anpr.normalizer import normalize_plate_text


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance between ``a`` and ``b``."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(predicted: str, ground_truth: str) -> float:
    """Compute Character Error Rate ``edit_distance / len(ground_truth)``."""
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    return levenshtein_distance(predicted, ground_truth) / float(len(ground_truth))


@dataclass(frozen=True)
class GroundTruthPlate:
    """Labeled plate ground truth in one evaluation image."""

    bbox: BoundingBox
    letters: str
    digits_western: str
    expected_text: str | None = None
    script_type: str = "ARABIC"

    @property
    def normalized_canonical(self) -> str:
        if self.expected_text is not None:
            return normalize_plate_text(self.expected_text).normalized_text
        return normalize_plate_text(f"{self.letters} {self.digits_western}").normalized_text


@dataclass
class EvaluationSummary:
    """Measured detection and recognition metrics over a labeled sample set."""

    dataset_source: str
    sample_count: int
    gt_plate_count: int
    predicted_plate_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    detection_precision: float
    detection_recall: float
    mean_iou: float
    missed_plate_rate: float
    false_detection_rate: float
    cer: float
    character_accuracy: float
    exact_plate_match_accuracy: float
    end_to_end_accuracy: float
    per_sample_details: list[dict[str, Any]] = field(default_factory=list)
    by_script: dict[str, dict[str, Any]] = field(default_factory=dict)
    detection_failure_rate: float = 0.0
    fallback_rate: float = 0.0
    abstention_rate: float = 0.0


def evaluate_predictions(
    samples: list[tuple[list[GroundTruthPlate], PipelineResult]],
    *,
    iou_threshold: float = 0.5,
    dataset_source: str = "synthetic_controlled_benchmark",
) -> EvaluationSummary:
    """Evaluate ``PipelineResult`` predictions against ground-truth plates."""
    gt_total = 0
    pred_total = 0
    tp = 0
    matched_ious: list[float] = []
    exact_matches_on_detected = 0
    total_edit_dist = 0
    total_gt_chars = 0
    e2e_matches = 0
    failed_samples = 0
    fallback_samples = 0
    abstained_preds = 0
    details: list[dict[str, Any]] = []
    script_stats: dict[str, dict[str, Any]] = {}

    def _bucket(script: str) -> dict[str, Any]:
        if script not in script_stats:
            script_stats[script] = {
                "gt_plates": 0,
                "tp": 0,
                "exact_matches": 0,
                "edit_dist": 0,
                "gt_chars": 0,
            }
        return script_stats[script]

    for idx, (gt_plates, pred_result) in enumerate(samples):
        gt_total += len(gt_plates)
        pred_plates = pred_result.plates
        pred_total += len(pred_plates)
        if pred_result.detection_status == "FAILED" or (len(gt_plates) > 0 and len(pred_plates) == 0):
            failed_samples += 1
        if pred_result.detection_status == "FULL_IMAGE_FALLBACK":
            fallback_samples += 1
        abstained_preds += sum(1 for p in pred_plates if p.abstained)
        used_preds: set[int] = set()

        for gt in gt_plates:
            best_pred_idx = -1
            best_iou = 0.0
            for p_i, pred in enumerate(pred_plates):
                if p_i in used_preds:
                    continue
                iou = gt.bbox.iou(pred.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_idx = p_i

            gt_canon = gt.normalized_canonical.replace(" ", "")
            total_gt_chars += len(gt_canon)
            sb = _bucket(gt.script_type)
            sb["gt_plates"] += 1
            sb["gt_chars"] += len(gt_canon)

            if best_pred_idx >= 0 and best_iou >= iou_threshold:
                tp += 1
                sb["tp"] += 1
                used_preds.add(best_pred_idx)
                matched_ious.append(best_iou)
                pred_obj = pred_plates[best_pred_idx]
                pred_canon = pred_obj.normalized_text.replace(" ", "")
                dist = levenshtein_distance(pred_canon, gt_canon)
                total_edit_dist += dist
                sb["edit_dist"] += dist
                is_exact = pred_canon == gt_canon
                if is_exact:
                    exact_matches_on_detected += 1
                    e2e_matches += 1
                    sb["exact_matches"] += 1
                details.append(
                    {
                        "sample_index": idx,
                        "script_type": gt.script_type,
                        "predicted_script": pred_obj.script_type,
                        "gt": gt.normalized_canonical,
                        "pred": pred_obj.normalized_text,
                        "iou": round(best_iou, 4),
                        "exact_match": is_exact,
                        "cer": round(dist / float(max(1, len(gt_canon))), 4),
                        "ocr_confidence": pred_obj.ocr_confidence,
                    }
                )
            else:
                total_edit_dist += len(gt_canon)
                sb["edit_dist"] += len(gt_canon)
                details.append(
                    {
                        "sample_index": idx,
                        "script_type": gt.script_type,
                        "predicted_script": None,
                        "gt": gt.normalized_canonical,
                        "pred": "",
                        "iou": round(best_iou, 4),
                        "exact_match": False,
                        "cer": 1.0,
                        "ocr_confidence": None,
                    }
                )

    fp = max(0, pred_total - tp)
    fn = max(0, gt_total - tp)
    precision = tp / float(pred_total) if pred_total > 0 else 0.0
    recall = tp / float(gt_total) if gt_total > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    missed_rate = fn / float(gt_total) if gt_total > 0 else 0.0
    false_det_rate = fp / float(pred_total) if pred_total > 0 else 0.0
    cer = total_edit_dist / float(max(1, total_gt_chars))
    char_acc = max(0.0, 1.0 - cer)
    exact_acc = exact_matches_on_detected / float(tp) if tp > 0 else 0.0
    e2e_acc = e2e_matches / float(gt_total) if gt_total > 0 else 0.0
    n_samples = max(1, len(samples))

    by_script: dict[str, dict[str, Any]] = {}
    for scr, sdata in script_stats.items():
        sc_gt = max(1, int(sdata["gt_plates"]))
        sc_tp = int(sdata["tp"])
        sc_cer = sdata["edit_dist"] / float(max(1, int(sdata["gt_chars"])))
        by_script[scr] = {
            "gt_plates": int(sdata["gt_plates"]),
            "true_positives": sc_tp,
            "recall": round(sc_tp / float(sc_gt), 4),
            "cer": round(sc_cer, 4),
            "exact_match_on_detected": round(
                sdata["exact_matches"] / float(sc_tp), 4
            )
            if sc_tp > 0
            else 0.0,
            "end_to_end_accuracy": round(sdata["exact_matches"] / float(sc_gt), 4),
        }

    return EvaluationSummary(
        dataset_source=dataset_source,
        sample_count=len(samples),
        gt_plate_count=gt_total,
        predicted_plate_count=pred_total,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        detection_precision=round(precision, 4),
        detection_recall=round(recall, 4),
        mean_iou=round(mean_iou, 4),
        missed_plate_rate=round(missed_rate, 4),
        false_detection_rate=round(false_det_rate, 4),
        cer=round(cer, 4),
        character_accuracy=round(char_acc, 4),
        exact_plate_match_accuracy=round(exact_acc, 4),
        end_to_end_accuracy=round(e2e_acc, 4),
        per_sample_details=details,
        by_script=by_script,
        detection_failure_rate=round(failed_samples / float(n_samples), 4),
        fallback_rate=round(fallback_samples / float(n_samples), 4),
        abstention_rate=round(abstained_preds / float(max(1, pred_total)), 4)
        if pred_total > 0
        else 0.0,
    )


def render_egyptian_plate_crop(
    letters: str,
    digits: str,
    *,
    width: int = 420,
    height: int = 210,
    header_color_bgr: tuple[int, int, int] = (195, 95, 20),
) -> np.ndarray:
    """Render a clean synthetic Egyptian license plate image using Qt's native Arabic shaping."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    qimg = QImage(width, height, QImage.Format.Format_RGB888)
    qimg.fill(QColor(246, 247, 249))
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Outer plate frame
    painter.setPen(QColor(35, 38, 44))
    painter.drawRect(1, 1, width - 3, height - 3)

    # Colored Egyptian governorate/class top band (BGR -> RGB for QColor)
    hb, hg, hr = header_color_bgr
    header_h = int(round(height * 0.29))
    painter.fillRect(2, 2, width - 4, header_h, QColor(hr, hg, hb))

    painter.setPen(QColor(255, 255, 255))
    painter.setFont(QFont("Arial", max(12, height // 10), QFont.Weight.Bold))
    painter.drawText(8, 2, width // 2 - 12, header_h, Qt.AlignmentFlag.AlignCenter, "EGYPT")
    painter.setFont(QFont("Tahoma", max(13, height // 9), QFont.Weight.Bold))
    painter.drawText(width // 2 + 4, 2, width // 2 - 12, header_h, Qt.AlignmentFlag.AlignCenter, "مصر")

    # Vertical separator and main body letters + digits
    painter.setPen(QColor(45, 48, 55))
    painter.drawLine(width // 2, header_h + 4, width // 2, height - 6)

    painter.setPen(QColor(18, 20, 24))
    painter.setFont(QFont("Tahoma", max(18, int(height * 0.17)), QFont.Weight.Bold))
    body_y = header_h + 6
    body_h = height - header_h - 12
    painter.drawText(8, body_y, width // 2 - 14, body_h, Qt.AlignmentFlag.AlignCenter, digits)
    painter.drawText(width // 2 + 6, body_y, width // 2 - 14, body_h, Qt.AlignmentFlag.AlignCenter, letters)
    painter.end()

    ptr = qimg.bits()
    arr = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((height, qimg.bytesPerLine()))[:, : width * 3]
        .reshape((height, width, 3))
        .copy()
    )
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def generate_synthetic_vehicle_scene(
    plates_spec: list[tuple[str, str]],
    *,
    condition: str = "clean",
    scene_width: int = 960,
    scene_height: int = 640,
) -> tuple[np.ndarray, list[GroundTruthPlate]]:
    """Generate a controlled synthetic vehicle rear scene with 1 or 2 Egyptian plates.

    Note: Used strictly for reproducible unit/integration testing and controlled
    pipeline evaluation; synthetic renders do NOT represent real-world street accuracy.
    """
    bg_val = (42, 46, 54) if condition == "low_light" else (82, 88, 96)
    scene = np.full((scene_height, scene_width, 3), bg_val, dtype=np.uint8)
    # Road and horizon bands
    cv2.rectangle(scene, (0, int(scene_height * 0.65)), (scene_width, scene_height), (52, 54, 58), -1)

    n_cars = max(1, min(2, len(plates_spec)))
    gt_plates: list[GroundTruthPlate] = []

    if n_cars == 1:
        car_boxes = [(190, 120, 770, 540)]
    else:
        car_boxes = [(40, 150, 460, 520), (500, 150, 920, 520)]

    for idx, (letters, digits) in enumerate(plates_spec[:n_cars]):
        cx1, cy1, cx2, cy2 = car_boxes[idx]
        cw = cx2 - cx1
        ch = cy2 - cy1
        # Vehicle body, rear window, tail lights, bumper
        car_color = (105, 118, 134) if idx == 0 else (130, 110, 95)
        cv2.rectangle(scene, (cx1, cy1), (cx2, cy2), car_color, -1)
        cv2.rectangle(
            scene,
            (cx1 + int(cw * 0.12), cy1 + int(ch * 0.08)),
            (cx2 - int(cw * 0.12), cy1 + int(ch * 0.40)),
            (32, 36, 44),
            -1,
        )
        cv2.rectangle(
            scene,
            (cx1 + int(cw * 0.05), cy1 + int(ch * 0.46)),
            (cx1 + int(cw * 0.20), cy1 + int(ch * 0.58)),
            (40, 40, 210),
            -1,
        )
        cv2.rectangle(
            scene,
            (cx2 - int(cw * 0.20), cy1 + int(ch * 0.46)),
            (cx2 - int(cw * 0.05), cy1 + int(ch * 0.58)),
            (40, 40, 210),
            -1,
        )

        pw = 136 if condition == "small" else (196 if n_cars == 1 else 160)
        ph = int(round(pw * 0.5))
        plate_raw = render_egyptian_plate_crop(letters, digits)
        plate_resized = cv2.resize(plate_raw, (pw, ph), interpolation=cv2.INTER_AREA)

        px1 = cx1 + (cw - pw) // 2
        py1 = cy1 + int(ch * 0.60)
        px2 = px1 + pw
        py2 = py1 + ph

        # Draw a realistic dark license-plate bumper recess around the plate mount
        cv2.rectangle(
            scene,
            (px1 - 10, py1 - 6),
            (px2 + 10, py2 + 6),
            (32, 34, 38),
            -1,
        )

        if condition == "tilted":
            pad_w, pad_h = pw + 24, ph + 24
            holder = np.full((pad_h, pad_w, 3), (32, 34, 38), dtype=np.uint8)
            holder[12 : 12 + ph, 12 : 12 + pw] = plate_resized
            rot_m = cv2.getRotationMatrix2D((pad_w / 2.0, pad_h / 2.0), 6.0, 1.0)
            rotated = cv2.warpAffine(
                holder, rot_m, (pad_w, pad_h), borderValue=(32, 34, 38)
            )
            scene[py1 - 12 : py1 - 12 + pad_h, px1 - 12 : px1 - 12 + pad_w] = rotated
        else:
            scene[py1:py2, px1:px2] = plate_resized

        from anpr.normalizer import to_western_digits

        gt_plates.append(
            GroundTruthPlate(
                bbox=BoundingBox(px1, py1, px2, py2),
                letters=letters,
                digits_western=to_western_digits(digits),
            )
        )

    if condition == "low_light":
        scene = np.clip(scene.astype(np.float32) * 0.52, 0, 255).astype(np.uint8)
    elif condition == "blur":
        scene = cv2.GaussianBlur(scene, (5, 5), 1.1)
    elif condition == "noise":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 10.0, scene.shape)
        scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif condition == "uneven_light":
        grad = np.linspace(0.55, 1.15, scene_width, dtype=np.float32)[None, :, None]
        scene = np.clip(scene.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    return scene, gt_plates


def render_latin_plate_crop(
    plate_text: str,
    *,
    style: str = "plain",
    width: int = 480,
    height: int = 112,
) -> np.ndarray:
    """Render a clean synthetic English / international Latin license plate crop."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    if style == "uk":
        bg = QColor(245, 210, 35)
        fg = QColor(15, 15, 15)
    elif style == "us":
        bg = QColor(248, 248, 250)
        fg = QColor(20, 42, 118)
    else:
        bg = QColor(246, 247, 249)
        fg = QColor(16, 18, 22)

    qimg = QImage(width, height, QImage.Format.Format_RGB888)
    qimg.fill(bg)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(28, 30, 36))
    painter.drawRect(1, 1, width - 3, height - 3)

    x_off = 8
    if style == "eu":
        band_w = int(round(width * 0.09))
        painter.fillRect(2, 2, band_w, height - 4, QColor(0, 51, 153))
        x_off = band_w + 8

    painter.setPen(fg)
    painter.setFont(QFont("Arial", max(22, int(height * 0.44)), QFont.Weight.Bold))
    painter.drawText(x_off, 4, width - x_off - 8, height - 8, Qt.AlignmentFlag.AlignCenter, plate_text)
    painter.end()

    ptr = qimg.bits()
    arr = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((height, qimg.bytesPerLine()))[:, : width * 3]
        .reshape((height, width, 3))
        .copy()
    )
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def render_mixed_plate_crop(
    latin_text: str,
    arabic_text: str,
    *,
    width: int = 520,
    height: int = 120,
) -> np.ndarray:
    """Render a clean synthetic mixed Arabic + Latin license plate crop."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    qimg = QImage(width, height, QImage.Format.Format_RGB888)
    qimg.fill(QColor(246, 247, 249))
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(28, 30, 36))
    painter.drawRect(1, 1, width - 3, height - 3)

    painter.setPen(QColor(16, 18, 22))
    painter.setFont(QFont("Tahoma", max(22, int(height * 0.34)), QFont.Weight.Bold))
    painter.drawText(8, 4, width // 2 - 12, height - 8, Qt.AlignmentFlag.AlignCenter, latin_text)
    painter.drawText(width // 2 + 4, 4, width // 2 - 12, height - 8, Qt.AlignmentFlag.AlignCenter, arabic_text)
    painter.end()

    ptr = qimg.bits()
    arr = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((height, qimg.bytesPerLine()))[:, : width * 3]
        .reshape((height, width, 3))
        .copy()
    )
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def generate_synthetic_bilingual_scene(
    plates_spec: list[tuple[str, str]],
    *,
    condition: str = "clean",
    scene_width: int = 960,
    scene_height: int = 640,
) -> tuple[np.ndarray, list[GroundTruthPlate]]:
    """Generate a controlled synthetic vehicle rear scene with Latin or mixed plates.

    Each item in ``plates_spec`` is ``(expected_text, style)`` where ``style`` is
    ``"plain"``, ``"eu"``, ``"uk"``, or ``"us"``. Strictly synthetic for reproducible testing.
    """
    bg_val = (42, 46, 54) if condition == "low_light" else (82, 88, 96)
    scene = np.full((scene_height, scene_width, 3), bg_val, dtype=np.uint8)
    cv2.rectangle(scene, (0, int(scene_height * 0.65)), (scene_width, scene_height), (52, 54, 58), -1)

    n_cars = max(1, min(2, len(plates_spec)))
    car_boxes = (
        [(190, 120, 770, 540)]
        if n_cars == 1
        else [(40, 150, 460, 520), (500, 150, 920, 520)]
    )
    gt_plates: list[GroundTruthPlate] = []

    for idx, (plate_txt, style) in enumerate(plates_spec[:n_cars]):
        cx1, cy1, cx2, cy2 = car_boxes[idx]
        cw = cx2 - cx1
        ch = cy2 - cy1
        car_color = (105, 118, 134) if idx == 0 else (130, 110, 95)
        cv2.rectangle(scene, (cx1, cy1), (cx2, cy2), car_color, -1)
        cv2.rectangle(
            scene,
            (cx1 + int(cw * 0.12), cy1 + int(ch * 0.08)),
            (cx2 - int(cw * 0.12), cy1 + int(ch * 0.40)),
            (32, 36, 44),
            -1,
        )
        cv2.rectangle(
            scene,
            (cx1 + int(cw * 0.05), cy1 + int(ch * 0.46)),
            (cx1 + int(cw * 0.20), cy1 + int(ch * 0.58)),
            (40, 40, 210),
            -1,
        )
        cv2.rectangle(
            scene,
            (cx2 - int(cw * 0.20), cy1 + int(ch * 0.46)),
            (cx2 - int(cw * 0.05), cy1 + int(ch * 0.58)),
            (40, 40, 210),
            -1,
        )

        pw = 228 if n_cars == 1 else 188
        ph = int(round(pw * 112.0 / 480.0))
        plate_raw = render_latin_plate_crop(plate_txt, style=style)
        plate_resized = cv2.resize(plate_raw, (pw, ph), interpolation=cv2.INTER_AREA)

        px1 = cx1 + (cw - pw) // 2
        py1 = cy1 + int(ch * 0.62)
        px2 = px1 + pw
        py2 = py1 + ph

        cv2.rectangle(scene, (px1 - 10, py1 - 6), (px2 + 10, py2 + 6), (32, 34, 38), -1)
        scene[py1:py2, px1:px2] = plate_resized

        gt_plates.append(
            GroundTruthPlate(
                bbox=BoundingBox(px1, py1, px2, py2),
                letters="",
                digits_western="",
                expected_text=plate_txt,
                script_type="LATIN",
            )
        )

    if condition == "low_light":
        scene = np.clip(scene.astype(np.float32) * 0.52, 0, 255).astype(np.uint8)
    elif condition == "blur":
        scene = cv2.GaussianBlur(scene, (5, 5), 1.1)
    elif condition == "noise":
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 10.0, scene.shape)
        scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return scene, gt_plates
