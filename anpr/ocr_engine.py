# ============================================================
# PIXELLAB ANPR: STAGE 6 — ARABIC OCR RECOGNITION ENGINE
# SEARCH TAG: PX:ANPR:OCR
# PURPOSE: Pure ONNX Runtime PP-OCRv5 DBNet text detection + Arabic CTC recognition.
# ============================================================
"""Stage 6 Arabic OCR service powered by ONNX Runtime and PP-OCRv5 mobile models."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from anpr.exceptions import InferenceError, ModelLoadError
from anpr.model_manager import ModelManager
from anpr.models import (
    BoundingBox,
    CharacterConfidence,
    OCRResult,
    OCRVariantResult,
    PreprocessedVariant,
)
from anpr.normalizer import identify_script, is_arabic_letter, is_latin_letter

logger = logging.getLogger(__name__)


class ArabicOCREngine(Protocol):
    """Replaceable service interface for bilingual Arabic/Latin plate text recognition."""

    name: str

    def is_ready(self) -> bool:
        """Return ``True`` if OCR model weights are ready locally."""

    def recognize(
        self,
        variants: list[PreprocessedVariant],
        *,
        is_arabic_plate: bool = True,
    ) -> OCRResult:
        """Run recognition across preprocessing ``variants`` and return the best ``OCRResult``."""


BilingualOCREngine = ArabicOCREngine


def visual_ltr_to_logical(
    raw_visual: str,
    char_confidences: list[CharacterConfidence] | None = None,
) -> tuple[str, list[CharacterConfidence]]:
    """Convert visual left-to-right CTC Arabic output into logical Unicode order.

    Empirical verification on ``arabic_PP-OCRv5_rec_mobile.onnx`` shows that its CTC
    head scans left-to-right across image columns (`x=0 -> W`). Consequently:
    - Digit runs (both Western `0-9` and Arabic-Indic `٠-٩`) are already in logical order.
    - Contiguous Arabic-letter runs (including separating spaces between Arabic letters)
      appear in reversed visual order and must be reversed back into logical Unicode order.

    This function reverses ONLY contiguous Arabic-letter segments and preserves digit/Latin
    runs verbatim without altering any recognized character.
    """
    if not raw_visual:
        return "", []

    confs = (
        list(char_confidences)
        if char_confidences and len(char_confidences) == len(raw_visual)
        else [CharacterConfidence(ch, 1.0) for ch in raw_visual]
    )

    _ARABIC_BRIDGE_SEPARATORS = frozenset(" -.|/")

    def _is_arabic_run_char(idx: int) -> bool:
        ch = raw_visual[idx]
        if is_arabic_letter(ch):
            return True
        if ch in _ARABIC_BRIDGE_SEPARATORS:
            k_prev = idx - 1
            while k_prev >= 0 and raw_visual[k_prev] in _ARABIC_BRIDGE_SEPARATORS:
                k_prev -= 1
            k_next = idx + 1
            while k_next < len(raw_visual) and raw_visual[k_next] in _ARABIC_BRIDGE_SEPARATORS:
                k_next += 1
            prev_ar = k_prev >= 0 and is_arabic_letter(raw_visual[k_prev])
            next_ar = k_next < len(raw_visual) and is_arabic_letter(raw_visual[k_next])
            return prev_ar and next_ar
        return False

    out_chars: list[str] = []
    out_confs: list[CharacterConfidence] = []
    n = len(raw_visual)
    i = 0
    while i < n:
        if _is_arabic_run_char(i):
            j = i
            while j < n and _is_arabic_run_char(j):
                j += 1
            seg_chars = list(reversed(raw_visual[i:j]))
            seg_confs = list(reversed(confs[i:j]))
            out_chars.extend(seg_chars)
            out_confs.extend(seg_confs)
            i = j
        else:
            out_chars.append(raw_visual[i])
            out_confs.append(confs[i])
            i += 1

    return "".join(out_chars), out_confs


def _has_arabic_or_digit(text: str) -> bool:
    """Return ``True`` when recognized text contains Arabic letters, Latin letters, or digits."""
    for ch in text:
        if is_arabic_letter(ch) or is_latin_letter(ch) or ch.isdigit():
            return True
    return False


def _score_variant_candidate(text: str, confidence: float | None) -> float:
    """Rank preprocessing and decoding candidates transparently across Arabic & Latin."""
    if not text or not text.strip():
        return -1.0
    conf = float(confidence) if confidence is not None else 0.0
    ar_count = sum(1 for ch in text if is_arabic_letter(ch))
    lat_upper = sum(1 for ch in text if "A" <= ch <= "Z")
    lat_lower = sum(1 for ch in text if "a" <= ch <= "z")
    digit_count = sum(1 for ch in text if ch.isdigit())
    noise_count = sum(
        1
        for ch in text
        if not (
            is_arabic_letter(ch)
            or is_latin_letter(ch)
            or ch.isdigit()
            or ch.isspace()
            or ch == "-"
        )
    )

    alnum_count = ar_count + lat_upper + digit_count
    script_bonus = 0.08 if (ar_count > 0 or lat_upper > 0) else 0.0
    digit_bonus = 0.06 if digit_count > 0 else 0.0
    length_bonus = min(alnum_count, 10) * 0.025
    # Penalize garbled lowercase noise and punctuation clutter on plates
    lower_penalty = 0.045 * lat_lower
    noise_penalty = 0.05 * noise_count
    return conf + script_bonus + digit_bonus + length_bonus - lower_penalty - noise_penalty


@dataclass
class _DetectedTextLine:
    bbox: BoundingBox
    crop: np.ndarray
    is_header: bool


def _deduplicate_bboxes(boxes: list[BoundingBox]) -> list[BoundingBox]:
    """Suppress nested or strongly overlapping text-line boxes while preserving distinct lines."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: -b.area)
    kept: list[BoundingBox] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if cand.iou(prev) >= 0.45:
                duplicate = True
                break
            ix1 = max(cand.x1, prev.x1)
            iy1 = max(cand.y1, prev.y1)
            ix2 = min(cand.x2, prev.x2)
            iy2 = min(cand.y2, prev.y2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            min_area = max(1, min(cand.area, prev.area))
            if (inter / float(min_area)) >= 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda b: (b.x1, b.y1))
    return kept


def _sort_boxes_reading_order_ltr(
    items: list[tuple[BoundingBox, str, list[CharacterConfidence]]],
) -> list[tuple[BoundingBox, str, list[CharacterConfidence]]]:
    """Cluster text boxes into horizontal rows (top-to-bottom) and sort left-to-right."""
    if len(items) <= 1:
        return list(items)
    by_y = sorted(items, key=lambda it: ((it[0].y1 + it[0].y2) * 0.5, it[0].x1))
    rows: list[list[tuple[BoundingBox, str, list[CharacterConfidence]]]] = []
    for item in by_y:
        cy = (item[0].y1 + item[0].y2) * 0.5
        placed = False
        for row in rows:
            rep = row[0][0]
            rep_cy = (rep.y1 + rep.y2) * 0.5
            tol = max(6.0, 0.55 * float(min(item[0].height, rep.height)))
            if abs(cy - rep_cy) <= tol:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    rows.sort(
        key=lambda r: sum((it[0].y1 + it[0].y2) * 0.5 for it in r) / float(len(r))
    )
    ordered: list[tuple[BoundingBox, str, list[CharacterConfidence]]] = []
    for row in rows:
        row.sort(key=lambda it: (it[0].x1, it[0].y1))
        ordered.extend(row)
    return ordered


class PaddleOnnxArabicOCREngine:
    """PP-OCRv5 DBNet + Bilingual Arabic/Latin CTC ONNX recognition engine on CPU."""

    name: str = "PP-OCRv5 Bilingual Arabic/Latin + DBNet (ONNX Runtime CPU)"

    def __init__(
        self,
        det_model_path: str | Path | None = None,
        rec_model_path: str | Path | None = None,
        model_manager: ModelManager | None = None,
        *,
        det_thresh: float = 0.28,
        unclip_ratio: float = 1.55,
    ) -> None:
        self._det_path = Path(det_model_path) if det_model_path is not None else None
        self._rec_path = Path(rec_model_path) if rec_model_path is not None else None
        self._model_manager = model_manager or ModelManager()
        self._det_thresh = det_thresh
        self._unclip_ratio = unclip_ratio

        self._lock = threading.Lock()
        self._det_session = None
        self._rec_session = None
        self._det_input_name = "x"
        self._rec_input_name = "x"
        self._char_list: list[str] = []

    def is_ready(self) -> bool:
        if self._det_session is not None and self._rec_session is not None:
            return True
        if self._det_path is not None and self._rec_path is not None:
            return self._det_path.is_file() and self._rec_path.is_file()
        st = self._model_manager.get_status(verify_hash=True)
        return bool(
            st["text_detector"]["present"]
            and st["text_detector"]["integrity_ok"]
            and st["arabic_ocr"]["present"]
            and st["arabic_ocr"]["integrity_ok"]
        )

    def _ensure_sessions(self) -> None:
        if self._det_session is not None and self._rec_session is not None:
            return
        with self._lock:
            if self._det_session is not None and self._rec_session is not None:
                return
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ModelLoadError("onnxruntime is required for Arabic OCR inference.") from exc

            det_path = (
                self._det_path
                if self._det_path is not None
                else self._model_manager.resolve_model_path("text_detector", verify_hash=True)
            )
            rec_path = (
                self._rec_path
                if self._rec_path is not None
                else self._model_manager.resolve_model_path("arabic_ocr", verify_hash=True)
            )

            try:
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 2

                det_sess = ort.InferenceSession(
                    str(det_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                rec_sess = ort.InferenceSession(
                    str(rec_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )

                meta = rec_sess.get_modelmeta().custom_metadata_map
                raw_chars = meta.get("character", "").splitlines()
                if not raw_chars:
                    raise ModelLoadError(
                        f"Missing 'character' dictionary in ONNX metadata of {rec_path.name}"
                    )

                self._det_input_name = det_sess.get_inputs()[0].name
                self._rec_input_name = rec_sess.get_inputs()[0].name
                self._char_list = ["blank", *raw_chars, " "]
                self._det_session = det_sess
                self._rec_session = rec_sess
                logger.info("Initialized PP-OCRv5 det & Arabic rec ONNX sessions.")
            except ModelLoadError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(f"Failed to load PP-OCRv5 ONNX sessions: {exc}") from exc

    def _detect_text_lines(self, plate_bgr: np.ndarray, *, header_filter: bool = True) -> list[_DetectedTextLine]:
        """Run DBNet text detection using pure OpenCV contour unclipping (no pyclipper/shapely)."""
        assert self._det_session is not None
        h, w = plate_bgr.shape[:2]
        if h < 16 or w < 16:
            return []

        nh = max(32, int(round(h / 32.0) * 32))
        nw = max(32, int(round(w / 32.0) * 32))
        resized = cv2.resize(plate_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb_norm = (resized[:, :, ::-1] - mean) / std
        tensor = rgb_norm.transpose((2, 0, 1))[None, ...].astype(np.float32)

        prob_map = self._det_session.run(None, {self._det_input_name: tensor})[0][0, 0]
        mask = (prob_map > self._det_thresh).astype(np.uint8) * 255
        # RETR_EXTERNAL avoids inner character holes (e.g. O, 0, B, 8, D) spawning duplicate boxes.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        sx = w / float(nw)
        sy = h / float(nh)
        raw_boxes: list[BoundingBox] = []

        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 6:
                continue
            # Unclip box proportionally using text line height (not wide word width)
            pad_x = max(4.0, min(bh * 0.28, bw * 0.30))
            pad_y = max(3.0, (bh * self._unclip_ratio - bh) * 0.65)
            x1 = int(round((bx - pad_x) * sx))
            y1 = int(round((by - pad_y) * sy))
            x2 = int(round((bx + bw + pad_x) * sx))
            y2 = int(round((by + bh + pad_y) * sy))
            bbox = BoundingBox(x1, y1, x2, y2).clamp(w, h)
            if bbox.is_valid(min_width=10, min_height=8):
                raw_boxes.append(bbox)

        deduped = _deduplicate_bboxes(raw_boxes)
        lines: list[_DetectedTextLine] = []
        allow_header_drop = header_filter and len(deduped) >= 2
        for bbox in deduped:
            cy_ratio = ((bbox.y1 + bbox.y2) * 0.5) / float(h)
            is_header = bool(allow_header_drop and cy_ratio < 0.36 and bbox.height < 0.40 * h)
            crop = plate_bgr[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2].copy()
            lines.append(_DetectedTextLine(bbox=bbox, crop=crop, is_header=is_header))

        return lines

    def _recognize_single_line(self, line_bgr: np.ndarray) -> tuple[str, float | None, list[CharacterConfidence]]:
        """Run CTC recognition on one cropped text line."""
        assert self._rec_session is not None
        h, w = line_bgr.shape[:2]
        if h < 4 or w < 4:
            return "", None, []

        img_h, img_w = 48, 320
        ratio = w / float(h)
        max_wh = max(img_w / float(img_h), ratio)
        target_w = max(img_w, int(img_h * max_wh))
        resized_w = min(target_w, max(1, int(math.ceil(img_h * ratio))))

        resized = cv2.resize(line_bgr, (resized_w, img_h), interpolation=cv2.INTER_CUBIC).astype(
            np.float32
        )
        resized = (resized.transpose((2, 0, 1)) / 255.0 - 0.5) / 0.5
        padded = np.zeros((3, img_h, target_w), dtype=np.float32)
        padded[:, :, :resized_w] = resized

        logits = self._rec_session.run(None, {self._rec_input_name: padded[None, ...]})[0]
        idx = logits.argmax(axis=2)[0]
        probs = logits.max(axis=2)[0]

        selection = np.ones(len(idx), dtype=bool)
        selection[1:] = idx[1:] != idx[:-1]
        selection &= idx != 0

        token_ids = idx[selection]
        token_probs = probs[selection]
        if token_ids.size == 0:
            return "", None, []

        chars: list[str] = []
        char_confs: list[CharacterConfidence] = []
        for tid, prob in zip(token_ids, token_probs):
            if 0 <= int(tid) < len(self._char_list):
                ch = self._char_list[int(tid)]
                chars.append(ch)
                char_confs.append(CharacterConfidence(char=ch, confidence=round(float(prob), 5)))

        raw_text = "".join(chars)
        mean_conf = float(np.mean([c.confidence for c in char_confs])) if char_confs else None
        return raw_text, (round(mean_conf, 5) if mean_conf is not None else None), char_confs

    def _recognize_variant(
        self, variant: PreprocessedVariant
    ) -> OCRVariantResult:
        t0 = time.perf_counter()
        img = variant.image

        # 1. Evaluate DBNet text-box detection + per-box recognition on the variant
        lines = self._detect_text_lines(img, header_filter=not variant.is_header_stripped)
        header_filtered = sum(1 for ln in lines if ln.is_header)
        body_lines = [ln for ln in lines if not ln.is_header]

        dbnet_result: OCRVariantResult | None = None
        if body_lines:
            box_entries: list[tuple[BoundingBox, str, str, list[CharacterConfidence]]] = []
            for ln in body_lines:
                raw, _conf, c_confs = self._recognize_single_line(ln.crop)
                logical, log_confs = visual_ltr_to_logical(raw, c_confs)
                cleaned = logical.strip()
                if not cleaned:
                    continue
                box_entries.append((ln.bbox, raw, cleaned, log_confs))

            # Filter Egyptian banner header words ("مصر", "EGYPT") only when other body boxes remain
            if len(box_entries) > 1:
                filtered_entries: list[tuple[BoundingBox, str, str, list[CharacterConfidence]]] = []
                for entry in box_entries:
                    if entry[2] in ("مصر", "EGYPT", "Egypt", "egypt"):
                        header_filtered += 1
                    else:
                        filtered_entries.append(entry)
                if filtered_entries:
                    box_entries = filtered_entries

            if box_entries:
                all_text = " ".join(e[2] for e in box_entries)
                has_any_arabic = any(is_arabic_letter(c) for c in all_text)
                has_any_latin = any(is_latin_letter(c) for c in all_text)
                box_raws = [e[1] for e in box_entries]
                text_boxes = [e[0] for e in box_entries]
                all_confs: list[CharacterConfidence] = []

                if has_any_arabic and not has_any_latin:
                    # Pure Arabic Egyptian plate ordering: right-to-left Arabic letters then digits
                    ar_parts: list[tuple[int, str, list[CharacterConfidence]]] = []
                    digit_parts: list[tuple[int, str, list[CharacterConfidence]]] = []
                    other_parts: list[tuple[int, str, list[CharacterConfidence]]] = []
                    for bbox, _raw, cleaned, log_confs in box_entries:
                        has_ar = any(is_arabic_letter(c) for c in cleaned)
                        has_dig = any(c.isdigit() for c in cleaned)
                        if has_ar and not has_dig:
                            ar_parts.append((bbox.x1, cleaned, log_confs))
                        elif has_dig and not has_ar:
                            digit_parts.append((bbox.x1, cleaned, log_confs))
                        else:
                            other_parts.append((bbox.x1, cleaned, log_confs))
                    ar_parts.sort(key=lambda item: -item[0])
                    digit_parts.sort(key=lambda item: item[0])
                    other_parts.sort(key=lambda item: item[0])
                    ordered_texts: list[str] = []
                    for _x1, txt, cc in ar_parts:
                        ordered_texts.append(txt)
                        all_confs.extend(cc)
                    for _x1, txt, cc in other_parts:
                        ordered_texts.append(txt)
                        all_confs.extend(cc)
                    for _x1, txt, cc in digit_parts:
                        ordered_texts.append(txt)
                        all_confs.extend(cc)
                else:
                    # Latin, Mixed, or Digit-only: preserve natural visual row-by-row LTR reading order
                    ltr_items = _sort_boxes_reading_order_ltr(
                        [(e[0], e[2], e[3]) for e in box_entries]
                    )
                    ordered_texts = []
                    text_boxes = []
                    for bbox, txt, cc in ltr_items:
                        ordered_texts.append(txt)
                        text_boxes.append(bbox)
                        all_confs.extend(cc)

                raw_joined = " | ".join(box_raws)
                logical_joined = " ".join(ordered_texts).strip()
                non_space_confs = [c.confidence for c in all_confs if not c.char.isspace()]
                mean_conf = (
                    round(float(np.mean(non_space_confs)), 5) if non_space_confs else None
                )
                dbnet_result = OCRVariantResult(
                    variant_name=f"{variant.name}[dbnet]",
                    raw_text=raw_joined,
                    logical_text=logical_joined,
                    confidence=mean_conf,
                    char_confidences=all_confs,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    text_boxes=text_boxes,
                    header_boxes_filtered=header_filtered,
                    script_type=identify_script(logical_joined),
                )

        # 2. Direct single-line recognition competes cleanly against DBNet (rescues fragmented Latin fonts)
        raw_full, conf_full, cc_full = self._recognize_single_line(img)
        logical_full, log_cc_full = visual_ltr_to_logical(raw_full, cc_full)
        logical_full_clean = logical_full.strip()
        direct_result = OCRVariantResult(
            variant_name=f"{variant.name}[direct]",
            raw_text=raw_full,
            logical_text=logical_full_clean,
            confidence=conf_full,
            char_confidences=log_cc_full,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            text_boxes=[],
            header_boxes_filtered=header_filtered,
            script_type=identify_script(logical_full_clean),
        )

        if dbnet_result is None:
            return direct_result

        db_score = _score_variant_candidate(dbnet_result.logical_text, dbnet_result.confidence)
        # Small preference for header-filtered Arabic DBNet boxes so banner text does not pollute score
        if header_filtered > 0 and dbnet_result.script_type == "ARABIC":
            db_score += 0.03
        dir_score = _score_variant_candidate(direct_result.logical_text, direct_result.confidence)
        return direct_result if dir_score > db_score + 0.01 else dbnet_result

    def recognize(
        self,
        variants: list[PreprocessedVariant],
        *,
        is_arabic_plate: bool = True,
    ) -> OCRResult:
        """Evaluate preprocessing variants and return the highest-scoring bilingual OCR result."""
        del is_arabic_plate
        if not variants:
            raise InferenceError("At least one preprocessed plate variant is required for OCR.")

        self._ensure_sessions()

        evaluated: list[OCRVariantResult] = []
        best_idx = 0
        best_score = -999.0

        for idx, var in enumerate(variants):
            res = self._recognize_variant(var)
            evaluated.append(res)
            score = _score_variant_candidate(res.logical_text, res.confidence)
            if score > best_score:
                best_score = score
                best_idx = idx

        best = evaluated[best_idx]
        selected_variant_img = variants[best_idx].image
        warnings: list[str] = []
        if not _has_arabic_or_digit(best.logical_text):
            warnings.append("OCR could not extract clear Arabic letters, Latin letters, or digits from the plate.")

        return OCRResult(
            raw_text=best.raw_text,
            logical_text=best.logical_text,
            confidence=best.confidence,
            char_confidences=best.char_confidences,
            selected_variant=best.variant_name,
            preprocessed_image=selected_variant_img.copy(),
            variants_evaluated=evaluated,
            engine_name=self.name,
            warnings=warnings,
            script_type=identify_script(best.logical_text),
        )
