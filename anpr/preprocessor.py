# ============================================================
# PIXELLAB ANPR: STAGE 5 — ADAPTIVE PLATE PREPROCESSING
# SEARCH TAG: PX:ANPR:PREPROCESSOR
# PURPOSE: Generate targeted preprocessing variants for OCR without mutating original crop.
# ============================================================
"""Stage 5 image preprocessing variants tailored for Arabic license plate OCR."""

from __future__ import annotations

import cv2
import numpy as np

from anpr.models import PreprocessedVariant


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def upscale_if_small(image: np.ndarray, *, target_min_height: int = 128) -> np.ndarray:
    """Upscale low-resolution plate crops using bicubic interpolation."""
    h, w = image.shape[:2]
    if h >= target_min_height:
        return image.copy()
    scale = target_min_height / float(max(1, h))
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def detect_egyptian_header_split_y(plate_bgr: np.ndarray) -> int | None:
    """Estimate the bottom y-coordinate of an Egyptian colored top header band, if present.

    Egyptian plates typically place a colored governorate/country band (``مصر`` / ``EGYPT``)
    across the top ~24-36% of the plate height. Stripping that band as an optional candidate
    prevents header glyphs from interfering with single-line plate recognition.
    """
    h, w = plate_bgr.shape[:2]
    if h < 48 or w < 60:
        return None
    hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    top_start = int(round(h * 0.16))
    top_end = int(round(h * 0.42))
    if top_end <= top_start + 4:
        return None

    # Compare saturation/brightness transition across upper region vs lower body
    top_sat = float(np.mean(sat[:top_start, :]))
    body_sat = float(np.mean(sat[top_end:, :]))
    row_means = np.mean(val[top_start:top_end, :], axis=1)
    grad = np.abs(np.diff(row_means))
    if grad.size == 0:
        return None

    best_rel = int(np.argmax(grad))
    split_y = top_start + best_rel + 1
    if (top_sat - body_sat > 28.0) or float(grad[best_rel]) > 22.0:
        if int(0.18 * h) <= split_y <= int(0.40 * h):
            return split_y
    return None


def build_preprocessing_variants(plate_crop: np.ndarray) -> list[PreprocessedVariant]:
    """Build a small set of clean preprocessing candidates for OCR evaluation.

    The original ``plate_crop`` is never mutated.
    """
    bgr = _to_bgr(plate_crop)
    upscaled = upscale_if_small(bgr, target_min_height=144)

    # Variant 1: Upscaled original (preserves natural plate colors for DBNet + Rec)
    variants: list[PreprocessedVariant] = [
        PreprocessedVariant(
            name="original_upscaled",
            image=upscaled,
            description="Bicubic upscaled color crop preserving native contrast",
        )
    ]

    # Variant 2: YCrCb CLAHE luminance enhancement + gentle bilateral denoise + unsharp mask
    ycrcb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    y_eq = clahe.apply(y_ch)
    y_den = cv2.bilateralFilter(y_eq, d=5, sigmaColor=35, sigmaSpace=35)
    blur = cv2.GaussianBlur(y_den, (0, 0), sigmaX=1.2)
    y_sharp = cv2.addWeighted(y_den, 1.35, blur, -0.35, 0)
    clahe_bgr = cv2.cvtColor(cv2.merge((y_sharp, cr_ch, cb_ch)), cv2.COLOR_YCrCb2BGR)
    variants.append(
        PreprocessedVariant(
            name="clahe_luminance_sharpened",
            image=clahe_bgr,
            description="Luminance CLAHE + bilateral denoise + gentle unsharp enhancement",
        )
    )

    # Variant 3: Illumination-normalized grayscale (handles shadows / low-light / glare)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    norm = cv2.divide(gray, np.maximum(background, 1), scale=255)
    norm_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(norm)
    variants.append(
        PreprocessedVariant(
            name="illumination_normalized",
            image=cv2.cvtColor(norm_clahe, cv2.COLOR_GRAY2BGR),
            description="Morphological background division + adaptive contrast normalization",
        )
    )

    # Variant 4 (optional Egyptian header strip): lower body only when a top header band is detected
    split_y = detect_egyptian_header_split_y(upscaled)
    if split_y is not None and (upscaled.shape[0] - split_y) >= 48:
        body_only = upscaled[split_y:, :].copy()
        variants.append(
            PreprocessedVariant(
                name="body_header_stripped",
                image=body_only,
                description="Main plate body below detected top header band",
                is_header_stripped=True,
            )
        )

    return variants
