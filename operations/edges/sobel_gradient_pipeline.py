# ============================================================
# PIXELLAB OPERATION: COMPLETE SOBEL GRADIENT PIPELINE (W9)
# SEARCH TAG: PX:EDGES:SOBEL_GRADIENT_PIPELINE
# ORIGINAL SOURCE: Lecture W9 (Sobel Edge Detection 6-Stage Pipeline)
# PURPOSE: Expose Original, Gx, Gy, sqrt(Gx^2 + Gy^2), Normalized, and Thresholded Binary.
# ============================================================
"""Complete 6-Stage Sobel Edge Detection Pipeline (Lecture W9).

Preserves signed ``CV_32F`` directional derivatives ``Gx`` and ``Gy`` before any
display normalization, then computes the exact Euclidean gradient magnitude:

    1. Original grayscale input
    2. Horizontal derivative ``Gx`` (Vertical Sobel, signed ``float32``)
    3. Vertical derivative ``Gy`` (Horizontal Sobel, signed ``float32``)
    4. Gradient magnitude ``M = sqrt(Gx^2 + Gy^2)`` (``float32``)
    5. Min-max normalized magnitude ``0..255`` (``uint8``)
    6. Thresholded binary edge map ``255 if normalized >= threshold else 0`` (``uint8``)
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image
from operations.edges import sobel_horizontal, sobel_vertical

DEFAULT_THRESHOLD: int = 80
VALID_OUTPUT_STAGES: tuple[str, ...] = (
    "thresholded",
    "normalized",
    "gx",
    "gy",
    "magnitude",
)


def _normalize_to_u8(arr: np.ndarray) -> np.ndarray:
    """Safely min-max normalize a float32 array to uint8 [0, 255]."""
    span = float(np.max(arr) - np.min(arr))
    if span <= 0.0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def validate_threshold(threshold: int) -> int:
    """Validate binary edge threshold in ``[0, 255]``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
        raise TypeError(f"threshold must be an integer, got {type(threshold).__name__}.")
    t = int(threshold)
    if not (0 <= t <= 255):
        raise ValueError(f"threshold must be between 0 and 255, got {t}.")
    return t


def apply_detailed(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
    output_stage: str = "thresholded",
) -> dict[str, Any]:
    """Run all 6 stages of the Lecture W9 Sobel Edge Detection pipeline."""
    validate_image(image)
    t = validate_threshold(threshold)
    if output_stage not in VALID_OUTPUT_STAGES:
        raise ValueError(
            f"output_stage must be one of {VALID_OUTPUT_STAGES}, got {output_stage!r}."
        )

    # Stage 1: Original grayscale input
    gray = ensure_grayscale(image)
    original_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # Stages 2 & 3: Signed CV_32F directional Sobel derivatives (never clipped to uint8)
    gx_signed = sobel_vertical.compute_response(original_u8)
    gy_signed = sobel_horizontal.compute_response(original_u8)
    gx_display = _normalize_to_u8(np.abs(gx_signed))
    gy_display = _normalize_to_u8(np.abs(gy_signed))

    # Stage 4: Euclidean gradient magnitude sqrt(Gx^2 + Gy^2)
    magnitude_f32 = np.sqrt(
        gx_signed.astype(np.float32) ** 2 + gy_signed.astype(np.float32) ** 2
    ).astype(np.float32)

    # Stage 5: Normalized magnitude 0..255
    normalized_u8 = _normalize_to_u8(magnitude_f32)

    # Stage 6: Thresholded binary output
    thresholded_u8 = np.where(normalized_u8 >= t, 255, 0).astype(np.uint8)

    stage_map = {
        "gx": gx_display,
        "gy": gy_display,
        "magnitude": normalized_u8,
        "normalized": normalized_u8,
        "thresholded": thresholded_u8,
    }
    edge_pixels = int(np.count_nonzero(thresholded_u8))

    return {
        "output_image": stage_map[output_stage],
        "original_image": original_u8,
        "gx_signed": gx_signed,
        "gy_signed": gy_signed,
        "gx_display": gx_display,
        "gy_display": gy_display,
        "gradient_magnitude": magnitude_f32,
        "normalized_output": normalized_u8,
        "thresholded_output": thresholded_u8,
        "threshold": t,
        "output_stage": output_stage,
        "gx_min": float(np.min(gx_signed)),
        "gx_max": float(np.max(gx_signed)),
        "gy_min": float(np.min(gy_signed)),
        "gy_max": float(np.max(gy_signed)),
        "magnitude_max": float(np.max(magnitude_f32)),
        "edge_pixels": edge_pixels,
        "total_pixels": int(thresholded_u8.size),
    }


def apply(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
    output_stage: str = "thresholded",
) -> np.ndarray:
    """Apply the 6-stage Sobel Gradient Pipeline and return the selected ``uint8`` stage."""
    return apply_detailed(
        image,
        threshold=threshold,
        output_stage=output_stage,
    )["output_image"]
