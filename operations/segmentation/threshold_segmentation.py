# ============================================================
# PIXELLAB OPERATION: THRESHOLD-BASED SEGMENTATION
# SEARCH TAG: PX:SEGMENTATION:THRESHOLD
# ORIGINAL SOURCE: 01_edge_threshold_segmentation.cpp
# PURPOSE: Global grayscale binary segmentation using strict pixel > threshold rule.
# ============================================================
"""Threshold-Based Segmentation (from ``01_edge_threshold_segmentation.cpp``).

Academic rule:
    dst(y, x) = 255  if gray(y, x) > threshold  else  0
    (Lab 18 default threshold = 128 across 0..255; Legacy preset = 100 across 0..200.)
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

DEFAULT_THRESHOLD: int = 128
LEGACY_DEMO_THRESHOLD: int = 100
REFERENCE_MAX_THRESHOLD: int = 200
EXTENDED_MAX_THRESHOLD: int = 255
MAX_BINARY_VALUE: int = 255


def validate_threshold(threshold: int) -> int:
    """Validate segmentation threshold in ``[0, 255]``."""
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError(f"Threshold must be an integer, got {type(threshold).__name__}.")
    if threshold < 0 or threshold > EXTENDED_MAX_THRESHOLD:
        raise ValueError(
            f"Threshold must be between 0 and {EXTENDED_MAX_THRESHOLD}, got {threshold}."
        )
    return threshold


def apply_detailed(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
) -> dict[str, object]:
    """Segment grayscale intensities via ``cv2.THRESH_BINARY`` (strict ``>``) with coverage stats."""
    # STEP 1: Validate input image and integer threshold without mutating source.
    validate_image(image)
    t = validate_threshold(threshold)

    # STEP 2: Convert RGB/BGRA to 2D uint8 grayscale if needed.
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # STEP 3: Apply OpenCV THRESH_BINARY: dst = 255 if src > threshold else 0.
    _, binary = cv2.threshold(gray_u8, t, MAX_BINARY_VALUE, cv2.THRESH_BINARY)

    total = int(binary.size)
    fg = int(np.count_nonzero(binary))
    bg = total - fg
    ratio = fg / total if total > 0 else 0.0

    return {
        "output_image": binary,
        "threshold": t,
        "foreground_pixels": fg,
        "background_pixels": bg,
        "total_pixels": total,
        "foreground_ratio": ratio,
    }


def apply(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """Apply Threshold-Based Segmentation (strict ``gray > threshold -> 255``)."""
    result = apply_detailed(image, threshold=threshold)
    return result["output_image"]  # type: ignore[return-value]
