# ============================================================
# PIXELLAB ANPR: STAGE 3 — SAFE PLATE EXTRACTION
# SEARCH TAG: PX:ANPR:EXTRACTOR
# PURPOSE: Crop detected or manual plate regions with boundary-safe padding.
# ============================================================
"""Stage 3 license plate crop extraction preserving original coordinate mapping."""

from __future__ import annotations

import numpy as np

from anpr.exceptions import InvalidImageError
from anpr.models import BoundingBox


def extract_plate_crop(
    image: np.ndarray,
    bbox: BoundingBox,
    *,
    padding_ratio: float = 0.04,
) -> tuple[np.ndarray, BoundingBox]:
    """Crop ``bbox`` from ``image`` with a small safe margin to avoid cutting edge glyphs.

    Args:
        image: Validated source image (never mutated).
        bbox: Bounding box in original image coordinates.
        padding_ratio: Fractional margin added around ``bbox`` clamped to image bounds.

    Returns:
        ``(crop_copy, clamped_padded_bbox)``.
    """
    if image.ndim not in (2, 3) or image.size == 0:
        raise InvalidImageError("Cannot extract plate crop from an empty or invalid image.")

    img_h, img_w = image.shape[:2]
    clamped = bbox.clamp(img_w, img_h)
    if not clamped.is_valid(min_width=4, min_height=4):
        raise InvalidImageError(
            f"Plate bounding box {bbox.to_dict()} is too small or outside image bounds ({img_w}x{img_h})."
        )

    pad_x = max(2, int(round(clamped.width * max(0.0, padding_ratio))))
    pad_y = max(2, int(round(clamped.height * max(0.0, padding_ratio))))
    padded = BoundingBox(
        clamped.x1 - pad_x,
        clamped.y1 - pad_y,
        clamped.x2 + pad_x,
        clamped.y2 + pad_y,
    ).clamp(img_w, img_h)

    crop = image[padded.y1 : padded.y2, padded.x1 : padded.x2].copy()
    if crop.size == 0:
        raise InvalidImageError("Extracted plate crop is empty after boundary clamping.")
    return crop, padded
