# ============================================================
# PIXELLAB OPERATION: MEDIAN FILTER
# SEARCH TAG: PX:SMOOTHING:MEDIAN
# ORIGINAL SOURCE: Image_Processing_Labs_Results.pdf (Lab 15) & 02_median_dilation_erosion.cpp
# PURPOSE: Replace each pixel with its local neighborhood median to remove salt-and-pepper noise.
# ============================================================
"""Median Smoothing Filter (Lab 15 Academic Manual 3x3 + Legacy OpenCV k=7)."""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image
from operations.smoothing.border_handling import BORDER_IGNORE
from operations.smoothing.order_statistics import (
    apply_order_statistic,
    sorted_window,
    validate_ksize,
)

MODE_ACADEMIC_MANUAL: str = "academic_manual"
MODE_OPENCV: str = "opencv"
DEFAULT_MODE: str = MODE_ACADEMIC_MANUAL
DEFAULT_KSIZE: int = 3
LEGACY_OPENCV_KSIZE: int = 7
SUPPORTED_KSIZES: tuple[int, ...] = (3, 5, 7, 9, 11)

__all__ = [
    "DEFAULT_KSIZE",
    "DEFAULT_MODE",
    "LEGACY_OPENCV_KSIZE",
    "MODE_ACADEMIC_MANUAL",
    "MODE_OPENCV",
    "SUPPORTED_KSIZES",
    "apply",
    "sorted_window",
    "validate_ksize",
]


def _median_blur_checked(channel_or_img: np.ndarray, ksize: int) -> np.ndarray:
    """Invoke ``cv2.medianBlur`` while enforcing OpenCV's dtype constraints cleanly."""
    if channel_or_img.dtype == np.float64:
        raise ValueError("cv2.medianBlur does not support float64 images; use uint8.")
    if channel_or_img.dtype != np.uint8 and ksize > 5:
        raise ValueError(
            f"cv2.medianBlur requires uint8 images when ksize > 5 (got dtype={channel_or_img.dtype}, ksize={ksize})."
        )
    return cv2.medianBlur(channel_or_img, ksize)


def apply(
    image: np.ndarray,
    ksize: int = DEFAULT_KSIZE,
    preserve_color: bool = False,
    mode: str = DEFAULT_MODE,
    border_mode: str = BORDER_IGNORE,
) -> np.ndarray:
    """Apply non-linear Median filter to suppress impulse (salt-and-pepper) noise.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        ksize: Square odd neighborhood aperture size (Academic default ``3``; legacy OpenCV ``7``).
        preserve_color: When ``False`` (Academic default), converts BGR/BGRA to 2D grayscale first.
            When ``True`` (Extended Color Mode), filters BGR channels independently and keeps alpha.
        mode: ``"academic_manual"`` (default, Lab 15 border-preserving ``sorted_window`` center) or
            ``"opencv"`` (``cv2.medianBlur`` across the full image including borders).
        border_mode: ``"ignore"`` (default), ``"reflection"``, or ``"null"`` (zero padding).

    Returns:
        Median-filtered image preserving edges better than linear averaging filters.
    """
    # STEP 1: Validate input image, kernel size, and execution mode without mutating source.
    validate_image(image)
    k = validate_ksize(ksize)
    if mode not in (MODE_ACADEMIC_MANUAL, MODE_OPENCV):
        raise ValueError(
            f"Unsupported Median mode '{mode}'. Expected '{MODE_ACADEMIC_MANUAL}' or '{MODE_OPENCV}'."
        )

    # STEP 2: Academic Manual Mode applies selectable border mode (default preserve borders).
    if mode == MODE_ACADEMIC_MANUAL:
        return apply_order_statistic(
            image,
            stat="median",
            ksize=k,
            preserve_color=preserve_color,
            border_mode=border_mode,
        )

    # STEP 3: OpenCV Mode (Legacy C++ medianBlur across full image).
    if not preserve_color or image.ndim == 2:
        gray = ensure_grayscale(image)
        return _median_blur_checked(gray, k)

    if image.shape[2] == 4:
        bgr_filtered = _median_blur_checked(image[:, :, :3].copy(), k)
        out = image.copy()
        out[:, :, :3] = bgr_filtered
        return out

    return _median_blur_checked(image.copy(), k)
