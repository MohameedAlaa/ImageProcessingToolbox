# ============================================================
# PIXELLAB OPERATION: GAUSSIAN SMOOTHING FILTER (3x3)
# SEARCH TAG: PX:SMOOTHING:GAUSSIAN
# ORIGINAL SOURCE: Image_Processing_Labs_Results.pdf (Lab 12)
# PURPOSE: Smooth image with weighted 3x3 Gaussian kernel divided by 16.
# ============================================================
"""Gaussian 3x3 Smoothing Filter (from ``Image_Processing_Labs_Results.pdf``, Lab 12).

Kernel (divided by ``16``):
    1 2 1
    2 4 2
    1 2 1
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image
from operations.smoothing.border_handling import BORDER_REFLECTION, filter2d_with_border

DIVISOR: int = 16
RAW_KERNEL: np.ndarray = np.array(
    [
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1],
    ],
    dtype=np.float32,
)
KERNEL: np.ndarray = RAW_KERNEL.astype(np.float64) / float(DIVISOR)


def apply(image: np.ndarray, border_mode: str = BORDER_REFLECTION) -> np.ndarray:
    """Apply the 3x3 weighted Gaussian smoothing filter (divisor 16).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        border_mode: ``"reflection"`` (default), ``"ignore"`` (preserve borders), or ``"null"`` (zero padding).

    Expected Input Format:
        ``uint8`` grayscale or BGR/BGRA image array.

    Returns:
        Smoothed image of the same shape and dtype via ``cv2.filter2D``.

    Kernel:
        ``(1 / 16) * [[1, 2, 1], [2, 4, 2], [1, 2, 1]]``

    Purpose:
        Reduce noise while assigning higher weight (4/16) to the center pixel
        and axial neighbors (2/16) than diagonal corners (1/16) to preserve edges
        better than uniform averaging.
    """
    # STEP 1: Validate input image array without mutating source.
    validate_image(image)

    # STEP 2: Convolve image with the normalized 3x3 Gaussian kernel (divisor 16).
    return filter2d_with_border(image, KERNEL, border_mode=border_mode)
