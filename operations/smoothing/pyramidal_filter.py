# ============================================================
# PIXELLAB OPERATION: PYRAMIDAL SMOOTHING FILTER
# SEARCH TAG: PX:SMOOTHING:PYRAMIDAL
# ORIGINAL SOURCE: main (6).cpp
# PURPOSE: Smooth image with a 5x5 pyramidal weighted kernel divided by 81.
# ============================================================
"""Pyramidal 5x5 Weighted Smoothing Filter (from ``main (6).cpp``).

Kernel (divided by ``81``):
    1 2 3 2 1
    2 4 6 4 2
    3 6 9 6 3
    2 4 6 4 2
    1 2 3 2 1
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image
from operations.smoothing.border_handling import BORDER_REFLECTION, filter2d_with_border

DIVISOR: int = 81
RAW_KERNEL: np.ndarray = np.array(
    [
        [1, 2, 3, 2, 1],
        [2, 4, 6, 4, 2],
        [3, 6, 9, 6, 3],
        [2, 4, 6, 4, 2],
        [1, 2, 3, 2, 1],
    ],
    dtype=np.float32,
)
KERNEL: np.ndarray = RAW_KERNEL.astype(np.float64) / float(DIVISOR)


def apply(image: np.ndarray, border_mode: str = BORDER_REFLECTION) -> np.ndarray:
    """Apply the 5x5 Pyramidal weighted smoothing filter (divisor 81).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        border_mode: ``"reflection"`` (default), ``"ignore"`` (preserve borders), or ``"null"`` (zero padding).

    Expected Input Format:
        ``uint8`` grayscale or BGR image array.

    Returns:
        Smoothed image of the same shape and dtype via ``cv2.filter2D``.

    Kernel:
        ``(1 / 81) * [[1,2,3,2,1],[2,4,6,4,2],[3,6,9,6,3],[2,4,6,4,2],[1,2,3,2,1]]``
    """
    # STEP 1: Validate input image array.
    validate_image(image)

    # STEP 2: Convolve image with the normalized 5x5 Pyramidal kernel (divisor 81).
    return filter2d_with_border(image, KERNEL, border_mode=border_mode)
