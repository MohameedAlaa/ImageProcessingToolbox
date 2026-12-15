# ============================================================
# PIXELLAB OPERATION: CIRCULAR SMOOTHING FILTER
# SEARCH TAG: PX:SMOOTHING:CIRCULAR
# ORIGINAL SOURCE: main (6).cpp
# PURPOSE: Smooth image with a 5x5 circular-support kernel divided by 21.
# ============================================================
"""Circular 5x5 Smoothing Filter (from ``main (6).cpp``).

Kernel (divided by ``21``):
    0 1 1 1 0
    1 1 1 1 1
    1 1 1 1 1
    1 1 1 1 1
    0 1 1 1 0
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image
from operations.smoothing.border_handling import BORDER_REFLECTION, filter2d_with_border

DIVISOR: int = 21
RAW_KERNEL: np.ndarray = np.array(
    [
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
    ],
    dtype=np.float32,
)
KERNEL: np.ndarray = RAW_KERNEL.astype(np.float64) / float(DIVISOR)


def apply(image: np.ndarray, border_mode: str = BORDER_REFLECTION) -> np.ndarray:
    """Apply the 5x5 Circular disk smoothing filter (divisor 21).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        border_mode: ``"reflection"`` (default), ``"ignore"`` (preserve borders), or ``"null"`` (zero padding).

    Expected Input Format:
        ``uint8`` grayscale or BGR image array.

    Returns:
        Smoothed image of the same shape and dtype via ``cv2.filter2D``.

    Kernel:
        ``(1 / 21) * [[0,1,1,1,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[0,1,1,1,0]]``
    """
    # STEP 1: Validate input image array.
    validate_image(image)

    # STEP 2: Convolve image with the normalized 5x5 Circular kernel (divisor 21).
    return filter2d_with_border(image, KERNEL, border_mode=border_mode)
