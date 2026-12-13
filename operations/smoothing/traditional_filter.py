# ============================================================
# PIXELLAB OPERATION: TRADITIONAL SMOOTHING FILTER
# SEARCH TAG: PX:SMOOTHING:TRADITIONAL
# ORIGINAL SOURCE: main (6).cpp
# PURPOSE: Smooth image with a 3x3 uniform averaging kernel divided by 9.
# ============================================================
"""Traditional 3x3 Averaging Smoothing Filter (from ``main (6).cpp``).

Kernel (divided by ``9``):
    1 1 1
    1 1 1
    1 1 1
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image

DIVISOR: int = 9
RAW_KERNEL: np.ndarray = np.array(
    [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.float32,
)
KERNEL: np.ndarray = RAW_KERNEL.astype(np.float64) / float(DIVISOR)


def apply(image: np.ndarray) -> np.ndarray:
    """Apply the 3x3 Traditional averaging filter (divisor 9).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Expected Input Format:
        ``uint8`` grayscale or BGR image array.

    Returns:
        Smoothed image of the same shape and dtype via ``cv2.filter2D``.

    Kernel:
        ``(1 / 9) * [[1, 1, 1], [1, 1, 1], [1, 1, 1]]``
    """
    # STEP 1: Validate input image array.
    validate_image(image)

    # STEP 2: Convolve image with the normalized 3x3 Traditional kernel (divisor 9).
    return cv2.filter2D(image, -1, KERNEL)
