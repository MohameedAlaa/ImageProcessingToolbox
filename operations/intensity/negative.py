# ============================================================
# PIXELLAB OPERATION: IMAGE NEGATIVE
# SEARCH TAG: PX:INTENSITY:NEGATIVE
# ORIGINAL SOURCE: main (5).cpp
# PURPOSE: Invert grayscale intensities using Output = 255 - Input.
# ============================================================
"""Image Negative Transformation (from ``main (5).cpp``).

Formula:
    ``Output = 255 - Input``
"""

from __future__ import annotations

import numpy as np

from core.validation import ensure_grayscale


def apply(image: np.ndarray) -> np.ndarray:
    """Invert grayscale pixel intensities using ``255 - Input``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        2D ``uint8`` inverted grayscale image.

    Formula:
        ``Output = 255 - Input``
    """
    # STEP 1: Validate input and convert to single-channel grayscale.
    gray = ensure_grayscale(image)

    # STEP 2: Subtract every intensity from 255 in signed int16 to avoid wraparound, then cast to uint8.
    return (255 - gray.astype(np.int16)).astype(np.uint8)
