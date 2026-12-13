# ============================================================
# PIXELLAB OPERATION: BGR TO GRAYSCALE CONVERSION
# SEARCH TAG: PX:BASICS:GRAYSCALE
# ORIGINAL SOURCE: main.cpp
# PURPOSE: Convert a BGR color image to 8-bit single-channel grayscale luminance.
# ============================================================
"""BGR to Grayscale Conversion (from ``main.cpp`` uploaded last).

Converts a BGR color image to single-channel grayscale using the OpenCV
luminance conversion ``cv2.COLOR_BGR2GRAY``:
``Y = 0.299 * R + 0.587 * G + 0.114 * B``.
Default suggested save filename: ``gray_image.jpg``.
"""

from __future__ import annotations

import numpy as np

from core.validation import ensure_grayscale

DEFAULT_OUTPUT_FILENAME: str = "gray_image.jpg"


def apply(image: np.ndarray) -> np.ndarray:
    """Convert ``image`` to 8-bit single-channel grayscale without mutating source.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA NumPy array.

    Expected Input Format:
        ``uint8`` image array of shape ``(H, W)`` or ``(H, W, 3|4)``.

    Returns:
        New 2D ``uint8`` grayscale array ``(H, W)``.

    Formula:
        ``Y = 0.299 * R + 0.587 * G + 0.114 * B`` (via ``cv2.COLOR_BGR2GRAY``).

    Parameter Defaults:
        ``DEFAULT_OUTPUT_FILENAME = "gray_image.jpg"`` (matches C++ ``imwrite``).
    """
    # STEP 1: Validate input and convert BGR/BGRA to 2D grayscale via ensure_grayscale.
    # STEP 2: Return the newly allocated grayscale image without modifying input.
    return ensure_grayscale(image)
