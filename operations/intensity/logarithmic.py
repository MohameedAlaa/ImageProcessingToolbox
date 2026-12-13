# ============================================================
# PIXELLAB OPERATION: LOGARITHMIC TRANSFORMATION
# SEARCH TAG: PX:INTENSITY:LOGARITHMIC
# ORIGINAL SOURCE: main (5).cpp
# PURPOSE: Expand dark intensities via log(Input + 1) normalized to 0..255.
# ============================================================
"""Logarithmic Intensity Transformation (from ``main (5).cpp``).

Formula:
    ``Output = log(Input + 1)``
Normalized to the ``0..255`` 8-bit display range.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale


def apply(image: np.ndarray) -> np.ndarray:
    """Apply ``log(Input + 1)`` and normalize the response to ``0..255``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        2D ``uint8`` grayscale image stretched across ``0..255``.

    Formula:
        ``Output = normalize(log(Input + 1), 0, 255, NORM_MINMAX)``
    """
    # STEP 1: Validate input and convert to single-channel grayscale.
    gray = ensure_grayscale(image)

    # STEP 2: Compute natural logarithm of (Input + 1) in float32 (avoids log(0) = -inf).
    log_response = np.log(gray.astype(np.float32) + 1.0)

    # STEP 3: Min-max normalize floating-point response to [0, 255] and convert to uint8.
    normalized = cv2.normalize(log_response, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.convertScaleAbs(normalized)
