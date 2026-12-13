# ============================================================
# PIXELLAB OPERATION: POWER TRANSFORMATION (GAMMA)
# SEARCH TAG: PX:INTENSITY:POWER
# ORIGINAL SOURCE: main (5).cpp
# PURPOSE: Apply Input ^ exponent (default 1.5) and normalize to 0..255.
# ============================================================
"""Power (Gamma) Intensity Transformation (from ``main (5).cpp``).

Formula:
    ``Output = Input ^ exponent``
Normalized to the ``0..255`` 8-bit display range.
Preserves the original C++ exponent default ``1.5`` on raw ``0..255`` intensities.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from core.validation import ensure_grayscale

DEFAULT_EXPONENT: float = 1.5


def apply(image: np.ndarray, exponent: float = DEFAULT_EXPONENT) -> np.ndarray:
    """Apply ``Input ^ exponent`` and normalize the response to ``0..255``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        exponent: Positive power exponent (default ``1.5`` matching C++ ``pow(..., 1.5)``).

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        2D ``uint8`` grayscale image normalized to ``0..255``.

    Formula:
        ``Output = normalize(Input ^ exponent, 0, 255, NORM_MINMAX)``
    """
    # STEP 1: Validate exponent > 0 and convert image to single-channel grayscale.
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float, np.integer, np.floating)):
        raise TypeError(f"Power exponent must be numeric, got {type(exponent).__name__}.")
    if not math.isfinite(float(exponent)) or exponent <= 0:
        raise ValueError(f"Power exponent must be finite and positive, got {exponent}.")

    gray = ensure_grayscale(image)

    # STEP 2: Compute Input ^ exponent in float64 to prevent overflow before normalization.
    powered = np.power(gray.astype(np.float64), float(exponent))

    # STEP 3: Min-max normalize to [0, 255] and convert to 8-bit unsigned integers.
    normalized = cv2.normalize(powered, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.convertScaleAbs(normalized)
