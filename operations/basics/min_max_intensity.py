# ============================================================
# PIXELLAB OPERATION: MINIMUM AND MAXIMUM INTENSITY
# SEARCH TAG: PX:BASICS:MIN_MAX_INTENSITY
# ORIGINAL SOURCE: main (2).cpp
# PURPOSE: Convert to grayscale and find minimum/maximum intensities and coordinates.
# ============================================================
"""Minimum and Maximum Intensity Statistics (from ``main (2).cpp``).

Converts the input image to grayscale first, then computes the minimum and
maximum pixel intensity values along with their first spatial coordinates
``(row, col)`` and the grayscale origin pixel value at ``(0, 0)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.validation import ensure_grayscale


def apply(image: np.ndarray) -> dict[str, Any]:
    """Compute grayscale minimum and maximum intensities and their coordinates.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        Dictionary containing ``min_intensity``, ``max_intensity``,
        ``min_coords``, ``max_coords``, ``pixel_at_origin_gray``, and
        ``gray_image`` (2D ``uint8``).

    Important Details:
        Fixes ``main (2).cpp`` where grayscale conversion was performed into
        ``dst`` but intensity bounds were scanned on ``src``. Here all statistics
        are computed directly on the converted grayscale matrix.
    """
    # STEP 1: Validate input and convert to single-channel grayscale.
    gray = ensure_grayscale(image)

    # STEP 2: Locate flat indices of global minimum and maximum pixel intensities.
    min_flat_idx = int(np.argmin(gray))
    max_flat_idx = int(np.argmax(gray))

    # STEP 3: Convert flat indices back into (row, col) spatial coordinates.
    min_row, min_col = np.unravel_index(min_flat_idx, gray.shape)
    max_row, max_col = np.unravel_index(max_flat_idx, gray.shape)

    # STEP 4: Return intensity bounds, dynamic range, locations, origin gray value, and grayscale image.
    min_val = int(gray[min_row, min_col])
    max_val = int(gray[max_row, max_col])
    return {
        "min_intensity": min_val,
        "max_intensity": max_val,
        "dynamic_range": int(max_val - min_val),
        "min_coords": (int(min_row), int(min_col)),
        "max_coords": (int(max_row), int(max_col)),
        "pixel_at_origin_gray": int(gray[0, 0]),
        "gray_image": gray,
    }
