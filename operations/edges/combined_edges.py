# ============================================================
# PIXELLAB OPERATION: COMBINED DIRECTIONAL EDGES
# SEARCH TAG: PX:EDGES:COMBINED
# ORIGINAL SOURCE: main (7).cpp
# PURPOSE: Combine Gy, Gx, and GD edge magnitudes with equal 1:1:1 weights.
# ============================================================
"""Combined Directional Edge Detection (from ``main (7).cpp``).

Combines Horizontal Sobel (``Gy``), Vertical Sobel (``Gx``), and Diagonal Edge
(``GD``) responses with equal weights (``1.0`` each):

    ``Combined = |Gy| + |Gx| + |GD|`` (computed in signed float32 via ``addWeighted``)

and normalizes the result to ``0..255`` ``uint8`` for visualization.
"""

from __future__ import annotations

import cv2
import numpy as np

from operations.edges import diagonal_edge, sobel_horizontal, sobel_vertical


def compute_combined_response(image: np.ndarray) -> np.ndarray:
    """Combine absolute ``CV_32F`` directional responses with equal 1:1:1 weights.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Returns:
        2D ``np.float32`` sum ``|Gy| + |Gx| + |GD|``.
    """
    # STEP 1: Compute signed float32 responses for Gy, Gx, and GD and take |response|
    # so opposite edge polarities reinforce rather than cancel out.
    gy = np.abs(sobel_horizontal.compute_response(image))
    gx = np.abs(sobel_vertical.compute_response(image))
    gd = np.abs(diagonal_edge.compute_response(image))

    # STEP 2: Combine all three directional responses with equal weight 1.0 each.
    hv_combined = cv2.addWeighted(gy, 1.0, gx, 1.0, 0.0)
    return cv2.addWeighted(hv_combined, 1.0, gd, 1.0, 0.0)


def apply(image: np.ndarray) -> np.ndarray:
    """Compute equal-weight combined directional edges normalized to ``0..255``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Returns:
        2D ``uint8`` normalized unified edge map.

    Formula:
        ``Combined = normalize(|Gy| + |Gx| + |GD|, 0, 255, NORM_MINMAX)``
    """
    # STEP 1: Compute equal-weight combined float32 edge response.
    combined = compute_combined_response(image)

    # STEP 2: Guard against flat images and normalize to 0..255 uint8.
    if float(np.max(combined) - np.min(combined)) == 0.0:
        return np.zeros(combined.shape, dtype=np.uint8)
    normalized = cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)
