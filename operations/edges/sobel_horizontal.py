# ============================================================
# PIXELLAB OPERATION: HORIZONTAL SOBEL
# SEARCH TAG: PX:EDGES:SOBEL_HORIZONTAL
# ORIGINAL SOURCE: main (7).cpp
# PURPOSE: Detect horizontal intensity changes using the Sobel Gy kernel.
# ============================================================
"""Horizontal Sobel Edge Detection Gy (from ``main (7).cpp``).

Kernel (Gy):
    -1 -2 -1
     0  0  0
     1  2  1

Uses signed 32-bit float convolution (``cv2.CV_32F``) to preserve negative
gradient responses before normalizing for ``uint8`` visualization.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale

KERNEL: np.ndarray = np.array(
    [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
    dtype=np.float32,
)


def compute_response(image: np.ndarray) -> np.ndarray:
    """Return the signed ``float32`` Horizontal Sobel (Gy) response.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Returns:
        2D ``np.float32`` signed vertical-gradient map (detects horizontal edges).
    """
    gray = ensure_grayscale(image)
    if gray.dtype == np.float64:
        gray = gray.astype(np.float32)
    return cv2.filter2D(gray, cv2.CV_32F, KERNEL)


def apply(image: np.ndarray, visualization: str = "magnitude") -> np.ndarray:
    """Detect horizontal edges using the Sobel Gy kernel.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        visualization: ``"magnitude"`` (default, ``abs(Gy)``) or ``"signed"``.

    Returns:
        2D ``uint8`` normalized edge image.

    Kernel:
        ``[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]``

    Important Details:
        Convolves into ``cv2.CV_32F`` so dark-to-bright and bright-to-dark
        horizontal transitions are both preserved without unsigned clamping.
    """
    # STEP 1: Validate visualization mode parameter.
    if visualization not in ("magnitude", "signed"):
        raise ValueError(
            f"visualization must be 'magnitude' or 'signed', got {visualization!r}."
        )

    # STEP 2: Compute signed float32 Gy response via filter2D.
    response = compute_response(image)

    # STEP 3: Select magnitude |Gy| or signed Gy and guard against constant-intensity input.
    target = np.abs(response) if visualization == "magnitude" else response
    if float(np.max(target) - np.min(target)) == 0.0:
        return np.zeros(target.shape, dtype=np.uint8)

    # STEP 4: Normalize to 0..255 and cast to uint8 for display.
    normalized = cv2.normalize(target, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)
