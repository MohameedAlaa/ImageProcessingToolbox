# ============================================================
# PIXELLAB OPERATION: LAPLACIAN EDGE DETECTION
# SEARCH TAG: PX:EDGES:LAPLACIAN
# ORIGINAL SOURCE: main (7).cpp
# PURPOSE: Detect edges in all directions using a signed 3x3 Laplacian kernel.
# ============================================================
"""Laplacian Edge Detection (from ``main (7).cpp``).

Kernel:
     1  1  1
     1 -8  1
     1  1  1

Uses signed 32-bit float convolution (``cv2.CV_32F``) so negative second-
derivative responses are preserved before normalizing to ``0..255`` ``uint8``.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale

KERNEL: np.ndarray = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -8.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)


def compute_response(image: np.ndarray) -> np.ndarray:
    """Return the signed ``float32`` Laplacian response without clamping.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Returns:
        2D ``np.float32`` signed convolution response preserving negative zero-crossings.
    """
    gray = ensure_grayscale(image)
    if gray.dtype == np.float64:
        gray = gray.astype(np.float32)
    return cv2.filter2D(gray, cv2.CV_32F, KERNEL)


def _response_to_uint8(response: np.ndarray, visualization: str) -> np.ndarray:
    """Normalize a signed float32 edge response to ``0..255`` ``uint8``.

    Args:
        response: Signed ``np.float32`` convolution output.
        visualization: ``"magnitude"`` (``|R|``) or ``"signed"`` (raw min-max).

    Returns:
        2D ``uint8`` edge map ready for display or saving.
    """
    if visualization not in ("magnitude", "signed"):
        raise ValueError(
            f"visualization must be 'magnitude' or 'signed', got {visualization!r}."
        )
    target = np.abs(response) if visualization == "magnitude" else response
    if float(np.max(target) - np.min(target)) == 0.0:
        return np.zeros(target.shape, dtype=np.uint8)
    normalized = cv2.normalize(target, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def apply(image: np.ndarray, visualization: str = "magnitude") -> np.ndarray:
    """Detect edges using the 3x3 8-neighbor Laplacian kernel.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        visualization: ``"magnitude"`` (default, ``abs(response)``) or ``"signed"``.

    Returns:
        2D ``uint8`` normalized edge image.

    Kernel:
        ``[[1, 1, 1], [1, -8, 1], [1, 1, 1]]``
    """
    # STEP 1: Convolve grayscale input in signed float32 (CV_32F).
    response = compute_response(image)

    # STEP 2: Normalize magnitude or signed response to 0..255 uint8.
    return _response_to_uint8(response, visualization)
