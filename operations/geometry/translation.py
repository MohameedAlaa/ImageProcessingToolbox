# ============================================================
# PIXELLAB OPERATION: IMAGE TRANSLATION
# SEARCH TAG: PX:GEOMETRY:TRANSLATION
# ORIGINAL SOURCE: main (3).cpp
# PURPOSE: Shift image pixels spatially by (tx, ty) using an affine matrix.
# ============================================================
"""Image Translation (from ``main (3).cpp``).

Shifts an image by ``(tx, ty)`` pixels using the 2x3 affine translation matrix:

    [[1, 0, tx],
     [0, 1, ty]]

Default parameters: ``tx = 50``, ``ty = 50``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from core.validation import validate_image

DEFAULT_TX: float = 50.0
DEFAULT_TY: float = 50.0


def build_translation_matrix(tx: float = DEFAULT_TX, ty: float = DEFAULT_TY) -> np.ndarray:
    """Construct the 2x3 ``float32`` affine translation matrix.

    Args:
        tx: Horizontal shift in pixels (positive moves right, default ``50.0``).
        ty: Vertical shift in pixels (positive moves down, default ``50.0``).

    Returns:
        2x3 ``np.float32`` matrix ``[[1, 0, tx], [0, 1, ty]]``.
    """
    for name, val in (("tx", tx), ("ty", ty)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError(f"Translation offset {name} must be numeric, got {type(val).__name__}.")
        if not math.isfinite(float(val)):
            raise ValueError(f"Translation offset {name} must be finite, got {val}.")
    return np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)]], dtype=np.float32)


def apply(
    image: np.ndarray,
    tx: float = DEFAULT_TX,
    ty: float = DEFAULT_TY,
) -> np.ndarray:
    """Translate ``image`` by ``(tx, ty)`` pixels using ``cv2.warpAffine``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        tx: Horizontal translation offset in pixels (default ``50.0``).
        ty: Vertical translation offset in pixels (default ``50.0``).

    Returns:
        Translated image of identical dimensions with zero-padded borders.

    Formula:
        ``M = [[1, 0, tx], [0, 1, ty]]``, ``x' = x + tx``, ``y' = y + ty``.
    """
    # STEP 1: Validate the input image and read output canvas dimensions.
    validate_image(image)
    rows, cols = image.shape[:2]

    # STEP 2: Build the 2x3 affine translation matrix.
    matrix = build_translation_matrix(tx=tx, ty=ty)

    # STEP 3: Warp the image onto a canvas of size (cols, rows) and return it.
    return cv2.warpAffine(image, matrix, (cols, rows))
