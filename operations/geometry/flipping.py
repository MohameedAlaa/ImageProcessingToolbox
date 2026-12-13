# ============================================================
# PIXELLAB OPERATION: IMAGE FLIPPING
# SEARCH TAG: PX:GEOMETRY:FLIPPING
# ORIGINAL SOURCE: main (3).cpp
# PURPOSE: Mirror an image across X-axis (0), Y-axis (1), or both axes (-1).
# ============================================================
"""Image Flipping (from ``main (3).cpp``).

Mirrors an image along:
- ``flip_code = 0``: X-axis (vertical flip)
- ``flip_code = 1``: Y-axis (horizontal flip)
- ``flip_code = -1``: Both X and Y axes
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image

FLIP_X: int = 0
FLIP_Y: int = 1
FLIP_BOTH: int = -1
VALID_FLIP_CODES: tuple[int, ...] = (FLIP_X, FLIP_Y, FLIP_BOTH)


def apply(image: np.ndarray, flip_code: int = FLIP_X) -> np.ndarray:
    """Flip ``image`` according to ``flip_code`` (0, 1, or -1).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        flip_code: OpenCV flip mode: ``0`` (X-axis), ``1`` (Y-axis), or
            ``-1`` (both axes). Default is ``0`` (``FLIP_X``).

    Returns:
        Mirrored image copy with identical shape and dtype.
    """
    # STEP 1: Validate input image array.
    validate_image(image)

    # STEP 2: Validate flip_code is one of OpenCV's three canonical modes (0, 1, -1).
    if isinstance(flip_code, bool) or flip_code not in VALID_FLIP_CODES:
        raise ValueError(
            f"Invalid flip_code {flip_code!r}. Expected one of {VALID_FLIP_CODES}."
        )

    # STEP 3: Mirror the image with cv2.flip without mutating source.
    return cv2.flip(image, int(flip_code))
