# ============================================================
# PIXELLAB OPERATION: IMAGE ROTATION
# SEARCH TAG: PX:GEOMETRY:ROTATION
# ORIGINAL SOURCE: main (3).cpp
# PURPOSE: Rotate around image center using a manually built trigonometric matrix.
# ============================================================
"""Image Rotation with Manually Constructed Matrix (from ``main (3).cpp``).

Implements ``myGetRotationMatrix2D`` directly using trigonometry around the
image center ``(cols / 2, rows / 2)``:

    angle = angle_deg * pi / 180
    alpha = scale * cos(angle)
    beta  = scale * sin(angle)
    M = [[ alpha, beta,  (1 - alpha) * cx - beta * cy ],
         [-beta,  alpha, beta * cx + (1 - alpha) * cy ]]

Default parameters: ``angle = 45.0`` degrees, ``scale = 1.0``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from core.validation import validate_image

DEFAULT_ANGLE: float = 45.0
DEFAULT_SCALE: float = 1.0


def build_rotation_matrix(
    center: tuple[float, float],
    angle_deg: float = DEFAULT_ANGLE,
    scale: float = DEFAULT_SCALE,
) -> np.ndarray:
    """Manually construct the 2x3 ``float64`` affine rotation matrix.

    Args:
        center: Pivot point ``(cx, cy)`` in pixel coordinates.
        angle_deg: Counter-clockwise rotation angle in degrees (default ``45.0``).
        scale: Isotropic scale factor (must be ``> 0``, default ``1.0``).

    Returns:
        2x3 ``np.float64`` rotation matrix matching ``myGetRotationMatrix2D``.
    """
    for name, val in (("angle_deg", angle_deg), ("scale", scale)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError(f"Rotation parameter {name} must be numeric, got {type(val).__name__}.")
        if not math.isfinite(float(val)):
            raise ValueError(f"Rotation parameter {name} must be finite, got {val}.")
    if scale <= 0:
        raise ValueError(f"Rotation scale must be positive, got {scale}.")

    # Convert degrees to radians and compute trigonometric rotation coefficients.
    cx, cy = float(center[0]), float(center[1])
    angle_rad = float(angle_deg) * math.pi / 180.0
    alpha = float(scale) * math.cos(angle_rad)
    beta = float(scale) * math.sin(angle_rad)

    # Populate linear rotation terms and center-preserving translation offsets.
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[0, 0] = alpha
    matrix[0, 1] = beta
    matrix[0, 2] = (1.0 - alpha) * cx - beta * cy
    matrix[1, 0] = -beta
    matrix[1, 1] = alpha
    matrix[1, 2] = beta * cx + (1.0 - alpha) * cy
    return matrix


def apply(
    image: np.ndarray,
    angle: float = DEFAULT_ANGLE,
    scale: float = DEFAULT_SCALE,
) -> np.ndarray:
    """Rotate ``image`` around its center using the manually built rotation matrix.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        angle: Rotation angle in degrees (default ``45.0``).
        scale: Uniform scaling factor during rotation (default ``1.0``).

    Returns:
        Rotated image with the same spatial dimensions as ``image``.
    """
    # STEP 1: Validate input image and extract height/width.
    validate_image(image)
    rows, cols = image.shape[:2]

    # STEP 2: Compute the image center pivot (cx, cy).
    center = (cols / 2.0, rows / 2.0)

    # STEP 3: Manually construct the 2x3 trigonometric rotation matrix.
    matrix = build_rotation_matrix(center=center, angle_deg=angle, scale=scale)

    # STEP 4: Apply the affine warp and return the rotated image.
    return cv2.warpAffine(image, matrix, (cols, rows))
