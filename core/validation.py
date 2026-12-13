# ============================================================
# PIXELLAB CORE: VALIDATION UTILITIES
# SEARCH TAG: PX:CORE:VALIDATION
# PURPOSE: Validate image arrays and convert BGR/BGRA inputs safely to grayscale.
# ============================================================
"""Input validation and grayscale conversion helpers for PixelLab."""

from __future__ import annotations

import cv2
import numpy as np


_SUPPORTED_DTYPES: tuple[np.dtype, ...] = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)


def validate_image(image: np.ndarray) -> np.ndarray:
    """Validate that an image is a non-empty 2D grayscale or 3/4-channel BGR(A) array.

    Args:
        image: Input image expected to be a NumPy ``ndarray``.

    Expected Input Format:
        2D array ``(H, W)`` for grayscale or 3D array ``(H, W, 3|4)`` for BGR/BGRA.

    Returns:
        The validated ``image`` reference unmodified.

    Raises:
        TypeError: If ``image`` is not a NumPy ``ndarray`` or has an unsupported dtype.
        ValueError: If ``image`` is empty, non-finite, has invalid dimensions, or unsupported channels.
    """
    # STEP 1: Ensure the input is a non-empty NumPy ndarray with supported pixel dtype.
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray image, got {type(image).__name__}.")
    if image.size == 0:
        raise ValueError("Image array cannot be empty.")
    if image.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"Unsupported image dtype {image.dtype!r}; expected uint8, uint16, float32, or float64."
        )
    if image.dtype.kind == "f" and not np.all(np.isfinite(image)):
        raise ValueError("Floating-point image array contains NaN or infinite values.")

    # STEP 2: Verify spatial rank (2D grayscale or 3D color) and supported channel counts.
    if image.ndim not in (2, 3):
        raise ValueError(
            f"Image must be 2D (grayscale) or 3D (color), got {image.ndim}D array."
        )
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(
            f"Color image must have 3 (BGR) or 4 (BGRA) channels, got {image.shape[2]}."
        )
    return image


def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel 2D copy of ``image`` without modifying the input.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA NumPy array.

    Returns:
        New 2D single-channel grayscale array; original ``image`` is never mutated.

    Processing Details:
        - 2D input -> returns ``image.copy()``.
        - 3-channel BGR -> converts via ``cv2.COLOR_BGR2GRAY``.
        - 4-channel BGRA -> converts via ``cv2.COLOR_BGRA2GRAY``.
    """
    # STEP 1: Validate array shape and channel structure.
    validate_image(image)

    # STEP 2: Return a defensive copy if already 2D grayscale.
    if image.ndim == 2:
        return image.copy()

    # STEP 3: Convert color channels to luminance grayscale via OpenCV (or BT.601 for float64).
    if image.dtype == np.float64:
        b = image[:, :, 0]
        g = image[:, :, 1]
        r = image[:, :, 2]
        return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.float64)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
