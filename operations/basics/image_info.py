# ============================================================
# PIXELLAB OPERATION: IMAGE INFORMATION & PIXEL INSPECTOR
# SEARCH TAG: PX:BASICS:IMAGE_INFO
# ORIGINAL SOURCE: main (1).cpp
# PURPOSE: Inspect image dimensions, channel layout, bit depth, and pixel values.
# ============================================================
"""Image Information and Pixel Inspection (from ``main (1).cpp``).

Reports dimensions (width/height, rows/cols), total pixel count, channel
count, pixel data type / bit depth, and explicit pixel intensity values at
``(row, col)`` (defaulting to ``(0, 0)``). Handles both grayscale (single
scalar) and BGR/BGRA color images (explicit per-channel values).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.validation import ensure_grayscale, validate_image


def _format_pixel_value(image: np.ndarray, row: int, col: int) -> int | dict[str, int]:
    """Read a pixel at ``(row, col)`` with explicit channel labels for color images.

    Args:
        image: Validated 2D grayscale or 3D BGR/BGRA array.
        row: Zero-based row coordinate.
        col: Zero-based column coordinate.

    Returns:
        Scalar ``int`` for 2D grayscale images, or ``{"B", "G", "R"}`` (plus
        ``"A"`` if 4-channel) dictionary for color images.
    """
    if image.ndim == 2:
        return int(image[row, col])

    channels = image.shape[2]
    if channels == 3:
        b, g, r = image[row, col]
        return {"B": int(b), "G": int(g), "R": int(r)}

    b, g, r, a = image[row, col]
    return {"B": int(b), "G": int(g), "R": int(r), "A": int(a)}


def apply(image: np.ndarray, row: int = 0, col: int = 0) -> dict[str, Any]:
    """Extract structural metadata and pixel intensity at ``(row, col)``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        row: Row index to inspect (default ``0``).
        col: Column index to inspect (default ``0``).

    Expected Input Format:
        2D ``uint8`` grayscale ``(H, W)`` or 3D ``uint8`` BGR/BGRA ``(H, W, 3|4)``.

    Returns:
        Dictionary containing ``width``, ``height``, ``rows``, ``cols``,
        ``total_pixels``, ``channels``, ``dtype``, ``bit_depth``, ``color_space``,
        ``pixel_coords``, ``pixel_at_origin`` at ``(0, 0)``, and ``pixel_value``
        at ``(row, col)``.

    Important Details:
        Unlike ``main (1).cpp`` which read a BGR pixel using single-byte ``uchar``,
        this implementation inspects every channel explicitly for color images.
    """
    # STEP 1: Validate input image array and extract spatial dimensions.
    validate_image(image)
    rows, cols = image.shape[:2]

    # STEP 2: Validate requested pixel coordinates against image bounds.
    if not isinstance(row, (int, np.integer)) or not isinstance(col, (int, np.integer)):
        raise TypeError("Pixel coordinates 'row' and 'col' must be integers.")
    row_idx = int(row)
    col_idx = int(col)
    if not (0 <= row_idx < rows) or not (0 <= col_idx < cols):
        raise ValueError(
            f"Coordinates ({row_idx}, {col_idx}) out of bounds for image shape ({rows}, {cols})."
        )

    # STEP 3: Determine channel count and color space label.
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    color_space = {1: "Grayscale", 3: "BGR", 4: "BGRA"}[channels]

    # STEP 4: Return complete metadata and pixel values without mutating source.
    cv_depth_labels = {
        "uint8": ("CV_8U", 0),
        "int8": ("CV_8S", 1),
        "uint16": ("CV_16U", 2),
        "int16": ("CV_16S", 3),
        "int32": ("CV_32S", 4),
        "float32": ("CV_32F", 5),
        "float64": ("CV_64F", 6),
    }
    depth_label, depth_code = cv_depth_labels.get(str(image.dtype), ("unknown", -1))
    gray_for_range = ensure_grayscale(image)
    intensity_min = int(np.min(gray_for_range))
    intensity_max = int(np.max(gray_for_range))
    dynamic_range = int(intensity_max - intensity_min)
    return {
        "size_bytes": int(image.nbytes),
        "opencv_depth": depth_code,
        "opencv_depth_label": depth_label,
        "width": cols,
        "height": rows,
        "rows": rows,
        "cols": cols,
        "total_pixels": int(rows * cols),
        "channels": channels,
        "dtype": str(image.dtype),
        "bit_depth": int(image.dtype.itemsize * 8),
        "color_space": color_space,
        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "intensity_range": (intensity_min, intensity_max),
        "dynamic_range": dynamic_range,
        "pixel_coords": (row_idx, col_idx),
        "pixel_at_origin": _format_pixel_value(image, 0, 0),
        "pixel_value": _format_pixel_value(image, row_idx, col_idx),
    }
