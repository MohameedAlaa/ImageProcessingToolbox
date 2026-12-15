# ============================================================
# PIXELLAB SHARED HELPER: SPATIAL BORDER HANDLING
# SEARCH TAG: PX:SMOOTHING:BORDER_HANDLING
# ORIGINAL SOURCE: Lecture W8 (Low-Pass Spatial Filtering Border Modes)
# PURPOSE: Provide selectable Ignore, Reflection, and Null (zero) border modes.
# ============================================================
"""Selectable spatial border handling for smoothing and order-statistics filters (W8).

Supported modes:
1. ``"ignore"``: Preserve original border pixels untouched; filter interior pixels only.
2. ``"reflection"``: Reflect pixel intensities across image boundaries (``cv2.BORDER_REFLECT_101``).
3. ``"null"``: Zero-pad outside image boundaries (``cv2.BORDER_CONSTANT`` with value ``0``).
"""

from __future__ import annotations

import cv2
import numpy as np

BORDER_IGNORE: str = "ignore"
BORDER_REFLECTION: str = "reflection"
BORDER_NULL: str = "null"

VALID_BORDER_MODES: tuple[str, ...] = (
    BORDER_IGNORE,
    BORDER_REFLECTION,
    BORDER_NULL,
)

BORDER_MODE_LABELS: dict[str, str] = {
    BORDER_IGNORE: "Ignore (Preserve Border)",
    BORDER_REFLECTION: "Reflection (Mirror)",
    BORDER_NULL: "Null (Zero Padding)",
}


def validate_border_mode(border_mode: str) -> str:
    """Validate that ``border_mode`` is one of ``'ignore'``, ``'reflection'``, or ``'null'``."""
    if not isinstance(border_mode, str) or border_mode not in VALID_BORDER_MODES:
        raise ValueError(
            f"Unsupported border_mode {border_mode!r}; expected one of {VALID_BORDER_MODES}."
        )
    return border_mode


def filter2d_with_border(
    image: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = BORDER_REFLECTION,
) -> np.ndarray:
    """Convolve ``image`` with ``kernel`` using the selected Lecture W8 border mode.

    Args:
        image: Validated 2D grayscale or 3D BGR/BGRA array.
        kernel: 2D convolution kernel (odd height and width).
        border_mode: ``"reflection"`` (default for OpenCV/legacy parity),
            ``"ignore"`` (preserve original border pixels), or
            ``"null"`` (zero padding outside boundaries).

    Returns:
        Filtered image matching input shape and dtype.
    """
    mode = validate_border_mode(border_mode)
    if mode == BORDER_REFLECTION:
        return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    if mode == BORDER_NULL:
        return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    # mode == BORDER_IGNORE: keep border rows/cols identical to original input
    kh, kw = kernel.shape[:2]
    pad_y = kh // 2
    pad_x = kw // 2
    rows, cols = image.shape[:2]
    out = image.copy()
    if rows <= 2 * pad_y or cols <= 2 * pad_x:
        return out
    filtered = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    out[pad_y : rows - pad_y, pad_x : cols - pad_x] = filtered[
        pad_y : rows - pad_y, pad_x : cols - pad_x
    ]
    return out
