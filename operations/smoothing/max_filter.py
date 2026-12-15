# ============================================================
# PIXELLAB OPERATION: MAX FILTER (ORDER STATISTIC 100TH PERCENTILE)
# SEARCH TAG: PX:SMOOTHING:MAX
# ORIGINAL SOURCE: Image_Processing_Labs_Results.pdf (Lab 15)
# PURPOSE: Replace each interior pixel with its 3x3 neighborhood maximum to suppress pepper noise.
# ============================================================
"""Max Order-Statistic Smoothing Filter (from ``Image_Processing_Labs_Results.pdf``, Lab 15)."""

from __future__ import annotations

import numpy as np

from operations.smoothing.border_handling import BORDER_IGNORE
from operations.smoothing.order_statistics import (
    DEFAULT_KSIZE,
    SUPPORTED_KSIZES,
    apply_order_statistic,
    sorted_window,
    validate_ksize,
)

__all__ = ["DEFAULT_KSIZE", "SUPPORTED_KSIZES", "apply", "sorted_window", "validate_ksize"]


def apply(
    image: np.ndarray,
    ksize: int = DEFAULT_KSIZE,
    preserve_color: bool = False,
    border_mode: str = BORDER_IGNORE,
) -> np.ndarray:
    """Apply the Max filter (selects ``sorted_window(img, r, c, offset)[-1]``).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        ksize: Odd window size >= 3 (Academic default ``3``).
        preserve_color: When ``False`` (Academic default), converts color images to grayscale first.
            When ``True`` (Extended Color Mode), filters BGR channels independently and preserves alpha.
        border_mode: ``"ignore"`` (default), ``"reflection"``, or ``"null"`` (zero padding).

    Returns:
        Filtered image where every interior pixel holds the local window maximum.
    """
    return apply_order_statistic(
        image,
        stat="max",
        ksize=ksize,
        preserve_color=preserve_color,
        border_mode=border_mode,
    )
