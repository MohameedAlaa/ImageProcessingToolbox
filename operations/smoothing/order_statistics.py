# ============================================================
# PIXELLAB SHARED HELPER: ORDER-STATISTICS WINDOW ENGINE
# SEARCH TAG: PX:SMOOTHING:ORDER_STATISTICS
# ORIGINAL SOURCE: Image_Processing_Labs_Results.pdf (Lab 15)
# PURPOSE: Shared sorted_window() helper & border-preserving Min/Median/Max engine.
# ============================================================
"""Shared Order-Statistics Filtering Engine (Lab 15).

Academic reference implements spatial neighborhood sorting:
    1. Extract ksize x ksize neighborhood around interior pixel (r, c)
    2. Sort intensity values -> sorted_window(img, r, c, offset)
    3. Pick index 0 (Min), len // 2 (Median), or -1 (Max)
    4. Preserve border rows/columns untouched (original pixel values retained)
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image
from operations.smoothing.border_handling import (
    BORDER_IGNORE,
    BORDER_NULL,
    BORDER_REFLECTION,
    validate_border_mode,
)

StatKind = Literal["min", "median", "max"]
DEFAULT_KSIZE: int = 3
SUPPORTED_KSIZES: tuple[int, ...] = (3, 5, 7, 9, 11)


def validate_ksize(ksize: int) -> int:
    """Validate that order-statistic window size is an odd integer >= 3."""
    if isinstance(ksize, bool) or not isinstance(ksize, int):
        raise TypeError(f"Kernel size must be an integer, got {type(ksize).__name__}.")
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"Kernel size must be an odd integer >= 3, got {ksize}.")
    return ksize


def sorted_window(img: np.ndarray, r: int, c: int, offset: int = 1) -> list[int]:
    """Return sorted neighborhood intensities around ``(r, c)`` for a single channel.

    Matches the Lab 15 academic helper ``sorted_window(img, r, c, offset)``:
    collects all ``(2 * offset + 1)^2`` samples in ``img[r-offset:r+offset+1, c-offset:c+offset+1]``
    and returns them in ascending sorted order.
    """
    if img.ndim != 2:
        raise ValueError(f"sorted_window expects a 2D single-channel image, got ndim={img.ndim}.")
    if offset < 1:
        raise ValueError(f"offset must be >= 1, got {offset}.")
    rows, cols = img.shape
    if r < offset or r >= rows - offset or c < offset or c >= cols - offset:
        raise ValueError(
            f"Coordinates ({r}, {c}) lie on border for offset={offset} and shape=({rows}, {cols})."
        )
    window = img[r - offset : r + offset + 1, c - offset : c + offset + 1]
    return sorted(int(val) for val in window.ravel())


def _filter_channel_border_preserving(
    channel: np.ndarray,
    stat: StatKind,
    ksize: int,
) -> np.ndarray:
    """Apply border-preserving Min/Median/Max on a 2D array (bit-identical to sorted_window)."""
    offset = ksize // 2
    rows, cols = channel.shape
    out = channel.copy()
    if rows < ksize or cols < ksize:
        return out

    if stat == "min":
        se = np.ones((ksize, ksize), dtype=np.uint8)
        filtered = cv2.erode(channel, se)
        out[offset : rows - offset, offset : cols - offset] = filtered[
            offset : rows - offset, offset : cols - offset
        ]
        return out

    if stat == "max":
        se = np.ones((ksize, ksize), dtype=np.uint8)
        filtered = cv2.dilate(channel, se)
        out[offset : rows - offset, offset : cols - offset] = filtered[
            offset : rows - offset, offset : cols - offset
        ]
        return out

    if stat == "median":
        if channel.dtype == np.uint8 or (channel.dtype != np.float64 and ksize <= 5):
            filtered = cv2.medianBlur(channel, ksize)
            out[offset : rows - offset, offset : cols - offset] = filtered[
                offset : rows - offset, offset : cols - offset
            ]
            return out
        windows = np.lib.stride_tricks.sliding_window_view(channel, (ksize, ksize))
        mid = (ksize * ksize) // 2
        flat = windows.reshape(-1, ksize * ksize)
        medians = np.partition(flat, mid, axis=1)[:, mid].reshape(rows - 2 * offset, cols - 2 * offset)
        out[offset : rows - offset, offset : cols - offset] = medians
        return out

    raise ValueError(f"Unsupported order statistic '{stat}'. Expected 'min', 'median', or 'max'.")


def _filter_channel_with_border(
    channel: np.ndarray,
    stat: StatKind,
    ksize: int,
    border_mode: str = BORDER_IGNORE,
) -> np.ndarray:
    """Apply Min/Median/Max on a 2D array with selectable border handling."""
    mode = validate_border_mode(border_mode)
    if mode == BORDER_IGNORE:
        return _filter_channel_border_preserving(channel, stat, ksize)

    offset = ksize // 2
    cv_border = cv2.BORDER_REFLECT_101 if mode == BORDER_REFLECTION else cv2.BORDER_CONSTANT
    padded = cv2.copyMakeBorder(channel, offset, offset, offset, offset, cv_border, value=0)
    filtered_padded = _filter_channel_border_preserving(padded, stat, ksize)
    rows, cols = channel.shape
    return filtered_padded[offset : offset + rows, offset : offset + cols].copy()


def apply_order_statistic(
    image: np.ndarray,
    stat: StatKind,
    ksize: int = DEFAULT_KSIZE,
    preserve_color: bool = False,
    border_mode: str = BORDER_IGNORE,
) -> np.ndarray:
    """Apply an order-statistic filter (``min``, ``median``, or ``max``) with selectable border handling.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA array.
        stat: Statistic to select from each sorted local window (``min``, ``median``, ``max``).
        ksize: Odd square window size >= 3 (default ``3``).
        preserve_color: When ``False`` (Academic default), converts BGR/BGRA to 2D grayscale first.
            When ``True`` (Extended Color Mode), filters BGR channels independently and preserves alpha.
        border_mode: ``"ignore"`` (default, preserves borders), ``"reflection"``, or ``"null"`` (zero padding).

    Returns:
        Filtered image array.
    """
    # STEP 1: Validate source image, odd window size, and border mode without mutating input.
    validate_image(image)
    k = validate_ksize(ksize)
    mode = validate_border_mode(border_mode)

    # STEP 2: Academic default operates on single-channel grayscale.
    if not preserve_color or image.ndim == 2:
        gray = ensure_grayscale(image)
        return _filter_channel_with_border(gray, stat, k, border_mode=mode)

    # STEP 3: Extended Color Mode filters BGR channels independently and keeps alpha untouched.
    out = image.copy()
    for ch in range(3):
        out[:, :, ch] = _filter_channel_with_border(image[:, :, ch], stat, k, border_mode=mode)
    return out


def apply_order_statistic_reference(
    image: np.ndarray,
    stat: StatKind,
    ksize: int = DEFAULT_KSIZE,
) -> np.ndarray:
    """Explicit pixel-by-pixel reference using ``sorted_window()`` for numerical unit tests."""
    validate_image(image)
    k = validate_ksize(ksize)
    offset = k // 2
    gray = ensure_grayscale(image)
    rows, cols = gray.shape
    out = gray.copy()
    pick_idx = 0 if stat == "min" else (-1 if stat == "max" else (k * k) // 2)
    for r in range(offset, rows - offset):
        for c in range(offset, cols - offset):
            out[r, c] = sorted_window(gray, r, c, offset)[pick_idx]
    return out
