# ============================================================
# PIXELLAB OPERATION: HISTOGRAM CALCULATION
# SEARCH TAG: PX:HISTOGRAM:CALCULATION
# ORIGINAL SOURCE: main (4).cpp
# PURPOSE: Compute intensity frequency counts (0..255) for grayscale images.
# ============================================================
"""Grayscale Histogram Calculation (from ``main (4).cpp``).

Converts the input image to 8-bit grayscale and counts intensity frequencies
for every integer gray level ``g`` in ``0..255``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.validation import ensure_grayscale

DEFAULT_OBJECT_THRESHOLD: int = 150


def detect_object(
    image: np.ndarray,
    threshold: int = DEFAULT_OBJECT_THRESHOLD,
) -> dict[str, Any]:
    """Highlight bright foreground pixels (``gray >= threshold``) to ``255`` while preserving others (Lab 05).

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        threshold: Integer threshold in ``[0, 255]`` (default ``150``).

    Returns:
        Dictionary with ``output_image`` / ``highlighted_image`` (2D ``uint8``),
        ``threshold``, ``highlighted_pixels``, ``total_pixels``, ``highlighted_ratio``,
        and ``detected``.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError(f"threshold must be an integer, got {type(threshold).__name__}.")
    if threshold < 0 or threshold > 255:
        raise ValueError(f"threshold must be between 0 and 255, got {threshold}.")

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    out = gray_u8.copy()
    mask = gray_u8 >= threshold
    out[mask] = 255
    highlighted_pixels = int(np.count_nonzero(mask))
    total_pixels = int(gray_u8.size)
    highlighted_ratio = float(highlighted_pixels / total_pixels) if total_pixels > 0 else 0.0
    return {
        "output_image": out,
        "highlighted_image": out,
        "threshold": threshold,
        "highlighted_pixels": highlighted_pixels,
        "total_pixels": total_pixels,
        "highlighted_ratio": highlighted_ratio,
        "detected": highlighted_pixels > 0,
    }


def apply(image: np.ndarray) -> dict[str, Any]:
    """Compute intensity frequency counts (0..255) on the grayscale image.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        Dictionary containing:
        - ``gray_image``: 2D ``uint8`` grayscale array.
        - ``histogram``: 1D ``np.int64`` array of length ``256`` (bins ``0..255``).
        - ``total_pixels``: Total pixel count ``rows * cols``.
        - ``non_zero_counts``: ``dict[int, int]`` mapping present intensities to counts.

    Formula:
        ``hist[g] = count of pixels (r, c) where gray[r, c] == g`` for ``g in 0..255``.
    """
    # STEP 1: Validate input and convert to single-channel 8-bit grayscale.
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # STEP 2: Count frequency of every intensity level 0..255 using np.bincount.
    counts = np.bincount(gray_u8.ravel(), minlength=256).astype(np.int64)

    # STEP 3: Build a dictionary of non-zero intensity counts for quick inspection.
    non_zero_counts = {
        intensity: int(counts[intensity])
        for intensity in range(256)
        if counts[intensity] > 0
    }

    # STEP 4: Return grayscale image, 256-bin histogram, total pixels, and non-zero map.
    return {
        "gray_image": gray_u8,
        "histogram": counts,
        "total_pixels": int(gray_u8.size),
        "non_zero_counts": non_zero_counts,
    }
