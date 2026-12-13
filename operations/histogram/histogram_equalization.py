# ============================================================
# PIXELLAB OPERATION: HISTOGRAM EQUALIZATION (CLASSIC + CLAHE + YCRCB)
# SEARCH TAG: PX:HISTOGRAM:EQUALIZATION
# ORIGINAL SOURCE: main (4).cpp
# PURPOSE: Enhance contrast via Classic Global HE or CLAHE on grayscale or YCrCb luminance.
# ============================================================
"""Histogram Equalization with Classic Global HE and CLAHE (from ``main (4).cpp``).

Supports:
- **Classic Global HE (``mode="classic"``)**: Direct cumulative distribution function
  (CDF) equalization via ``cv2.equalizeHist``.
- **CLAHE (``mode="clahe"``)**: Contrast Limited Adaptive Histogram Equalization using
  local tiles with histogram clip-limit redistribution to prevent noise/background
  over-enhancement.
- **Color Luminance Preservation (``preserve_color=True``)**: For 3/4-channel color
  inputs, equalizes only the ``Y`` luminance channel in ``YCrCb`` color space while
  preserving ``Cr`` and ``Cb`` chrominance, avoiding severe hue shifts.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image
from operations.histogram import histogram_calculation

MODE_CLASSIC: str = "classic"
MODE_CLAHE: str = "clahe"
VALID_MODES: tuple[str, ...] = (MODE_CLASSIC, MODE_CLAHE)

DEFAULT_CLIP_LIMIT: float = 2.0
MIN_CLIP_LIMIT: float = 0.5
MAX_CLIP_LIMIT: float = 40.0

DEFAULT_TILE_GRID_SIZE: int = 8
MIN_TILE_GRID_SIZE: int = 2
MAX_TILE_GRID_SIZE: int = 32


def _validate_parameters(
    mode: str,
    clip_limit: float,
    tile_grid_size: int,
    preserve_color: bool,
) -> tuple[float, int]:
    """Validate equalization mode, CLAHE clip limit, tile grid size, and color flag."""
    if not isinstance(mode, str) or mode not in VALID_MODES:
        raise ValueError(
            f"Invalid equalization mode {mode!r}. Expected one of {VALID_MODES}."
        )
    if (
        isinstance(clip_limit, bool)
        or not isinstance(clip_limit, (int, float, np.integer, np.floating))
    ):
        raise TypeError(f"clip_limit must be numeric, got {type(clip_limit).__name__}.")
    clip_val = float(clip_limit)
    if not math.isfinite(clip_val) or not (MIN_CLIP_LIMIT <= clip_val <= MAX_CLIP_LIMIT):
        raise ValueError(
            f"clip_limit must be within [{MIN_CLIP_LIMIT}, {MAX_CLIP_LIMIT}], got {clip_limit!r}."
        )

    if isinstance(tile_grid_size, bool) or not isinstance(tile_grid_size, (int, np.integer)):
        raise TypeError(
            f"tile_grid_size must be an integer, got {type(tile_grid_size).__name__}."
        )
    grid_val = int(tile_grid_size)
    if not (MIN_TILE_GRID_SIZE <= grid_val <= MAX_TILE_GRID_SIZE):
        raise ValueError(
            f"tile_grid_size must be within [{MIN_TILE_GRID_SIZE}, {MAX_TILE_GRID_SIZE}], got {grid_val}."
        )

    if not isinstance(preserve_color, bool):
        raise TypeError(
            f"preserve_color must be a bool, got {type(preserve_color).__name__}."
        )

    return clip_val, grid_val


def _equalize_channel(
    channel: np.ndarray,
    mode: str,
    clip_limit: float,
    tile_grid_size: int,
) -> np.ndarray:
    """Equalize a single 2D uint8 luminance/grayscale channel."""
    if mode == MODE_CLASSIC:
        return cv2.equalizeHist(channel)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    return clahe.apply(channel)


def apply(
    image: np.ndarray,
    mode: str = MODE_CLASSIC,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    tile_grid_size: int = DEFAULT_TILE_GRID_SIZE,
    preserve_color: bool = True,
) -> dict[str, Any]:
    """Equalize contrast using Classic Global HE or CLAHE on grayscale or YCrCb luminance.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        mode: ``"classic"`` (default for direct API compatibility with ``main (4).cpp``)
            or ``"clahe"`` (Contrast Limited Adaptive Histogram Equalization).
        clip_limit: Contrast amplification clip threshold in ``[0.5, 40.0]`` (default ``2.0``).
        tile_grid_size: Square tile grid dimension ``N`` (``N x N``) in ``[2, 32]`` (default ``8``).
        preserve_color: When ``True`` (default) and input has 3/4 color channels, equalizes
            the ``Y`` luminance channel in ``YCrCb`` space and merges unchanged ``Cr``/``Cb``;
            when ``False``, converts color input to grayscale before equalization.

    Returns:
        Dictionary preserving legacy keys (``gray_image``, ``equalized_image``,
        ``original_histogram``, ``equalized_histogram``, ``total_pixels``) plus
        luminance channels, mode metadata, and summary contrast metrics.
    """
    # STEP 1: Validate input image array and equalization parameters.
    validate_image(image)
    clip_val, grid_val = _validate_parameters(mode, clip_limit, tile_grid_size, preserve_color)

    # STEP 2: Process either single-channel grayscale or Y luminance of YCrCb color image.
    if image.ndim == 2 or not preserve_color:
        gray = ensure_grayscale(image)
        equalized = _equalize_channel(gray, mode, clip_val, grid_val)
        before_ch = gray
        after_ch = equalized
        color_handling = "grayscale"
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        y_eq = _equalize_channel(y_ch, mode, clip_val, grid_val)
        equalized = cv2.cvtColor(cv2.merge([y_eq, cr_ch, cb_ch]), cv2.COLOR_YCrCb2BGR)
        before_ch = y_ch
        after_ch = y_eq
        color_handling = "ycrcb_luminance"

    # STEP 3: Compute before and after 256-bin histograms on the equalized channel.
    orig_hist = histogram_calculation.apply(before_ch)["histogram"]
    eq_hist = histogram_calculation.apply(after_ch)["histogram"]

    # STEP 4: Return full comparison payload and diagnostic contrast metrics.
    return {
        "gray_image": before_ch,
        "equalized_image": equalized,
        "original_histogram": orig_hist,
        "equalized_histogram": eq_hist,
        "total_pixels": int(before_ch.size),
        "input_channel_before": before_ch,
        "output_channel_after": after_ch,
        "mode": mode,
        "color_handling": color_handling,
        "clip_limit": clip_val if mode == MODE_CLAHE else None,
        "tile_grid_size": grid_val if mode == MODE_CLAHE else None,
        "metrics": {
            "mean_before": float(np.mean(before_ch)),
            "mean_after": float(np.mean(after_ch)),
            "std_before": float(np.std(before_ch)),
            "std_after": float(np.std(after_ch)),
            "active_bins_before": int(np.count_nonzero(orig_hist)),
            "active_bins_after": int(np.count_nonzero(eq_hist)),
        },
    }
