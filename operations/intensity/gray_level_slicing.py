# ============================================================
# PIXELLAB OPERATION: GRAY LEVEL SLICING
# SEARCH TAG: PX:INTENSITY:GRAY_LEVEL
# ORIGINAL SOURCE: main (5).cpp
# PURPOSE: Highlight pixels strictly inside (100, 200) to 255 (Legacy preset 130..200).
# ============================================================
"""Gray Level Slicing (from ``main (5).cpp`` & Lab 11).

Highlights intensities strictly between ``lower`` (default ``100``, Legacy ``130``) and
``upper`` (default ``200``) to ``255`` while preserving (or suppressing) all other pixels:

    ``Output = 255 if (lower < Input < upper) else Input``
"""

from __future__ import annotations

import numpy as np

from core.validation import ensure_grayscale

DEFAULT_LOWER: int = 100
DEFAULT_UPPER: int = 200
LEGACY_LOWER: int = 130
LEGACY_UPPER: int = 200
MODE_PRESERVE: str = "preserve"
MODE_SUPPRESS: str = "suppress"
VALID_MODES: tuple[str, ...] = (MODE_PRESERVE, MODE_SUPPRESS)
DEFAULT_MODE: str = MODE_PRESERVE
DEFAULT_OUTSIDE_VALUE: int = 0


def apply(
    image: np.ndarray,
    lower: int = DEFAULT_LOWER,
    upper: int = DEFAULT_UPPER,
    mode: str = DEFAULT_MODE,
    outside_value: int = DEFAULT_OUTSIDE_VALUE,
) -> np.ndarray:
    """Highlight pixels strictly inside ``(lower, upper)`` to ``255``.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        lower: Strict lower threshold (default ``100``, Legacy ``130``).
        upper: Strict upper threshold (default ``200``).

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        2D ``uint8`` grayscale image where ``lower < pixel < upper`` becomes ``255``
        and boundary/outside pixels retain their original grayscale value.

    Formula:
        Preserve: ``Output = 255 if (A < Input < B) else Input``
        Suppress: ``Output = 255 if (A < Input < B) else C`` (``mode='suppress'``,
        ``outside_value=C`` default 0; default A=100, B=200, legacy preset A=130).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'preserve' or 'suppress'.")
    if isinstance(outside_value, bool) or not isinstance(outside_value, (int, np.integer)):
        raise TypeError("outside_value must be an integer.")
    if not (0 <= int(outside_value) <= 255):
        raise ValueError(f"outside_value must be between 0 and 255, got {outside_value}.")
    # STEP 1: Validate integer threshold bounds (0 <= lower < upper <= 255).
    if isinstance(lower, bool) or isinstance(upper, bool):
        raise TypeError("Thresholds must be integers, not booleans.")
    if not isinstance(lower, (int, np.integer)) or not isinstance(upper, (int, np.integer)):
        raise TypeError("Thresholds 'lower' and 'upper' must be integers.")

    low = int(lower)
    high = int(upper)
    if not (0 <= low < high <= 255):
        raise ValueError(
            f"Thresholds must satisfy 0 <= lower < upper <= 255, got lower={low}, upper={high}."
        )

    # STEP 2: Convert input to single-channel grayscale.
    gray = ensure_grayscale(image)

    # STEP 3: Build strict boolean mask (lower < gray < upper) and preserve outside pixels.
    mask = (gray > low) & (gray < high)
    if mode == MODE_SUPPRESS:
        return np.where(mask, 255, int(outside_value)).astype(np.uint8)
    return np.where(mask, 255, gray).astype(np.uint8)
