# ============================================================
# PIXELLAB OPERATION: BIT PLANE SLICING
# SEARCH TAG: PX:INTENSITY:BIT_PLANE
# ORIGINAL SOURCE: main (5).cpp
# PURPOSE: Isolate a binary bit plane via bitwise AND (default mask 64).
# ============================================================
"""Bit Plane Slicing (from ``main (5).cpp``).

Extracts a binary bit plane using bitwise AND with ``mask`` (default ``64``,
representing bit 6 where ``2^6 = 64``):

    ``Output = 255 if (Input & mask) != 0 else 0``
"""

from __future__ import annotations

import numpy as np

from core.validation import ensure_grayscale

DEFAULT_MASK: int = 64
VALID_MASKS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)


def apply(image: np.ndarray, mask: int = DEFAULT_MASK) -> np.ndarray:
    """Isolate the specified bit plane via bitwise AND and return a binary image.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        mask: Integer bit mask in ``1..255`` (default ``64``, i.e. bit 6 = ``2^6``).

    Expected Input Format:
        ``uint8`` image array; color inputs are converted to grayscale first.

    Returns:
        Binary 2D ``uint8`` image containing only ``0`` or ``255``.

    Formula:
        ``Output = 255 if (Input & mask) != 0 else 0``
    """
    # STEP 1: Validate integer bit mask is within [1, 255] (reject booleans).
    if isinstance(mask, bool) or not isinstance(mask, (int, np.integer)):
        raise TypeError("Bit mask must be an integer.")
    mask_int = int(mask)
    if not (1 <= mask_int <= 255):
        raise ValueError(f"Bit mask must be between 1 and 255, got {mask_int}.")

    # STEP 2: Convert input to single-channel 8-bit grayscale.
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # STEP 3: Apply bitwise AND with mask and map non-zero pixels to 255, others to 0.
    return np.where((gray_u8 & mask_int) != 0, 255, 0).astype(np.uint8)


def extract_all_planes(image: np.ndarray) -> dict[int, np.ndarray]:
    """Extract all 8 individual binary bit planes (bit 0 = LSB through bit 7 = MSB)."""
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return {
        bit: np.where((gray_u8 & (1 << bit)) != 0, 255, 0).astype(np.uint8)
        for bit in range(8)
    }


def reconstruct_planes(
    image: np.ndarray,
    planes: tuple[int, ...] | list[int],
) -> np.ndarray:
    """Reconstruct an 8-bit grayscale image from the selected bit plane indices (0..7).

    Formula:
        ``Output = sum_{k in planes} ((Input & (1 << k)))``  (equivalent to ``Input & bitmask``)
    """
    if isinstance(planes, (str, bytes)) or not hasattr(planes, "__iter__"):
        raise TypeError("planes must be an iterable of integer bit indices in 0..7.")
    plane_list = list(planes)
    if not plane_list:
        raise ValueError("At least one bit plane index (0..7) must be selected for reconstruction.")
    bitmask = 0
    for bit in plane_list:
        if isinstance(bit, bool) or not isinstance(bit, (int, np.integer)):
            raise TypeError(f"Bit plane index must be an integer, got {type(bit).__name__}.")
        bit_int = int(bit)
        if not (0 <= bit_int <= 7):
            raise ValueError(f"Bit plane index must be between 0 and 7, got {bit_int}.")
        bitmask |= 1 << bit_int

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return (gray_u8 & bitmask).astype(np.uint8)
