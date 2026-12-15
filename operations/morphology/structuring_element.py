# ============================================================
# PIXELLAB OPERATION: MORPHOLOGY STRUCTURING ELEMENT & BINARY PREP
# SEARCH TAG: PX:MORPHOLOGY:STRUCTURING_ELEMENT
# ORIGINAL SOURCE: 02_median_dilation_erosion.cpp
# PURPOSE: Build structuring elements (default 9x9 CV_8U ones) & threshold to binary (T=128).
# ============================================================
"""Shared structuring-element builder and binary thresholding utilities."""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

DEFAULT_THRESHOLD: int = 128
LEGACY_DEMO_THRESHOLD: int = 50
MAX_BINARY_VALUE: int = 255
DEFAULT_SE_WIDTH: int = 9
DEFAULT_SE_HEIGHT: int = 9
DEFAULT_SE_SHAPE: str = "rect"
DEFAULT_ANCHOR: tuple[int, int] = (-1, -1)
SUPPORTED_SHAPES: tuple[str, ...] = ("rect", "ellipse", "cross")
MODE_BINARY: str = "binary"
MODE_GRAYSCALE: str = "grayscale"
SUPPORTED_MODES: tuple[str, ...] = (MODE_BINARY, MODE_GRAYSCALE)


def validate_anchor(
    anchor_x: int,
    anchor_y: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Validate structuring element origin/anchor ``(anchor_x, anchor_y)``.

    ``(-1, -1)`` selects the centered anchor ``(width // 2, height // 2)``.
    Otherwise ``0 <= anchor_x < width`` and ``0 <= anchor_y < height``.
    """
    for name, val in (("anchor_x", anchor_x), ("anchor_y", anchor_y)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    ax, ay = int(anchor_x), int(anchor_y)
    if ax == -1 and ay == -1:
        return (width // 2, height // 2)
    if ax == -1:
        ax = width // 2
    if ay == -1:
        ay = height // 2
    if not (0 <= ax < width) or not (0 <= ay < height):
        raise ValueError(
            f"Anchor ({ax}, {ay}) out of bounds for structuring element ({width}x{height})."
        )
    return (ax, ay)


def validate_threshold(threshold: int) -> int:
    """Validate binary threshold in ``[0, 255]``."""
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError(f"Binary threshold must be an integer, got {type(threshold).__name__}.")
    if threshold < 0 or threshold > 255:
        raise ValueError(f"Binary threshold must be between 0 and 255, got {threshold}.")
    return threshold


def validate_kernel_size(width: int, height: int) -> tuple[int, int]:
    """Validate positive structuring element dimensions up to 51×51."""
    for name, val in (("width", width), ("height", height)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"Structuring element {name} must be an integer, got {type(val).__name__}.")
        if val < 1 or val > 51:
            raise ValueError(f"Structuring element {name} must be between 1 and 51, got {val}.")
    return width, height


def validate_morphology_mode(mode: str) -> str:
    """Validate morphological pipeline mode ('binary' or 'grayscale')."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported morphology mode {mode!r}; expected 'binary' or 'grayscale'.")
    return mode


def to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate ``image`` and return an immutable 2D ``uint8`` grayscale array."""
    validate_image(image)
    gray = ensure_grayscale(image)
    if gray.dtype == np.uint8:
        return gray
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def build_structuring_element(
    width: int = DEFAULT_SE_WIDTH,
    height: int = DEFAULT_SE_HEIGHT,
    shape: str = DEFAULT_SE_SHAPE,
) -> np.ndarray:
    """Create a ``CV_8U`` binary structuring element matrix.

    Default ``build_structuring_element(9, 9, "rect")`` matches the C++ reference
    ``Mat SE = Mat::ones(9, 9, CV_8U);``.
    """
    w, h = validate_kernel_size(width, height)
    if shape == "rect":
        return np.ones((h, w), dtype=np.uint8)
    if shape == "ellipse":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h))
    if shape == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (w, h))
    raise ValueError(
        f"Unsupported structuring element shape {shape!r}; expected one of {SUPPORTED_SHAPES}."
    )


def prepare_binary_input(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``image`` to 8-bit grayscale and apply ``cv2.THRESH_BINARY``."""
    thresh = validate_threshold(threshold)
    gray_u8 = to_uint8_grayscale(image)
    _, binary = cv2.threshold(gray_u8, thresh, MAX_BINARY_VALUE, cv2.THRESH_BINARY)
    return gray_u8, binary
