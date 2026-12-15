# ============================================================
# PIXELLAB OPERATION: MORPHOLOGICAL GRADIENT
# SEARCH TAG: PX:MORPHOLOGY:GRADIENT
# ORIGINAL SOURCE: Lecture W11 (Morphological Gradient: (A ⊕ B) - (A ⊖ B))
# PURPOSE: Extract morphological object boundaries by subtracting erosion from dilation.
# ============================================================
"""Morphological Gradient: ``(A ⊕ B) - (A ⊖ B)`` (Lecture W11)."""

from __future__ import annotations

import cv2
import numpy as np

from operations.morphology.structuring_element import (
    DEFAULT_SE_HEIGHT,
    DEFAULT_SE_SHAPE,
    DEFAULT_SE_WIDTH,
    DEFAULT_THRESHOLD,
    MODE_BINARY,
    build_structuring_element,
    prepare_binary_input,
    to_uint8_grayscale,
    validate_anchor,
    validate_morphology_mode,
)


def apply_detailed(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
    kernel_width: int = DEFAULT_SE_WIDTH,
    kernel_height: int = DEFAULT_SE_HEIGHT,
    shape: str = DEFAULT_SE_SHAPE,
    mode: str = MODE_BINARY,
    anchor_x: int = -1,
    anchor_y: int = -1,
) -> dict[str, object]:
    """Execute Morphological Gradient ``(A ⊕ B) - (A ⊖ B)`` and return intermediate stages."""
    active_mode = validate_morphology_mode(mode)
    se = build_structuring_element(kernel_width, kernel_height, shape)
    anchor = validate_anchor(anchor_x, anchor_y, kernel_width, kernel_height)

    if active_mode == MODE_BINARY:
        gray_u8, binary = prepare_binary_input(image, threshold=threshold)
        dilated = cv2.dilate(binary, se, anchor=anchor)
        eroded = cv2.erode(binary, se, anchor=anchor)
        gradient = cv2.subtract(dilated, eroded)
        return {
            "output_image": gradient,
            "binary_image": binary,
            "dilated_image": dilated,
            "eroded_image": eroded,
            "gray_image": gray_u8,
            "structuring_element": se,
            "anchor": anchor,
            "threshold": int(threshold),
            "kernel_width": int(kernel_width),
            "kernel_height": int(kernel_height),
            "shape": shape,
            "mode": active_mode,
            "foreground_before": int(np.count_nonzero(binary)),
            "foreground_after": int(np.count_nonzero(gradient)),
        }

    gray_u8 = to_uint8_grayscale(image)
    dilated = cv2.dilate(gray_u8, se, anchor=anchor)
    eroded = cv2.erode(gray_u8, se, anchor=anchor)
    gradient = cv2.subtract(dilated, eroded)
    return {
        "output_image": gradient,
        "binary_image": None,
        "dilated_image": dilated,
        "eroded_image": eroded,
        "gray_image": gray_u8,
        "structuring_element": se,
        "anchor": anchor,
        "threshold": None,
        "kernel_width": int(kernel_width),
        "kernel_height": int(kernel_height),
        "shape": shape,
        "mode": active_mode,
        "foreground_before": None,
        "foreground_after": None,
    }


def apply(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
    kernel_width: int = DEFAULT_SE_WIDTH,
    kernel_height: int = DEFAULT_SE_HEIGHT,
    shape: str = DEFAULT_SE_SHAPE,
    mode: str = MODE_BINARY,
    anchor_x: int = -1,
    anchor_y: int = -1,
) -> np.ndarray:
    """Apply Morphological Gradient ``(A ⊕ B) - (A ⊖ B)`` and return the ``uint8`` result."""
    return apply_detailed(
        image,
        threshold=threshold,
        kernel_width=kernel_width,
        kernel_height=kernel_height,
        shape=shape,
        mode=mode,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
    )["output_image"]  # type: ignore[return-value]
