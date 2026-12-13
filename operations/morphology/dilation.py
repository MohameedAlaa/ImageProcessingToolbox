# ============================================================
# PIXELLAB OPERATION: MORPHOLOGICAL DILATION
# SEARCH TAG: PX:MORPHOLOGY:DILATION
# ORIGINAL SOURCE: 02_median_dilation_erosion.cpp (src1.jpg)
# PURPOSE: Convert to binary (THRESH_BINARY, T=128) and expand foreground via 9x9 SE dilation.
# ============================================================
"""Morphological Dilation operation (from ``02_median_dilation_erosion.cpp``).

Reference sequence (``src1.jpg``):
    Mat src1 = imread("src1.jpg", IMREAD_GRAYSCALE);
    threshold(src1, src1, 50, 255, THRESH_BINARY);
    Mat SE = Mat::ones(9, 9, CV_8U);
    dilate(src1, dst, SE);
"""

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
    validate_morphology_mode,
)


def apply_detailed(
    image: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
    kernel_width: int = DEFAULT_SE_WIDTH,
    kernel_height: int = DEFAULT_SE_HEIGHT,
    shape: str = DEFAULT_SE_SHAPE,
    mode: str = MODE_BINARY,
) -> dict[str, object]:
    """Execute Morphological Dilation and return output, binary input, SE, and telemetry."""
    # STEP 1: Validate pipeline mode and build structuring element.
    active_mode = validate_morphology_mode(mode)
    se = build_structuring_element(kernel_width, kernel_height, shape)

    # STEP 2: Academic binary pipeline thresholds grayscale at T (default 128) first.
    if active_mode == MODE_BINARY:
        gray_u8, binary = prepare_binary_input(image, threshold=threshold)
        dilated = cv2.dilate(binary, se)
        fg_before = int(np.count_nonzero(binary))
        fg_after = int(np.count_nonzero(dilated))
        return {
            "output_image": dilated,
            "binary_image": binary,
            "gray_image": gray_u8,
            "structuring_element": se,
            "threshold": int(threshold),
            "kernel_width": int(kernel_width),
            "kernel_height": int(kernel_height),
            "shape": shape,
            "mode": active_mode,
            "foreground_before": fg_before,
            "foreground_after": fg_after,
        }

    # STEP 3: Optional extended grayscale morphology skips binary thresholding.
    gray_u8 = to_uint8_grayscale(image)
    dilated = cv2.dilate(gray_u8, se)
    return {
        "output_image": dilated,
        "binary_image": None,
        "gray_image": gray_u8,
        "structuring_element": se,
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
) -> np.ndarray:
    """Apply Morphological Dilation and return the processed ``uint8`` image."""
    result = apply_detailed(
        image,
        threshold=threshold,
        kernel_width=kernel_width,
        kernel_height=kernel_height,
        shape=shape,
        mode=mode,
    )
    return result["output_image"]  # type: ignore[return-value]
