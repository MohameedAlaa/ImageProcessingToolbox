# ============================================================
# PIXELLAB OPERATION: LOG EDGE-BASED SEGMENTATION
# SEARCH TAG: PX:SEGMENTATION:LOG
# ORIGINAL SOURCE: 01_edge_threshold_segmentation.cpp
# PURPOSE: Convolve grayscale image with exact 5x5 LoG kernel (sum=0, center=16).
# ============================================================
"""LoG Edge-Based Segmentation (from ``01_edge_threshold_segmentation.cpp``).

Authoritative 5x5 kernel (sum = 0, CV_32F):
     0   0  -1   0   0
     0  -1  -2  -1   0
    -1  -2  16  -2  -1
     0  -1  -2  -1   0
     0   0  -1   0   0

Academic Reference Note:
    The supplied C++ program computes ``filter2D(src, dstL, CV_8UC1, kernel_LOG)``
    followed by ``normalize(dstL, dstL, 0, 255, NORM_MINMAX, CV_8U)`` and displays
    an edge-response map rather than region-labeled segmentation. Because ``CV_8UC1``
    saturates negative convolution values to 0, an optional ``signed_response`` mode
    using ``CV_32F`` is also provided to preserve positive and negative polarity.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

MODE_ACADEMIC: str = "academic_reference"
MODE_SIGNED: str = "signed_response"
SUPPORTED_MODES: tuple[str, ...] = (MODE_ACADEMIC, MODE_SIGNED)

RAW_KERNEL: np.ndarray = np.array(
    [
        [0, 0, -1, 0, 0],
        [0, -1, -2, -1, 0],
        [-1, -2, 16, -2, -1],
        [0, -1, -2, -1, 0],
        [0, 0, -1, 0, 0],
    ],
    dtype=np.float32,
)
KERNEL: np.ndarray = RAW_KERNEL


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    gray = ensure_grayscale(image)
    if gray.dtype == np.uint8:
        return gray
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def apply_detailed(
    image: np.ndarray,
    mode: str = MODE_ACADEMIC,
) -> dict[str, object]:
    """Compute LoG 5×5 convolution response and return display image plus telemetry."""
    # STEP 1: Validate input image and visualization mode without mutating source.
    validate_image(image)
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported LoG mode {mode!r}; expected 'academic_reference' or 'signed_response'."
        )

    gray = ensure_grayscale(image)
    gray_u8 = _to_uint8_gray(image)

    # STEP 2: Always compute full signed CV_32F response for accurate diagnostics.
    signed_response = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, RAW_KERNEL)
    min_resp = float(np.min(signed_response))
    max_resp = float(np.max(signed_response))
    neg_count = int(np.count_nonzero(signed_response < 0))
    pos_count = int(np.count_nonzero(signed_response > 0))

    # STEP 3A: Academic reference reproduces filter2D(..., CV_8UC1) + NORM_MINMAX (0..255).
    if mode == MODE_ACADEMIC:
        raw_u8 = cv2.filter2D(gray_u8, cv2.CV_8UC1, RAW_KERNEL)
        if int(np.max(raw_u8)) == int(np.min(raw_u8)) and int(np.min(raw_u8)) == 0:
            output = np.zeros_like(raw_u8, dtype=np.uint8)
        else:
            output = cv2.normalize(
                raw_u8,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
                dtype=cv2.CV_8U,
            )
        return {
            "output_image": output,
            "raw_u8_response": raw_u8,
            "signed_response": signed_response,
            "min_response": min_resp,
            "max_response": max_resp,
            "negative_count": neg_count,
            "positive_count": pos_count,
            "mode": mode,
            "kernel_sum": int(RAW_KERNEL.sum()),
        }

    # STEP 3B: Signed response mode preserves negative (<128) & positive (>128) around zero (128).
    max_abs = float(np.max(np.abs(signed_response)))
    if max_abs == 0.0:
        output = np.full(signed_response.shape, 128, dtype=np.uint8)
    else:
        scaled = 128.0 + 127.0 * (signed_response / max_abs)
        output = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

    return {
        "output_image": output,
        "raw_u8_response": None,
        "signed_response": signed_response,
        "min_response": min_resp,
        "max_response": max_resp,
        "negative_count": neg_count,
        "positive_count": pos_count,
        "mode": mode,
        "kernel_sum": int(RAW_KERNEL.sum()),
    }


def apply(image: np.ndarray, mode: str = MODE_ACADEMIC) -> np.ndarray:
    """Apply the 5×5 LoG Edge-Based Segmentation kernel and return a ``uint8`` 2D image."""
    result = apply_detailed(image, mode=mode)
    return result["output_image"]  # type: ignore[return-value]
