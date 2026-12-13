# ============================================================
# PIXELLAB CORE: BUILT-IN ACADEMIC SAMPLE IMAGE GENERATORS
# SEARCH TAG: PX:CORE:SAMPLE_IMAGES
# PURPOSE: Generate deterministic RGB (BGR) and Grayscale test images without external files.
# ============================================================
"""Deterministic RGB and Grayscale test image generators for PixelLab Studio."""

from __future__ import annotations

import cv2
import numpy as np


def create_rgb_test_image() -> np.ndarray:
    """Create a rich 480x640 3-channel BGR Studio test image.

    Contains varied chrominance regions, a low-contrast shadowed panel (ideal for
    comparing Global HE vs CLAHE and YCrCb color preservation), gradients, crisp
    horizontal/vertical/diagonal edges, fine texture stripes, and text.
    """
    rows, cols = 480, 640
    img = np.zeros((rows, cols, 3), dtype=np.uint8)

    # Low-contrast cool background with smooth gradient (great testbed for HE/CLAHE)
    xs = np.linspace(26, 78, cols, dtype=np.float32)
    ys = np.linspace(18, 56, rows, dtype=np.float32)[:, None]
    img[:, :, 0] = np.clip(xs * 0.85 + ys * 0.45, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(xs * 0.55 + ys * 0.35, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(28 + ys * 0.30, 0, 255).astype(np.uint8)

    # Low-contrast teal/amber shadow block (top-left) for Scaling & CLAHE detail inspection
    cv2.rectangle(img, (24, 24), (296, 212), (92, 74, 48), -1)
    cv2.rectangle(img, (24, 24), (296, 212), (225, 165, 72), 2)
    cv2.rectangle(img, (44, 48), (144, 148), (218, 108, 44), -1)
    cv2.putText(img, "PIXELLAB", (156, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (242, 246, 252), 2)
    cv2.putText(img, "RGB TEST", (156, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (165, 205, 245), 2)

    # Warm orange-gold target ring (top-right) for YCrCb chrominance preservation checks
    cv2.circle(img, (475, 122), 78, (35, 152, 232), -1)
    cv2.circle(img, (475, 122), 42, (28, 34, 48), -1)
    cv2.circle(img, (475, 122), 22, (110, 198, 120), -1)

    # Low-contrast nested squares (bottom-left) to stress Global HE vs CLAHE
    cv2.rectangle(img, (30, 246), (290, 446), (48, 56, 66), -1)
    cv2.rectangle(img, (58, 274), (262, 418), (62, 74, 88), -1)
    cv2.rectangle(img, (92, 304), (228, 388), (78, 92, 108), -1)
    cv2.putText(img, "LOW CONTRAST", (96, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (96, 114, 134), 1)

    # Directional grid + diagonal lines (bottom-right) for Smoothing, Edges & DFT
    for y in range(252, 444, 18):
        cv2.line(img, (325, y), (608, y), (195, 212, 235), 2)
    for x in range(340, 600, 32):
        cv2.line(img, (x, 252), (x + 26, 442), (120, 168, 240), 2)

    return img


def create_grayscale_test_image() -> np.ndarray:
    """Create a rich 480x640 2D single-channel uint8 grayscale test image.

    Contains a uniform dark surround, low-contrast intensity ramp, shadow detail,
    bright circular ring, step edges, and high-frequency grid lines.
    """
    rows, cols = 480, 640
    img = np.full((rows, cols), 34, dtype=np.uint8)

    # Smooth horizontal intensity ramp band across upper-left
    ramp = np.linspace(45, 210, 250, dtype=np.uint8)
    img[32:180, 36:286] = ramp[None, :]
    cv2.rectangle(img, (36, 32), (286, 180), 235, 2)
    cv2.putText(img, "GRAY 8-BIT", (54, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 25, 3)
    cv2.putText(img, "GRAY 8-BIT", (54, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 245, 1)

    # High-contrast concentric ring (upper-right) for DFT ringing & Edge tests
    cv2.circle(img, (475, 118), 76, 224, -1)
    cv2.circle(img, (475, 118), 40, 28, -1)
    cv2.circle(img, (475, 118), 16, 175, -1)

    # Low-contrast dark pocket (bottom-left) to evaluate HE vs CLAHE
    cv2.rectangle(img, (36, 235), (286, 442), 52, -1)
    cv2.rectangle(img, (68, 265), (254, 412), 68, -1)
    cv2.rectangle(img, (104, 295), (218, 382), 86, -1)
    cv2.putText(img, "SHADOW", (122, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 108, 1)

    # Fine checkerboard / grid pattern (bottom-right) for DFT low-pass & Smoothing
    for y in range(245, 440, 14):
        cv2.line(img, (330, y), (604, y), 215, 2)
    for x in range(344, 600, 28):
        cv2.line(img, (x, 245), (x + 22, 438), 165, 2)

    return img
