# ============================================================
# PIXELLAB OPERATION: IMAGE SCALING
# SEARCH TAG: PX:GEOMETRY:SCALING
# ORIGINAL SOURCE: main (3).cpp
# PURPOSE: Scale via Academic Mode (top-left half crop + 2x INTER_NEAREST) or Custom Mode (full-image X/Y scaling).
# ============================================================
"""Image Scaling with Academic and Custom Modes (from ``main (3).cpp``).

Supports two distinct modes:
- **Academic Mode** (default, exact ``main (3).cpp`` behavior):
  Crops the top-left quadrant ``[0 : rows // 2, 0 : cols // 2]`` and resizes by
  a fixed ``2.0x`` factor using ``cv2.INTER_NEAREST``.
- **Custom Mode**:
  Scales the full input image using independently configurable horizontal
  (``scale_x``) and vertical (``scale_y``) factors within ``[0.25, 4.0]`` using
  ``cv2.INTER_NEAREST``.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.validation import validate_image

MODE_ACADEMIC: str = "academic"
MODE_CUSTOM: str = "custom"
MODE_ROI_ZOOM: str = "roi_zoom"
VALID_MODES: tuple[str, ...] = (MODE_ACADEMIC, MODE_CUSTOM, MODE_ROI_ZOOM)

ACADEMIC_SCALE_FACTOR: float = 2.0
DEFAULT_SCALE_FACTOR: float = ACADEMIC_SCALE_FACTOR

MIN_CUSTOM_SCALE: float = 0.25
MAX_CUSTOM_SCALE: float = 4.0
DEFAULT_CUSTOM_SCALE_X: float = 1.0
DEFAULT_CUSTOM_SCALE_Y: float = 1.0

MIN_ROI_DIVISOR: float = 1.0
MAX_ROI_DIVISOR: float = 8.0
DEFAULT_ROI_DIV_X: float = 2.0
DEFAULT_ROI_DIV_Y: float = 2.0
DEFAULT_ROI_FX: float = 2.0
DEFAULT_ROI_FY: float = 2.0


def _validate_custom_factor(value: float, name: str) -> float:
    """Validate that a custom scale factor is numeric (not bool) and within [0.25, 4.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    factor = float(value)
    if not np.isfinite(factor) or not (MIN_CUSTOM_SCALE <= factor <= MAX_CUSTOM_SCALE):
        raise ValueError(
            f"{name} must be between {MIN_CUSTOM_SCALE} and {MAX_CUSTOM_SCALE}, got {factor}."
        )
    return factor


def _validate_roi_divisor(value: float, name: str) -> float:
    """Validate that an ROI zoom divisor is numeric (not bool) and within [1.0, 8.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    divisor = float(value)
    if not np.isfinite(divisor) or not (MIN_ROI_DIVISOR <= divisor <= MAX_ROI_DIVISOR):
        raise ValueError(
            f"{name} must be between {MIN_ROI_DIVISOR} and {MAX_ROI_DIVISOR}, got {divisor}."
        )
    return divisor


def predict_output_dimensions(
    rows: int,
    cols: int,
    mode: str = MODE_ACADEMIC,
    scale_x: float = DEFAULT_CUSTOM_SCALE_X,
    scale_y: float = DEFAULT_CUSTOM_SCALE_Y,
    roi_div_x: float = DEFAULT_ROI_DIV_X,
    roi_div_y: float = DEFAULT_ROI_DIV_Y,
) -> dict[str, int]:
    """Compute exact crop and output dimensions for the chosen scaling mode.

    Args:
        rows: Source image height in pixels.
        cols: Source image width in pixels.
        mode: ``"academic"`` (top-left half crop + fixed 2x), ``"custom"`` (full image),
            or ``"roi_zoom"`` (top-left ``[0:rows/roi_div_y, 0:cols/roi_div_x]`` + resize ``(fx, fy)``).
        scale_x: Horizontal resize factor in ``[0.25, 4.0]``.
        scale_y: Vertical resize factor in ``[0.25, 4.0]``.
        roi_div_x: ROI horizontal divisor in ``[1.0, 8.0]`` (used when ``mode="roi_zoom"``).
        roi_div_y: ROI vertical divisor in ``[1.0, 8.0]`` (used when ``mode="roi_zoom"``).

    Returns:
        Dictionary with ``crop_width``, ``crop_height``, ``output_width``, and ``output_height``.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"Image dimensions must be positive, got ({rows}, {cols}).")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid scaling mode {mode!r}. Expected one of {VALID_MODES}.")

    if mode == MODE_ACADEMIC:
        if rows < 2 or cols < 2:
            raise ValueError(
                f"Image must be at least 2x2 for Academic top-left half crop, got ({rows}, {cols})."
            )
        crop_h = rows // 2
        crop_w = cols // 2
        return {
            "crop_width": crop_w,
            "crop_height": crop_h,
            "output_width": crop_w * 2,
            "output_height": crop_h * 2,
        }

    fx = _validate_custom_factor(scale_x, "scale_x")
    fy = _validate_custom_factor(scale_y, "scale_y")
    if mode == MODE_ROI_ZOOM:
        dx = _validate_roi_divisor(roi_div_x, "roi_div_x")
        dy = _validate_roi_divisor(roi_div_y, "roi_div_y")
        crop_w = max(1, min(cols, int(cols // dx) if dx.is_integer() else int(cols / dx)))
        crop_h = max(1, min(rows, int(rows // dy) if dy.is_integer() else int(rows / dy)))
        return {
            "crop_width": crop_w,
            "crop_height": crop_h,
            "output_width": max(1, int(round(crop_w * fx))),
            "output_height": max(1, int(round(crop_h * fy))),
        }

    return {
        "crop_width": cols,
        "crop_height": rows,
        "output_width": max(1, int(round(cols * fx))),
        "output_height": max(1, int(round(rows * fy))),
    }


def zoom_image(
    image: np.ndarray,
    xzoom: float = DEFAULT_ROI_DIV_X,
    yzoom: float = DEFAULT_ROI_DIV_Y,
    fx: float = DEFAULT_ROI_FX,
    fy: float = DEFAULT_ROI_FY,
) -> np.ndarray:
    """Crop top-left ROI ``[0:rows/yzoom, 0:cols/xzoom]`` and resize by ``(fx, fy)`` (Lab 04)."""
    validate_image(image)
    rows, cols = image.shape[:2]
    dims = predict_output_dimensions(
        rows=rows,
        cols=cols,
        mode=MODE_ROI_ZOOM,
        scale_x=fx,
        scale_y=fy,
        roi_div_x=xzoom,
        roi_div_y=yzoom,
    )
    roi = image[0 : dims["crop_height"], 0 : dims["crop_width"]]
    return cv2.resize(
        roi,
        (dims["output_width"], dims["output_height"]),
        interpolation=cv2.INTER_NEAREST,
    )


def apply(
    image: np.ndarray,
    mode: str = MODE_ACADEMIC,
    scale_x: float = DEFAULT_CUSTOM_SCALE_X,
    scale_y: float = DEFAULT_CUSTOM_SCALE_Y,
    roi_div_x: float = DEFAULT_ROI_DIV_X,
    roi_div_y: float = DEFAULT_ROI_DIV_Y,
) -> np.ndarray:
    """Resize ``image`` in Academic Mode (C++ original), Custom Mode, or Top-Left ROI Zoom Mode.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        mode: ``"academic"`` (default) crops ``[0:rows//2, 0:cols//2]`` and scales by ``2.0x``;
            ``"custom"`` scales the full image by ``(scale_x, scale_y)``;
            ``"roi_zoom"`` crops top-left ROI ``(cols/roi_div_x, rows/roi_div_y)`` and scales by ``(scale_x, scale_y)``.
        scale_x: Horizontal factor in ``[0.25, 4.0]`` (default ``1.0``).
        scale_y: Vertical factor in ``[0.25, 4.0]`` (default ``1.0``).
        roi_div_x: ROI horizontal divisor in ``[1.0, 8.0]`` (default ``2.0``).
        roi_div_y: ROI vertical divisor in ``[1.0, 8.0]`` (default ``2.0``).

    Returns:
        Resized image using ``cv2.INTER_NEAREST`` interpolation without mutating source.
    """
    # STEP 1: Validate input image and compute/validate mode dimensions.
    validate_image(image)
    rows, cols = image.shape[:2]
    dims = predict_output_dimensions(
        rows=rows,
        cols=cols,
        mode=mode,
        scale_x=scale_x,
        scale_y=scale_y,
        roi_div_x=roi_div_x,
        roi_div_y=roi_div_y,
    )

    # STEP 2: Academic Mode — fixed original C++ top-left half crop + 2x INTER_NEAREST.
    if mode == MODE_ACADEMIC:
        cropped = image[0 : rows // 2, 0 : cols // 2]
        return cv2.resize(
            cropped,
            None,
            fx=ACADEMIC_SCALE_FACTOR,
            fy=ACADEMIC_SCALE_FACTOR,
            interpolation=cv2.INTER_NEAREST,
        )

    # STEP 3: Top-Left ROI Zoom Mode — Lab 04 configurable ROI slice + INTER_NEAREST scale.
    if mode == MODE_ROI_ZOOM:
        roi = image[0 : dims["crop_height"], 0 : dims["crop_width"]]
        return cv2.resize(
            roi,
            (dims["output_width"], dims["output_height"]),
            interpolation=cv2.INTER_NEAREST,
        )

    # STEP 4: Custom Mode — full-image resize using independent X and Y scale factors.
    return cv2.resize(
        image,
        (dims["output_width"], dims["output_height"]),
        interpolation=cv2.INTER_NEAREST,
    )
