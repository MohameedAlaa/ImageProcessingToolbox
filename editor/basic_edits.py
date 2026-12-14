# ============================================================
# PIXELLAB EDITOR STUDIO: BASIC TRANSFORMS & ADJUSTMENTS
# SEARCH TAG: PX:EDITOR:BASIC_EDITS
# PURPOSE: Pure non-destructive Crop, Rotate, Flip, Resize, and color/tone
#          adjustments preserving RGB, Grayscale, and BGRA alpha channels.
# ============================================================
"""Basic image-editing transforms and tonal/color adjustments for Editor Studio."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.validation import validate_image
from editor.selection import SelectionState, build_selection_mask, composite_with_mask
from operations.geometry import flipping

INTERPOLATION_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


@dataclass(frozen=True)
class AdjustmentParams:
    """Interactive tonal and color adjustment values for Editor Studio."""

    brightness: int = 0
    contrast: int = 0
    exposure: float = 0.0
    gamma: float = 1.0
    saturation: int = 0
    vibrance: int = 0
    hue: int = 0
    temperature: int = 0
    tint: int = 0

    def is_identity(self) -> bool:
        """Return ``True`` when all adjustment sliders sit at neutral defaults."""
        return (
            self.brightness == 0
            and self.contrast == 0
            and abs(self.exposure) < 1e-4
            and abs(self.gamma - 1.0) < 1e-4
            and self.saturation == 0
            and self.vibrance == 0
            and self.hue == 0
            and self.temperature == 0
            and self.tint == 0
        )


def rotate_90_cw(image: np.ndarray) -> np.ndarray:
    """Rotate image 90 degrees clockwise without mutating source."""
    validate_image(image)
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE).copy()


def rotate_90_ccw(image: np.ndarray) -> np.ndarray:
    """Rotate image 90 degrees counterclockwise without mutating source."""
    validate_image(image)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE).copy()


def rotate_180(image: np.ndarray) -> np.ndarray:
    """Rotate image 180 degrees without mutating source."""
    validate_image(image)
    return cv2.rotate(image, cv2.ROTATE_180).copy()


def rotate_free(image: np.ndarray, angle_deg: float, expand: bool = True) -> np.ndarray:
    """Rotate image around its center by ``angle_deg`` (positive = CCW)."""
    validate_image(image)
    rows, cols = image.shape[:2]
    cx, cy = cols / 2.0, rows / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)

    if expand:
        cos_v = abs(mat[0, 0])
        sin_v = abs(mat[0, 1])
        new_w = max(1, int(round(rows * sin_v + cols * cos_v)))
        new_h = max(1, int(round(rows * cos_v + cols * sin_v)))
        mat[0, 2] += (new_w / 2.0) - cx
        mat[1, 2] += (new_h / 2.0) - cy
        dsize = (new_w, new_h)
    else:
        dsize = (cols, rows)

    border_val = (0, 0, 0, 0) if (image.ndim == 3 and image.shape[2] == 4) else 0
    return cv2.warpAffine(
        image,
        mat,
        dsize,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    """Mirror image left-right by reusing ``operations.geometry.flipping``."""
    return flipping.apply(image, flip_code=flipping.FLIP_Y)


def flip_vertical(image: np.ndarray) -> np.ndarray:
    """Mirror image top-bottom by reusing ``operations.geometry.flipping``."""
    return flipping.apply(image, flip_code=flipping.FLIP_X)


def flip_both(image: np.ndarray) -> np.ndarray:
    """Mirror image across both horizontal and vertical axes (180° flip)."""
    return flipping.apply(image, flip_code=flipping.FLIP_BOTH)


def crop_image(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Extract sub-rectangle ``[y:y+height, x:x+width]`` with strict bounds validation."""
    validate_image(image)
    rows, cols = image.shape[:2]
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (x, y, width, height)):
        raise TypeError("Crop coordinates (x, y, width, height) must be integers.")
    xi, yi, wi, hi = int(x), int(y), int(width), int(height)
    if wi < 1 or hi < 1:
        raise ValueError(f"Crop width and height must be >= 1, got ({wi}, {hi}).")
    if xi < 0 or yi < 0 or xi + wi > cols or yi + hi > rows:
        raise ValueError(
            f"Crop region ({xi}, {yi}, {wi}x{hi}) exceeds image bounds ({cols}x{rows})."
        )
    return image[yi : yi + hi, xi : xi + wi].copy()


def resize_image(
    image: np.ndarray,
    width: int,
    height: int,
    interpolation: str = "linear",
) -> np.ndarray:
    """Resize image cleanly to ``(width, height)`` using validated interpolation."""
    validate_image(image)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (width, height)):
        raise TypeError("Target width and height must be integers.")
    wi, hi = int(width), int(height)
    if wi < 1 or hi < 1 or wi > 16384 or hi > 16384:
        raise ValueError(f"Target size must be within [1, 16384], got ({wi}, {hi}).")
    if interpolation not in INTERPOLATION_MAP:
        raise ValueError(f"Unsupported interpolation '{interpolation}'.")
    return cv2.resize(image, (wi, hi), interpolation=INTERPOLATION_MAP[interpolation])


def _build_tone_curve() -> np.ndarray:
    """Return normalized linear intensity ramp ``[0.0 .. 1.0]`` for 256 ``uint8`` levels."""
    return np.arange(256, dtype=np.float32) / 255.0


def _apply_tone_and_color(bgr_or_gray: np.ndarray, params: AdjustmentParams) -> np.ndarray:
    """Apply exposure, brightness, contrast, gamma, and color controls onto 2D gray or 3-ch BGR via LUTs."""
    src_u8 = (
        bgr_or_gray
        if bgr_or_gray.dtype == np.uint8
        else np.clip(bgr_or_gray, 0, 255).astype(np.uint8)
    )

    has_tone = (
        abs(params.exposure) > 1e-4
        or params.brightness != 0
        or params.contrast != 0
        or abs(params.gamma - 1.0) > 1e-4
    )
    has_wb = bgr_or_gray.ndim == 3 and (params.temperature != 0 or params.tint != 0)
    has_hsv = bgr_or_gray.ndim == 3 and (
        params.saturation != 0 or params.vibrance != 0 or params.hue != 0
    )

    if not (has_tone or has_wb or has_hsv):
        return src_u8.copy()

    # 1. Build 256-entry tonal curve (Exposure -> Brightness -> Contrast -> Gamma)
    curve = _build_tone_curve()
    if abs(params.exposure) > 1e-4:
        curve = curve * float(2.0 ** float(params.exposure))
    if params.brightness != 0:
        curve = curve + (float(params.brightness) / 200.0)
    if params.contrast != 0:
        c = max(-100.0, min(100.0, float(params.contrast)))
        factor = (100.0 + c) / 100.0 if c < 0 else 1.0 + (c / 100.0) * 1.5
        curve = (curve - 0.5) * factor + 0.5
    curve = np.clip(curve, 0.0, 1.0)

    gamma = max(0.20, min(3.00, float(params.gamma)))
    if abs(gamma - 1.0) > 1e-4:
        curve = np.power(curve, 1.0 / gamma)

    # 2. Apply LUT pass (single C++ OpenCV pass per pixel across RGB/Grayscale)
    if bgr_or_gray.ndim == 3:
        if has_tone or has_wb:
            b_curve = curve.copy()
            g_curve = curve.copy()
            r_curve = curve.copy()
            if params.temperature != 0:
                t_shift = (float(params.temperature) / 100.0) * 0.16
                r_curve = np.clip(r_curve + t_shift, 0.0, 1.0)
                b_curve = np.clip(b_curve - t_shift, 0.0, 1.0)
            if params.tint != 0:
                tint_shift = (float(params.tint) / 100.0) * 0.16
                g_curve = np.clip(g_curve - tint_shift, 0.0, 1.0)
                r_curve = np.clip(r_curve + 0.5 * tint_shift, 0.0, 1.0)
                b_curve = np.clip(b_curve + 0.5 * tint_shift, 0.0, 1.0)
            lut = np.stack(
                [
                    np.clip(np.round(b_curve * 255.0), 0, 255).astype(np.uint8),
                    np.clip(np.round(g_curve * 255.0), 0, 255).astype(np.uint8),
                    np.clip(np.round(r_curve * 255.0), 0, 255).astype(np.uint8),
                ],
                axis=-1,
            ).reshape(1, 256, 3)
            out_u8 = cv2.LUT(src_u8, lut)
        else:
            out_u8 = src_u8.copy()
    else:
        if has_tone:
            lut_gray = np.clip(np.round(curve * 255.0), 0, 255).astype(np.uint8)
            out_u8 = cv2.LUT(src_u8, lut_gray)
        else:
            out_u8 = src_u8.copy()

    # 3. HSV Hue, Saturation & Vibrance LUT pass (color only)
    if has_hsv:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV)
        if params.hue != 0:
            hue_shift = int(round(float(params.hue) / 2.0))
            h_lut = np.mod(np.arange(256, dtype=np.int32) + hue_shift, 180).astype(np.uint8)
            hsv[:, :, 0] = cv2.LUT(hsv[:, :, 0], h_lut)
        if params.saturation != 0 or params.vibrance != 0:
            s_norm = np.arange(256, dtype=np.float32) / 255.0
            if params.saturation != 0:
                sat_scale = max(0.0, 1.0 + float(params.saturation) / 100.0)
                s_norm = np.clip(s_norm * sat_scale, 0.0, 1.0)
            if params.vibrance != 0:
                vib = max(-1.0, min(1.0, float(params.vibrance) / 100.0))
                # Boost muted tones selectively while protecting high-saturation colors.
                s_norm = np.clip(s_norm + vib * (1.0 - s_norm) * s_norm, 0.0, 1.0)
            s_lut = np.clip(np.round(s_norm * 255.0), 0, 255).astype(np.uint8)
            hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], s_lut)
        out_u8 = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return out_u8


def apply_adjustments(
    image: np.ndarray,
    params: AdjustmentParams,
    selection: SelectionState | None = None,
) -> np.ndarray:
    """Apply basic tonal & color adjustments cleanly (with optional selection mask)."""
    validate_image(image)
    if params.is_identity():
        return image.copy()

    if image.ndim == 3 and image.shape[2] == 4:
        edited_bgr = _apply_tone_and_color(image[:, :, :3], params)
        adjusted = np.dstack([edited_bgr, image[:, :, 3].copy()])
    else:
        adjusted = _apply_tone_and_color(image, params)

    if selection is not None and selection.is_active:
        mask = build_selection_mask(selection, image.shape[0], image.shape[1])
        return composite_with_mask(image, adjusted, mask)
    return adjusted

