# ============================================================
# PIXELLAB EDITOR STUDIO: SELECTION & MASK COMPOSITING
# SEARCH TAG: PX:EDITOR:SELECTION
# PURPOSE: Manage image-coordinate rectangular/elliptical selections,
#          feathering, inversion, and non-destructive mask compositing.
# ============================================================
"""Selection geometry, feathered mask generation, and region compositing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

SelectionShape = Literal["none", "rect", "ellipse"]
MAX_FEATHER_RADIUS: int = 40


@dataclass(frozen=True)
class SelectionState:
    """Immutable selection specification in image pixel coordinates."""

    shape: SelectionShape = "none"
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    inverted: bool = False
    feather_radius: int = 0

    @property
    def is_active(self) -> bool:
        """Return ``True`` when a non-empty rectangular or elliptical selection exists."""
        return self.shape != "none" and self.width > 0 and self.height > 0

    def to_rect(self) -> tuple[int, int, int, int]:
        """Return ``(x, y, width, height)`` in image coordinates."""
        return (int(self.x), int(self.y), int(self.width), int(self.height))


def clamp_selection(sel: SelectionState, img_w: int, img_h: int) -> SelectionState:
    """Clamp selection bounds and feather radius cleanly inside ``(img_w, img_h)``."""
    feather = max(0, min(int(sel.feather_radius), MAX_FEATHER_RADIUS))
    if sel.shape == "none" or img_w <= 0 or img_h <= 0:
        return SelectionState(shape="none", inverted=bool(sel.inverted), feather_radius=feather)

    x0 = max(0, min(int(sel.x), img_w - 1))
    y0 = max(0, min(int(sel.y), img_h - 1))
    x1 = max(x0, min(int(sel.x) + int(sel.width), img_w))
    y1 = max(y0, min(int(sel.y) + int(sel.height), img_h))
    w = x1 - x0
    h = y1 - y0
    if w <= 0 or h <= 0:
        return SelectionState(shape="none", inverted=bool(sel.inverted), feather_radius=feather)

    return SelectionState(
        shape=sel.shape,
        x=x0,
        y=y0,
        width=w,
        height=h,
        inverted=bool(sel.inverted),
        feather_radius=feather,
    )


def build_selection_mask(sel: SelectionState, img_h: int, img_w: int) -> np.ndarray:
    """Build a ``float32`` alpha mask in ``[0.0, 1.0]`` with shape ``(img_h, img_w)``."""
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_h}, {img_w}).")

    clamped = clamp_selection(sel, img_w=img_w, img_h=img_h)
    if not clamped.is_active:
        return np.ones((img_h, img_w), dtype=np.float32)

    mask = np.zeros((img_h, img_w), dtype=np.float32)
    x, y, w, h = clamped.to_rect()

    if clamped.shape == "rect":
        mask[y : y + h, x : x + w] = 1.0
    else:
        # Vectorized normalized ellipse interior so mask fits (x, y, w, h) accurately.
        yy = np.arange(y, y + h, dtype=np.float32)[:, None]
        xx = np.arange(x, x + w, dtype=np.float32)[None, :]
        cx = x + (w - 1) / 2.0
        cy = y + (h - 1) / 2.0
        rx = max(0.5, w / 2.0)
        ry = max(0.5, h / 2.0)
        inside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        mask[y : y + h, x : x + w] = inside.astype(np.float32)

    if clamped.inverted:
        mask = 1.0 - mask

    if clamped.feather_radius > 0:
        ksize = 2 * int(clamped.feather_radius) + 1
        mask = cv2.GaussianBlur(
            mask,
            (ksize, ksize),
            sigmaX=0.0,
            borderType=cv2.BORDER_REPLICATE,
        )

    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def composite_with_mask(
    original: np.ndarray,
    processed: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Blend ``processed`` over ``original`` using 2D float mask ``[0, 1]`` without mutating inputs."""
    validate_image(original)
    validate_image(processed)

    if original.shape[:2] != processed.shape[:2]:
        raise ValueError(
            "Selected-region compositing requires matching output dimensions: "
            f"original {original.shape[:2]} vs processed {processed.shape[:2]}."
        )
    if mask.shape != original.shape[:2]:
        raise ValueError(
            f"Selection mask shape {mask.shape} must match image spatial shape {original.shape[:2]}."
        )

    orig_u8 = (
        original
        if original.dtype == np.uint8
        else np.clip(original, 0, 255).astype(np.uint8)
    )
    proc_u8 = (
        processed
        if processed.dtype == np.uint8
        else np.clip(processed, 0, 255).astype(np.uint8)
    )

    is_binary = not np.any((mask > 0.0) & (mask < 1.0))

    # Fast exact binary copy path when unfeathered (avoids full-frame float32 allocations).
    if is_binary:
        fg = mask >= 0.5
        if orig_u8.ndim == 2:
            proc_2d = proc_u8 if proc_u8.ndim == 2 else ensure_grayscale(proc_u8)
            out = orig_u8.copy()
            out[fg] = proc_2d[fg]
            return out
        orig_ch = orig_u8.shape[2]
        out = orig_u8.copy()
        if orig_ch == 4:
            if proc_u8.ndim == 2:
                proc_bgr = cv2.cvtColor(proc_u8, cv2.COLOR_GRAY2BGR)
                out_bgr = out[:, :, :3]
                out_bgr[fg] = proc_bgr[fg]
            elif proc_u8.shape[2] == 4:
                out[fg] = proc_u8[fg]
            else:
                out_bgr = out[:, :, :3]
                out_bgr[fg] = proc_u8[:, :, :3][fg]
            return out
        proc_bgr = cv2.cvtColor(proc_u8, cv2.COLOR_GRAY2BGR) if proc_u8.ndim == 2 else proc_u8[:, :, :3]
        out[fg] = proc_bgr[fg]
        return out

    alpha = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)

    # Preserve original channel format cleanly across Grayscale, BGR, and BGRA.
    if orig_u8.ndim == 2:
        proc_2d = proc_u8 if proc_u8.ndim == 2 else ensure_grayscale(proc_u8)
        blended = orig_u8.astype(np.float32) * (1.0 - alpha) + proc_2d.astype(np.float32) * alpha
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)

    orig_ch = orig_u8.shape[2]
    if orig_ch == 4:
        orig_bgr = orig_u8[:, :, :3].astype(np.float32)
        orig_a = orig_u8[:, :, 3]
        if proc_u8.ndim == 2:
            proc_bgr = cv2.cvtColor(proc_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
            out_a = orig_a.copy()
        elif proc_u8.shape[2] == 4:
            proc_bgr = proc_u8[:, :, :3].astype(np.float32)
            out_a = np.clip(
                np.round(
                    orig_a.astype(np.float32) * (1.0 - alpha)
                    + proc_u8[:, :, 3].astype(np.float32) * alpha
                ),
                0,
                255,
            ).astype(np.uint8)
        else:
            proc_bgr = proc_u8[:, :, :3].astype(np.float32)
            out_a = orig_a.copy()

        alpha_3 = alpha[:, :, None]
        blended_bgr = np.clip(
            np.round(orig_bgr * (1.0 - alpha_3) + proc_bgr * alpha_3), 0, 255
        ).astype(np.uint8)
        return np.dstack([blended_bgr, out_a])

    # 3-channel BGR original
    if proc_u8.ndim == 2:
        proc_bgr = cv2.cvtColor(proc_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    else:
        proc_bgr = proc_u8[:, :, :3].astype(np.float32)

    alpha_3 = alpha[:, :, None]
    blended_3 = orig_u8.astype(np.float32) * (1.0 - alpha_3) + proc_bgr * alpha_3
    return np.clip(np.round(blended_3), 0, 255).astype(np.uint8)

