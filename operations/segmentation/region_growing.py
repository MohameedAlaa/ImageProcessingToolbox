# ============================================================
# PIXELLAB OPERATION: REGION GROWING SEGMENTATION (W12)
# SEARCH TAG: PX:SEGMENTATION:REGION_GROWING
# ORIGINAL SOURCE: Lecture W12 (Region Growing Segmentation)
# PURPOSE: Grow a connected region from (seed_x, seed_y) using abs(candidate - seed) <= T.
# ============================================================
"""Region Growing Segmentation (Lecture W12).

Starts from seed pixel ``(seed_x, seed_y)`` (column ``x``, row ``y``) and iteratively
admits 4-connected (default) or 8-connected neighbors satisfying the exact lecture rule:

    ``abs(int(candidate_intensity) - int(seed_intensity)) <= tolerance``
"""

from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

DEFAULT_TOLERANCE: int = 20
DEFAULT_CONNECTIVITY: str = "4"
VALID_CONNECTIVITIES: tuple[str, ...] = ("4", "8")
CRITERION_SEED: str = "seed"
CRITERION_NEIGHBOR: str = "neighbor"
VALID_CRITERIA: tuple[str, ...] = (CRITERION_SEED, CRITERION_NEIGHBOR)

# Exact 5x5 matrix from Lecture W12 pp. 1-2
LECTURE_W12_MATRIX: np.ndarray = np.array(
    [
        [250, 220, 231, 240, 190],
        [200, 80, 82, 90, 185],
        [189, 79, 87, 95, 167],
        [185, 30, 97, 100, 210],
        [179, 140, 205, 200, 200],
    ],
    dtype=np.uint8,
)


def apply_detailed(
    image: np.ndarray,
    seed_x: int | None = None,
    seed_y: int | None = None,
    tolerance: int = DEFAULT_TOLERANCE,
    connectivity: str = DEFAULT_CONNECTIVITY,
    criterion: str = CRITERION_SEED,
) -> dict[str, Any]:
    """Execute Region Growing from ``(seed_x, seed_y)`` and return mask, overlay, and stats."""
    validate_image(image)
    if connectivity not in VALID_CONNECTIVITIES:
        raise ValueError(
            f"connectivity must be one of {VALID_CONNECTIVITIES}, got {connectivity!r}."
        )
    if criterion not in VALID_CRITERIA:
        raise ValueError(
            f"criterion must be one of {VALID_CRITERIA}, got {criterion!r}."
        )
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, np.integer)):
        raise TypeError(f"tolerance must be an integer, got {type(tolerance).__name__}.")
    tol = int(tolerance)
    if not (0 <= tol <= 255):
        raise ValueError(f"tolerance must be between 0 and 255, got {tol}.")

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    rows, cols = gray_u8.shape

    sx = (cols // 2) if seed_x is None else seed_x
    sy = (rows // 2) if seed_y is None else seed_y
    if isinstance(sx, bool) or isinstance(sy, bool) or not isinstance(sx, (int, np.integer)) or not isinstance(sy, (int, np.integer)):
        raise TypeError("seed_x and seed_y must be integers.")
    sx_i, sy_i = int(sx), int(sy)
    if not (0 <= sx_i < cols) or not (0 <= sy_i < rows):
        raise ValueError(
            f"Seed ({sx_i}, {sy_i}) out of bounds for image size ({cols}x{rows})."
        )

    seed_intensity = int(gray_u8[sy_i, sx_i])
    eligible = np.abs(gray_u8.astype(np.int16) - seed_intensity) <= tol

    mask = np.zeros((rows, cols), dtype=np.uint8)
    visited = np.zeros((rows, cols), dtype=bool)
    queue: deque[tuple[int, int]] = deque([(sy_i, sx_i)])
    visited[sy_i, sx_i] = True
    mask[sy_i, sx_i] = 255

    offsets = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if connectivity == "4"
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )

    while queue:
        cr, cc = queue.popleft()
        cur_val = int(gray_u8[cr, cc])
        for dr, dc in offsets:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                similar = (
                    bool(eligible[nr, nc])
                    if criterion == CRITERION_SEED
                    else (abs(int(gray_u8[nr, nc]) - cur_val) <= tol)
                )
                if similar:
                    visited[nr, nc] = True
                    mask[nr, nc] = 255
                    queue.append((nr, nc))

    # Build visual overlay highlighting grown region + seed crosshair
    base_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    overlay = base_bgr.copy()
    region_bool = mask > 0
    overlay[region_bool] = (
        0.55 * overlay[region_bool].astype(np.float32) + 0.45 * np.array([255, 165, 60], dtype=np.float32)
    ).astype(np.uint8)
    cv2.drawMarker(
        overlay,
        (sx_i, sy_i),
        (60, 80, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=max(6, min(rows, cols) // 20),
        thickness=1,
    )

    region_size = int(np.count_nonzero(mask))
    total = int(mask.size)
    return {
        "output_image": mask,
        "overlay_image": overlay,
        "seed_x": sx_i,
        "seed_y": sy_i,
        "seed_intensity": seed_intensity,
        "tolerance": tol,
        "connectivity": connectivity,
        "region_size": region_size,
        "total_pixels": total,
        "region_ratio": float(region_size / total) if total > 0 else 0.0,
    }


def apply(
    image: np.ndarray,
    seed_x: int | None = None,
    seed_y: int | None = None,
    tolerance: int = DEFAULT_TOLERANCE,
    connectivity: str = DEFAULT_CONNECTIVITY,
) -> np.ndarray:
    """Apply Region Growing and return the binary ``uint8`` region mask."""
    return apply_detailed(
        image,
        seed_x=seed_x,
        seed_y=seed_y,
        tolerance=tolerance,
        connectivity=connectivity,
    )["output_image"]
