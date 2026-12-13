# ============================================================
# PIXELLAB OPERATION: IMAGE SKEWING (3-POINT AFFINE)
# SEARCH TAG: PX:GEOMETRY:SKEWING
# ORIGINAL SOURCE: main (3).cpp
# PURPOSE: Solve a 3-point affine system to skew/shear the image.
# ============================================================
"""Image Skewing via 3-Point Affine Linear Solver (from ``main (3).cpp``).

Implements ``myGetAffineTransform`` by solving two 3x3 linear systems for the
affine mapping between three source and destination point correspondences:

    src: [(0, 0), (cols - 1, 0), (skew_offset, rows - 1)]
    dst: [(0, 0), (cols - 1, 0), (0, rows - 1)]

Default ``skew_offset = 30.0``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from core.validation import validate_image

DEFAULT_SKEW_OFFSET: float = 30.0


def get_default_points(
    rows: int,
    cols: int,
    skew_offset: float = DEFAULT_SKEW_OFFSET,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the default 3-point source and destination correspondences.

    Args:
        rows: Image height in pixels (must be ``>= 2``).
        cols: Image width in pixels (must be ``>= 2``).
        skew_offset: Horizontal x-coordinate of the bottom-left source point
            (default ``30.0``).

    Returns:
        Tuple ``(src_points, dst_points)``, each of shape ``(3, 2)`` ``float64``.
    """
    if rows < 2 or cols < 2:
        raise ValueError(
            f"Image must be at least 2x2 for skewing, got ({rows}, {cols})."
        )
    if isinstance(skew_offset, bool) or not isinstance(skew_offset, (int, float, np.integer, np.floating)):
        raise TypeError(f"skew_offset must be numeric, got {type(skew_offset).__name__}.")
    if not math.isfinite(float(skew_offset)):
        raise ValueError(f"skew_offset must be finite, got {skew_offset}.")

    src_points = np.array(
        [
            [0.0, 0.0],
            [cols - 1.0, 0.0],
            [float(skew_offset), rows - 1.0],
        ],
        dtype=np.float64,
    )
    dst_points = np.array(
        [
            [0.0, 0.0],
            [cols - 1.0, 0.0],
            [0.0, rows - 1.0],
        ],
        dtype=np.float64,
    )
    return src_points, dst_points


def build_affine_transform(src_points: np.ndarray, dst_points: np.ndarray) -> np.ndarray:
    """Solve for the 2x3 ``float64`` affine matrix from 3 point correspondences.

    Args:
        src_points: ``(3, 2)`` array of source ``(x, y)`` coordinates.
        dst_points: ``(3, 2)`` array of destination ``(x', y')`` coordinates.

    Returns:
        2x3 ``np.float64`` affine matrix matching ``myGetAffineTransform``.
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)

    if src.shape != (3, 2) or dst.shape != (3, 2):
        raise ValueError("src_points and dst_points must each have shape (3, 2).")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("src_points and dst_points must contain only finite coordinates.")

    # Build 3x3 homogeneous matrix A with rows [x, y, 1] and verify non-collinearity.
    matrix_a = np.column_stack([src, np.ones(3, dtype=np.float64)])
    if abs(float(np.linalg.det(matrix_a))) < 1e-9:
        raise ValueError("Source points are collinear; affine transform is singular.")

    # Solve A * px = dst_x and A * py = dst_y for the 6 affine coefficients.
    px = np.linalg.solve(matrix_a, dst[:, 0])
    py = np.linalg.solve(matrix_a, dst[:, 1])

    affine_matrix = np.vstack([px, py]).astype(np.float64)
    return affine_matrix


def apply(
    image: np.ndarray,
    skew_offset: float = DEFAULT_SKEW_OFFSET,
    src_points: np.ndarray | None = None,
    dst_points: np.ndarray | None = None,
) -> np.ndarray:
    """Skew ``image`` using a 3-point affine transformation.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA image array.
        skew_offset: Horizontal source offset for bottom-left corner (default ``30.0``).
        src_points: Optional custom ``(3, 2)`` source points.
        dst_points: Optional custom ``(3, 2)`` destination points.

    Returns:
        Skewed image with original dimensions.
    """
    # STEP 1: Validate input image and extract height/width.
    validate_image(image)
    rows, cols = image.shape[:2]

    # STEP 2: Resolve default or caller-supplied 3-point correspondences.
    if src_points is None or dst_points is None:
        default_src, default_dst = get_default_points(
            rows=rows, cols=cols, skew_offset=skew_offset
        )
        src_pts = default_src if src_points is None else src_points
        dst_pts = default_dst if dst_points is None else dst_points
    else:
        src_pts = src_points
        dst_pts = dst_points

    # STEP 3: Solve the linear system for the 2x3 affine matrix.
    matrix = build_affine_transform(src_pts, dst_pts)

    # STEP 4: Warp the image using the solved affine matrix.
    return cv2.warpAffine(image, matrix, (cols, rows))
