# ============================================================
# PIXELLAB ANPR: STAGE 4 — CONSERVATIVE PERSPECTIVE CORRECTION
# SEARCH TAG: PX:ANPR:PERSPECTIVE
# PURPOSE: Deskew or perspective-warp tilted plates only when measurable distortion exists.
# ============================================================
"""Stage 4 conditional perspective and rotation correction for plate crops."""

from __future__ import annotations

import math

import cv2
import numpy as np

from anpr.models import PerspectiveResult


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as ``(top-left, top-right, bottom-right, bottom-left)``."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _estimate_quad_corners(gray: np.ndarray) -> np.ndarray | None:
    """Attempt to locate a clear outer plate quadrilateral covering >= 45% of crop area."""
    h, w = gray.shape[:2]
    crop_area = float(h * w)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.45 * crop_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            ordered = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
            bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
            left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
            right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
            if min(top_w, bot_w, left_h, right_h) < 10.0:
                continue
            aspect = max(top_w, bot_w) / max(1.0, max(left_h, right_h))
            if 1.1 <= aspect <= 6.0:
                return ordered
    return None


def _estimate_dominant_angle(gray: np.ndarray) -> float:
    """Estimate near-horizontal tilt angle in degrees via Hough line segments."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    min_len = max(18, gray.shape[1] // 4)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, min_len // 2),
        minLineLength=min_len,
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for row in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-3:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if abs(ang) <= 22.0:
            length = math.hypot(dx, dy)
            angles.append(ang)
            weights.append(length)

    if not angles:
        return 0.0
    # Weighted median-like mean around dominant horizontal lines
    return float(np.average(angles, weights=weights))


def correct_plate_perspective(
    crop: np.ndarray,
    *,
    min_deskew_deg: float = 1.8,
    max_deskew_deg: float = 20.0,
    min_quad_skew_deg: float = 3.5,
) -> PerspectiveResult:
    """Conditionally correct perspective or rotation without degrading already-aligned plates."""
    if crop is None or crop.size == 0:
        raise ValueError("Plate crop cannot be empty.")
    if crop.ndim == 2:
        gray = crop
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # 1. Check for strong trapezoidal/quadrilateral perspective distortion
    quad = _estimate_quad_corners(gray)
    if quad is not None:
        tl, tr, br, bl = quad
        top_angle = abs(math.degrees(math.atan2(tr[1] - tl[1], max(1.0, tr[0] - tl[0]))))
        bot_angle = abs(math.degrees(math.atan2(br[1] - bl[1], max(1.0, br[0] - bl[0]))))
        left_tilt = abs(math.degrees(math.atan2(bl[0] - tl[0], max(1.0, bl[1] - tl[1]))))
        right_tilt = abs(math.degrees(math.atan2(br[0] - tr[0], max(1.0, br[1] - tr[1]))))
        max_skew = max(top_angle, bot_angle, left_tilt, right_tilt)

        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))
        ratio_diff_w = abs(top_w - bot_w) / max(1.0, max(top_w, bot_w))
        ratio_diff_h = abs(left_h - right_h) / max(1.0, max(left_h, right_h))

        if max_skew >= min_quad_skew_deg or max(ratio_diff_w, ratio_diff_h) >= 0.08:
            target_w = int(round(max(top_w, bot_w)))
            target_h = int(round(max(left_h, right_h)))
            if target_w >= 24 and target_h >= 12:
                dst = np.array(
                    [
                        [0.0, 0.0],
                        [float(target_w - 1), 0.0],
                        [float(target_w - 1), float(target_h - 1)],
                        [0.0, float(target_h - 1)],
                    ],
                    dtype=np.float32,
                )
                matrix = cv2.getPerspectiveTransform(quad, dst)
                warped = cv2.warpPerspective(
                    crop,
                    matrix,
                    (target_w, target_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                signed_ang = math.degrees(math.atan2(tr[1] - tl[1], max(1.0, tr[0] - tl[0])))
                return PerspectiveResult(
                    corrected_image=warped,
                    applied=True,
                    method="4-point perspective warp",
                    angle_deg=round(signed_ang, 2),
                    corners=[(float(p[0]), float(p[1])) for p in quad],
                )

    # 2. Check dominant horizontal line angle for mild rotational deskew
    angle_deg = _estimate_dominant_angle(gray)
    if min_deskew_deg <= abs(angle_deg) <= max_deskew_deg:
        h, w = crop.shape[:2]
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos_v = abs(float(rot_mat[0, 0]))
        sin_v = abs(float(rot_mat[0, 1]))
        new_w = max(w, int(math.ceil(h * sin_v + w * cos_v)))
        new_h = max(h, int(math.ceil(h * cos_v + w * sin_v)))
        rot_mat[0, 2] += (new_w / 2.0) - center[0]
        rot_mat[1, 2] += (new_h / 2.0) - center[1]
        rotated = cv2.warpAffine(
            crop,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return PerspectiveResult(
            corrected_image=rotated,
            applied=True,
            method="affine deskew rotation",
            angle_deg=round(angle_deg, 2),
            corners=[],
        )

    # 3. Already aligned -> preserve crop untouched
    return PerspectiveResult(
        corrected_image=crop.copy(),
        applied=False,
        method="aligned (skipped)",
        angle_deg=round(angle_deg, 2),
        corners=[],
    )
