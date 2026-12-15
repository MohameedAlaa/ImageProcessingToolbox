# ============================================================
# PIXELLAB OPERATION: ITERATIVE GLOBAL THRESHOLDING (W12)
# SEARCH TAG: PX:SEGMENTATION:ITERATIVE_THRESHOLDING
# ORIGINAL SOURCE: Lecture W12 (Basic Global Iterative Thresholding)
# PURPOSE: Automatically converge on optimal global threshold T via G1/G2 group means.
# ============================================================
"""Iterative Global Thresholding (Lecture W12).

Algorithm:
    1. Select an initial estimate ``T`` (default: mean grayscale intensity).
    2. Partition pixels into ``G1 = {I > T}`` and ``G2 = {I <= T}``.
    3. Compute group means ``m1 = mean(G1)`` and ``m2 = mean(G2)``.
       (Safely halts if either group is empty, e.g. on a constant image.)
    4. Update ``T_new = 0.5 * (m1 + m2)``.
    5. Repeat until ``|T_new - T| <= delta_t`` or ``max_iterations`` reached.
    6. Output binary mask ``255 if I > T_final else 0``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.validation import ensure_grayscale, validate_image

DEFAULT_DELTA_T: float = 0.5
DEFAULT_MAX_ITERATIONS: int = 100


def apply_detailed(
    image: np.ndarray,
    initial_threshold: float | None = None,
    delta_t: float = DEFAULT_DELTA_T,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> dict[str, Any]:
    """Run Iterative Global Thresholding and return binary mask, final T, and iteration log."""
    validate_image(image)
    if isinstance(delta_t, bool) or not isinstance(delta_t, (int, float, np.integer, np.floating)):
        raise TypeError(f"delta_t must be numeric, got {type(delta_t).__name__}.")
    dt = float(delta_t)
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"delta_t must be finite and >= 0, got {delta_t!r}.")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)):
        raise TypeError("max_iterations must be an integer.")
    max_iter = int(max_iterations)
    if max_iter < 1 or max_iter > 1000:
        raise ValueError(f"max_iterations must be in [1, 1000], got {max_iter}.")

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    gray_f = gray_u8.astype(np.float64)

    if initial_threshold is None:
        t_cur = float(np.mean(gray_f))
    else:
        if isinstance(initial_threshold, bool) or not isinstance(
            initial_threshold, (int, float, np.integer, np.floating)
        ):
            raise TypeError("initial_threshold must be numeric or None.")
        t_cur = float(initial_threshold)
        if not math.isfinite(t_cur) or not (0.0 <= t_cur <= 255.0):
            raise ValueError(
                f"initial_threshold must be within [0, 255], got {initial_threshold!r}."
            )

    t_init = t_cur
    history: list[dict[str, float | int]] = []
    converged = False
    stop_reason = "max_iterations"

    for step in range(1, max_iter + 1):
        g1_mask = gray_f > t_cur
        g1_count = int(np.count_nonzero(g1_mask))
        g2_count = int(gray_f.size - g1_count)

        if g1_count == 0 or g2_count == 0:
            converged = True
            stop_reason = "empty_group"
            history.append(
                {
                    "iteration": step,
                    "threshold": t_cur,
                    "m1": float(np.mean(gray_f[g1_mask])) if g1_count > 0 else float("nan"),
                    "m2": float(np.mean(gray_f[~g1_mask])) if g2_count > 0 else float("nan"),
                    "new_threshold": t_cur,
                    "delta": 0.0,
                    "g1_count": g1_count,
                    "g2_count": g2_count,
                }
            )
            break

        m1 = float(np.mean(gray_f[g1_mask]))
        m2 = float(np.mean(gray_f[~g1_mask]))
        t_new = 0.5 * (m1 + m2)
        diff = abs(t_new - t_cur)

        history.append(
            {
                "iteration": step,
                "threshold": t_cur,
                "m1": m1,
                "m2": m2,
                "new_threshold": t_new,
                "delta": diff,
                "g1_count": g1_count,
                "g2_count": g2_count,
            }
        )
        t_cur = t_new
        if diff <= dt:
            converged = True
            stop_reason = "converged"
            break

    binary = np.where(gray_f > t_cur, 255, 0).astype(np.uint8)
    fg = int(np.count_nonzero(binary))
    total = int(binary.size)
    return {
        "output_image": binary,
        "initial_threshold": t_init,
        "final_threshold": t_cur,
        "delta_t": dt,
        "iterations": len(history),
        "converged": converged,
        "stop_reason": stop_reason,
        "history": history,
        "foreground_pixels": fg,
        "background_pixels": total - fg,
        "total_pixels": total,
        "foreground_ratio": float(fg / total) if total > 0 else 0.0,
    }


def apply(
    image: np.ndarray,
    initial_threshold: float | None = None,
    delta_t: float = DEFAULT_DELTA_T,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> np.ndarray:
    """Apply Iterative Global Thresholding and return the binary ``uint8`` mask."""
    return apply_detailed(
        image,
        initial_threshold=initial_threshold,
        delta_t=delta_t,
        max_iterations=max_iterations,
    )["output_image"]
