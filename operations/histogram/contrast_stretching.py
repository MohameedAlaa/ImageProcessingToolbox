# ============================================================
# PIXELLAB OPERATION: PIECEWISE-LINEAR CONTRAST STRETCHING
# SEARCH TAG: PX:HISTOGRAM:CONTRAST_STRETCHING
# ORIGINAL SOURCE: Lecture W6 (Contrast Stretching, L=8, r1=3, r2=5, s1=2, s2=6)
# PURPOSE: Piecewise-linear intensity remapping with 3 slopes, transfer curve & histograms.
# ============================================================
"""Piecewise-Linear Contrast Stretching (Lecture W6).

Maps input intensities ``r in [0, L-1]`` to output intensities ``s in [0, L-1]``
across three linear segments defined by breakpoints ``(r1, s1)`` and ``(r2, s2)``:

    Segment 1 (0 <= r <= r1):     s = alpha * r,              alpha = s1 / r1
    Segment 2 (r1 < r <= r2):     s = beta * (r - r1) + s1,   beta  = (s2 - s1) / (r2 - r1)
    Segment 3 (r2 < r <= L - 1):  s = gamma * (r - r2) + s2,  gamma = (L - 1 - s2) / (L - 1 - r2)

Lecture W6 numerical example:
    ``L = 8, r1 = 3, r2 = 5, s1 = 2, s2 = 6``
    ``alpha = 2/3 ≈ 0.6667, beta = (6 - 2)/(5 - 3) = 2.0, gamma = (7 - 6)/(7 - 5) = 0.5``
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.validation import ensure_grayscale, validate_image
from operations.histogram import histogram_calculation

DEFAULT_LEVELS: int = 256
DEFAULT_R1: int = 70
DEFAULT_R2: int = 180
DEFAULT_S1: int = 20
DEFAULT_S2: int = 235

# Exact Lecture W6 example parameters
LECTURE_PRESET: dict[str, int] = {
    "levels": 8,
    "r1": 3,
    "r2": 5,
    "s1": 2,
    "s2": 6,
}


def validate_parameters(
    r1: int,
    r2: int,
    s1: int,
    s2: int,
    levels: int = DEFAULT_LEVELS,
) -> tuple[int, int, int, int, int]:
    """Validate piecewise-linear contrast stretching breakpoints and intensity levels ``L``."""
    for name, val in (("levels", levels), ("r1", r1), ("r2", r2), ("s1", s1), ("s2", s2)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")

    L = int(levels)
    if L < 2 or L > 256:
        raise ValueError(f"levels (L) must be between 2 and 256, got {L}.")
    max_level = L - 1

    r1_i, r2_i, s1_i, s2_i = int(r1), int(r2), int(s1), int(s2)
    if not (0 <= r1_i <= r2_i <= max_level):
        raise ValueError(
            f"Breakpoints must satisfy 0 <= r1 <= r2 <= L-1 ({max_level}), got r1={r1_i}, r2={r2_i}."
        )
    if not (0 <= s1_i <= s2_i <= max_level):
        raise ValueError(
            f"Output targets must satisfy 0 <= s1 <= s2 <= L-1 ({max_level}), got s1={s1_i}, s2={s2_i}."
        )
    return r1_i, r2_i, s1_i, s2_i, L


def compute_transfer_function(
    r1: int,
    r2: int,
    s1: int,
    s2: int,
    levels: int = DEFAULT_LEVELS,
) -> dict[str, Any]:
    """Compute the three piecewise slopes and exact transfer LUT for ``r in 0..L-1``.

    Guards all three denominators (``r1 == 0``, ``r2 == r1``, ``r2 == L - 1``)
    to prevent division by zero.
    """
    r1_i, r2_i, s1_i, s2_i, L = validate_parameters(r1, r2, s1, s2, levels)
    max_level = L - 1

    alpha = (float(s1_i) / float(r1_i)) if r1_i > 0 else 0.0
    beta = (float(s2_i - s1_i) / float(r2_i - r1_i)) if r2_i > r1_i else 0.0
    gamma = (float(max_level - s2_i) / float(max_level - r2_i)) if max_level > r2_i else 0.0

    r_vals = np.arange(L, dtype=np.float64)
    s_float = np.empty(L, dtype=np.float64)

    for idx in range(L):
        r = float(idx)
        if idx <= r1_i:
            if r1_i == 0:
                s_float[idx] = float(s1_i)
            else:
                s_float[idx] = alpha * r
        elif idx <= r2_i:
            if r2_i == r1_i:
                s_float[idx] = float(s2_i)
            else:
                s_float[idx] = beta * (r - float(r1_i)) + float(s1_i)
        else:
            if max_level == r2_i:
                s_float[idx] = float(max_level)
            else:
                s_float[idx] = gamma * (r - float(r2_i)) + float(s2_i)

    s_float = np.clip(s_float, 0.0, float(max_level))
    # Use standard half-up rounding (matches Lecture W6 p.3 where r=6 -> 6.5 -> 7)
    s_int = np.clip(np.floor(s_float + 0.5), 0, max_level).astype(np.uint8)

    return {
        "levels": L,
        "r1": r1_i,
        "r2": r2_i,
        "s1": s1_i,
        "s2": s2_i,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "r_values": r_vals,
        "s_float": s_float,
        "lut": s_int,
    }


def apply_discrete(
    values: np.ndarray,
    r1: int,
    r2: int,
    s1: int,
    s2: int,
    levels: int = DEFAULT_LEVELS,
) -> np.ndarray:
    """Apply piecewise-linear stretching directly to a discrete array with values in ``0..L-1``."""
    tf = compute_transfer_function(r1, r2, s1, s2, levels=levels)
    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= levels:
        raise ValueError(f"Discrete values must lie in [0, {levels - 1}].")
    return tf["lut"][arr.astype(np.intp)]


def apply_detailed(
    image: np.ndarray,
    r1: int = DEFAULT_R1,
    r2: int = DEFAULT_R2,
    s1: int = DEFAULT_S1,
    s2: int = DEFAULT_S2,
    levels: int = DEFAULT_LEVELS,
) -> dict[str, Any]:
    """Execute piecewise-linear contrast stretching and return output, LUT, slopes, and histograms."""
    validate_image(image)
    tf = compute_transfer_function(r1, r2, s1, s2, levels=levels)
    L = tf["levels"]
    max_level = L - 1

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    if L == 256:
        stretched = tf["lut"][gray_u8]
    else:
        # Quantize 8-bit image to L discrete levels, apply exact L-level transfer LUT,
        # and scale back to 0..255 for 8-bit display while preserving exact L-level math.
        quantized = np.clip(
            np.rint(gray_u8.astype(np.float64) * (float(max_level) / 255.0)),
            0,
            max_level,
        ).astype(np.intp)
        mapped_discrete = tf["lut"][quantized]
        stretched = np.clip(
            np.rint(mapped_discrete.astype(np.float64) * (255.0 / float(max_level))),
            0,
            255,
        ).astype(np.uint8)

    orig_hist = histogram_calculation.apply(gray_u8)["histogram"]
    out_hist = histogram_calculation.apply(stretched)["histogram"]

    return {
        "output_image": stretched,
        "gray_image": gray_u8,
        "original_histogram": orig_hist,
        "output_histogram": out_hist,
        "levels": L,
        "r1": tf["r1"],
        "r2": tf["r2"],
        "s1": tf["s1"],
        "s2": tf["s2"],
        "alpha": tf["alpha"],
        "beta": tf["beta"],
        "gamma": tf["gamma"],
        "r_values": tf["r_values"],
        "s_float": tf["s_float"],
        "lut": tf["lut"],
    }


def apply(
    image: np.ndarray,
    r1: int = DEFAULT_R1,
    r2: int = DEFAULT_R2,
    s1: int = DEFAULT_S1,
    s2: int = DEFAULT_S2,
    levels: int = DEFAULT_LEVELS,
) -> np.ndarray:
    """Apply piecewise-linear contrast stretching and return the 2D ``uint8`` result."""
    return apply_detailed(
        image,
        r1=r1,
        r2=r2,
        s1=s1,
        s2=s2,
        levels=levels,
    )["output_image"]
