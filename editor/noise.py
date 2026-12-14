# ============================================================
# PIXELLAB EDITOR STUDIO: DEDICATED NOISE GENERATION ENGINE
# SEARCH TAG: PX:EDITOR:NOISE
# PURPOSE: Vectorized, non-destructive Gaussian, Salt & Pepper, Uniform, and
#          Speckle noise synthesis with selection masking and alpha preservation.
# ============================================================
"""Dedicated mathematical noise synthesis for PixelLab Editor Studio."""

from __future__ import annotations

from dataclasses import dataclass
import math
import secrets
from typing import Literal

import numpy as np

from core.validation import validate_image
from editor.selection import SelectionState, build_selection_mask, composite_with_mask

NoiseType = Literal["gaussian", "salt_pepper", "uniform", "speckle"]

NOISE_TYPES: tuple[NoiseType, ...] = ("gaussian", "salt_pepper", "uniform", "speckle")

NOISE_MODEL_SPECS: dict[NoiseType, dict[str, str]] = {
    "gaussian": {
        "title": "Gaussian Noise",
        "formula": "I_out(x, y) = I(x, y) + N(mu, sigma^2)",
        "summary": "Additive zero- or shifted-mean normal sensor/thermal grain.",
        "units": "Mean (mu) & Std Dev (sigma) in image intensity units",
    },
    "salt_pepper": {
        "title": "Salt & Pepper Noise",
        "formula": "P(salt) = d * r_salt,  P(pepper) = d * (1 - r_salt)",
        "summary": "Impulse pixel replacement to min/max intensity consistently per pixel.",
        "units": "Density (d) and Salt Ratio (r_salt) in [0.00, 1.00]",
    },
    "uniform": {
        "title": "Uniform Noise",
        "formula": "I_out(x, y) = I(x, y) + U(a, b),  a <= b",
        "summary": "Additive rectangularly distributed quantization/dither noise on [a, b].",
        "units": "Min (a) & Max (b) amplitude in image intensity units",
    },
    "speckle": {
        "title": "Speckle Noise",
        "formula": "I_out(x, y) = I(x, y) + I(x, y) * N(0, sigma^2)",
        "summary": "Signal-dependent multiplicative granular noise.",
        "units": "Std Dev (sigma) in dimensionless multiplicative units",
    },
}


@dataclass(frozen=True)
class NoiseParams:
    """Immutable configuration parameters across all four Editor noise models."""

    noise_type: NoiseType = "gaussian"
    mean: float = 0.0
    sigma: float = 20.0
    density: float = 0.05
    salt_ratio: float = 0.50
    low: float = -25.0
    high: float = 25.0
    speckle_sigma: float = 0.20


def _check_real_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"Noise parameter '{name}' must be a real number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Noise parameter '{name}' must be finite, got {value!r}.")
    return fval


def validate_seed(seed: int | None) -> int | None:
    """Validate optional deterministic RNG seed (must be None or non-negative integer)."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"Noise seed must be a non-negative integer or None, got {type(seed).__name__}.")
    ival = int(seed)
    if ival < 0:
        raise ValueError(f"Noise seed must be non-negative, got {ival}.")
    return ival


def generate_random_seed() -> int:
    """Return a fresh OS-entropy non-negative seed without touching NumPy's global RNG."""
    return int(secrets.randbelow(2**31 - 1))


def validate_noise_params(params: NoiseParams) -> NoiseParams:
    """Validate ``NoiseParams`` bounds, ordering, and mathematical constraints."""
    if not isinstance(params, NoiseParams):
        raise TypeError(f"Expected NoiseParams, got {type(params).__name__}.")
    if params.noise_type not in NOISE_TYPES:
        raise ValueError(
            f"Unsupported noise type {params.noise_type!r}; expected one of {NOISE_TYPES}."
        )

    mean = _check_real_number(params.mean, "mean")
    sigma = _check_real_number(params.sigma, "sigma")
    density = _check_real_number(params.density, "density")
    salt_ratio = _check_real_number(params.salt_ratio, "salt_ratio")
    low = _check_real_number(params.low, "low")
    high = _check_real_number(params.high, "high")
    speckle_sigma = _check_real_number(params.speckle_sigma, "speckle_sigma")

    if params.noise_type == "gaussian":
        if sigma < 0.0:
            raise ValueError(f"Gaussian sigma must be >= 0, got {sigma}.")
    elif params.noise_type == "salt_pepper":
        if not (0.0 <= density <= 1.0):
            raise ValueError(f"Salt & Pepper density must be within [0.0, 1.0], got {density}.")
        if not (0.0 <= salt_ratio <= 1.0):
            raise ValueError(f"Salt & Pepper salt_ratio must be within [0.0, 1.0], got {salt_ratio}.")
    elif params.noise_type == "uniform":
        if low > high:
            raise ValueError(f"Uniform minimum amplitude (a={low}) must be <= maximum (b={high}).")
    elif params.noise_type == "speckle":
        if speckle_sigma < 0.0:
            raise ValueError(f"Speckle sigma must be >= 0, got {speckle_sigma}.")

    return NoiseParams(
        noise_type=params.noise_type,
        mean=mean,
        sigma=sigma,
        density=density,
        salt_ratio=salt_ratio,
        low=low,
        high=high,
        speckle_sigma=speckle_sigma,
    )


def _resolve_intensity_bounds(
    image: np.ndarray,
    float_range: tuple[float, float] | None,
) -> tuple[float, float]:
    if image.dtype == np.uint8:
        return (0.0, 255.0)
    if image.dtype == np.uint16:
        return (0.0, 65535.0)
    if float_range is not None:
        if len(float_range) != 2:
            raise ValueError("float_range must be a (min_val, max_val) 2-tuple.")
        lo = _check_real_number(float_range[0], "float_range[0]")
        hi = _check_real_number(float_range[1], "float_range[1]")
        if lo >= hi:
            raise ValueError(f"float_range requires min < max, got ({lo}, {hi}).")
        return (lo, hi)

    min_v = float(np.min(image))
    max_v = float(np.max(image))
    if min_v >= 0.0 and max_v <= 1.0:
        return (0.0, 1.0)
    if min_v >= 0.0 and max_v <= 255.0:
        return (0.0, 255.0)
    return (min(0.0, min_v), max(1.0, max_v))


def apply_noise(
    image: np.ndarray,
    params: NoiseParams,
    *,
    selection: SelectionState | None = None,
    seed: int | None = None,
    float_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Apply vectorized noise cleanly while preserving shape, dtype, alpha, and immutability.

    Supports ``uint8``, ``uint16``, ``float32``, and ``float64`` across 2D grayscale,
    3-channel BGR, and 4-channel BGRA (leaving the alpha channel untouched).
    Uses a local ``numpy.random.default_rng(seed)`` without mutating NumPy's global RNG.
    """
    validate_image(image)
    validated = validate_noise_params(params)
    clean_seed = validate_seed(seed)

    has_alpha = image.ndim == 3 and image.shape[2] == 4
    color_src = np.ascontiguousarray(image[:, :, :3] if has_alpha else image)
    alpha_src = np.ascontiguousarray(image[:, :, 3]) if has_alpha else None
    lo, hi = _resolve_intensity_bounds(color_src, float_range)

    data = color_src.astype(np.float64, copy=True)
    rng = np.random.default_rng(clean_seed)
    h, w = color_src.shape[:2]

    if validated.noise_type == "gaussian":
        if validated.sigma == 0.0:
            noisy_f = data + validated.mean
        else:
            noisy_f = data + rng.normal(validated.mean, validated.sigma, size=data.shape)
    elif validated.noise_type == "salt_pepper":
        noisy_f = data.copy()
        if validated.density > 0.0:
            # Sample one 2D spatial draw per pixel so color channels stay aligned (no color confetti).
            u = rng.random((h, w))
            salt_thresh = validated.density * validated.salt_ratio
            salt_mask = u < salt_thresh
            pepper_mask = (u >= salt_thresh) & (u < validated.density)
            if noisy_f.ndim == 2:
                noisy_f[salt_mask] = hi
                noisy_f[pepper_mask] = lo
            else:
                noisy_f[salt_mask, :] = hi
                noisy_f[pepper_mask, :] = lo
    elif validated.noise_type == "uniform":
        if validated.low == validated.high:
            noisy_f = data + validated.low
        else:
            noisy_f = data + rng.uniform(validated.low, validated.high, size=data.shape)
    else:  # "speckle"
        if validated.speckle_sigma == 0.0:
            noisy_f = data.copy()
        else:
            noisy_f = data + data * rng.normal(0.0, validated.speckle_sigma, size=data.shape)

    if np.issubdtype(image.dtype, np.integer):
        noisy_core = np.clip(np.rint(noisy_f), lo, hi).astype(image.dtype)
    else:
        noisy_core = np.clip(noisy_f, lo, hi).astype(image.dtype)

    if has_alpha and alpha_src is not None:
        noisy_full = np.dstack([noisy_core, alpha_src.copy()])
    else:
        noisy_full = noisy_core

    if selection is None or not selection.is_active:
        return noisy_full

    mask = build_selection_mask(selection, h, w)
    if image.dtype == np.uint8:
        out = composite_with_mask(np.ascontiguousarray(image), noisy_full, mask)
        if has_alpha and alpha_src is not None:
            out[:, :, 3] = alpha_src.copy()
        return out

    # Preserve full precision for uint16 / float32 / float64 under active selection masks.
    alpha_mask = mask[:, :, None] if color_src.ndim == 3 else mask
    blended = data * (1.0 - alpha_mask) + noisy_core.astype(np.float64) * alpha_mask
    if np.issubdtype(image.dtype, np.integer):
        blended_core = np.clip(np.rint(blended), lo, hi).astype(image.dtype)
    else:
        blended_core = np.clip(blended, lo, hi).astype(image.dtype)

    if has_alpha and alpha_src is not None:
        return np.dstack([blended_core, alpha_src.copy()])
    return blended_core
