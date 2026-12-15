# ============================================================
# PIXELLAB OPERATION: IDEAL CIRCULAR LOW-PASS FILTER (DFT)
# SEARCH TAG: PX:FREQUENCY_DOMAIN:IDEAL_LOWPASS
# ORIGINAL SOURCE: ideal_low_pass_dft.cpp
# PURPOSE: Compute cached forward DFT once and apply Ideal Low-Pass Mask D(u,v) < D0 (color-preserving YCrCb or Grayscale).
# ============================================================
"""Frequency-domain Ideal Circular Low-Pass Filter using OpenCV DFT (from ``ideal_low_pass_dft.cpp``).

Supports:
- **Grayscale Mode (2D input or ``preserve_color=False``)**: Reproduces the exact
  academic C++ grayscale DFT pipeline (``[0, 1]`` IDFT min-max normalization + crop).
- **Color-Preserving Luminance Mode (3/4-ch BGR/BGRA with ``preserve_color=True``, default)**:
  Converts BGR to ``YCrCb``, caches ``Cr``/``Cb`` (and optional alpha) read-only inside
  ``DFTContext``, transforms and low-pass filters only the ``Y`` luminance channel,
  clamps IDFT luminance to ``[0, 1]``, merges ``(Y_filtered, Cr, Cb)``, and converts back
  to BGR (reattaching untouched alpha when 4-channel BGRA).

Magnitude spectra and frequency masks always remain single-channel grayscale representations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

DEFAULT_CUTOFF_RADIUS: int = 30


@dataclass(frozen=True)
class DFTContext:
    """Immutable cached forward DFT state for interactive radius filtering."""

    original_rows: int
    original_cols: int
    padded_rows: int
    padded_cols: int
    max_radius: int
    default_cutoff: int
    complex_unshifted: np.ndarray
    shifted_real: np.ndarray
    shifted_imag: np.ndarray
    spectrum_before_f32: np.ndarray
    spectrum_centered_f32: np.ndarray
    spectrum_before_u8: np.ndarray
    spectrum_centered_u8: np.ndarray
    color_mode: str = "grayscale"
    cr_channel: np.ndarray | None = None
    cb_channel: np.ndarray | None = None
    alpha_channel: np.ndarray | None = None
    padded_input_u8: np.ndarray | None = None


@dataclass(frozen=True)
class IdealLowPassResult:
    """Output bundle containing spatial IDFT image and frequency-domain visualizations."""

    processed_image: np.ndarray
    spectrum_before: np.ndarray
    spectrum_centered: np.ndarray
    low_pass_mask: np.ndarray
    low_pass_mask_f32: np.ndarray
    filtered_spectrum: np.ndarray
    original_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    max_radius: int
    cutoff_radius: int
    color_mode: str = "grayscale"
    padded_input: np.ndarray | None = None


def float01_to_uint8(array: np.ndarray) -> np.ndarray:
    """Convert a floating-point ``[0, 1]`` array to displayable ``uint8`` ``[0, 255]``."""
    return np.clip(np.round(np.asarray(array, dtype=np.float32) * 255.0), 0, 255).astype(
        np.uint8
    )


def _normalize_float01(array: np.ndarray) -> np.ndarray:
    """Safely normalize a float32 array to ``[0.0, 1.0]`` avoiding NaNs on flat fields."""
    arr = np.asarray(array, dtype=np.float32)
    span = float(np.max(arr) - np.min(arr))
    if not math.isfinite(span) or span <= 1e-6:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)
    return cv2.normalize(arr, None, 0.0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)


def compute_optimal_dft_shape(rows: int, cols: int) -> tuple[int, int]:
    """Compute optimal even DFT dimensions matching ``getOptimalDFTSize`` + even enforcement."""
    # STEP 3 (DFT dimension calculation): Find fast FFT sizes and bump odd dimensions by 1
    # so quadrant swapping splits the complex spectrum cleanly into four equal sub-blocks.
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({rows}, {cols}).")
    m = int(cv2.getOptimalDFTSize(int(rows)))
    n = int(cv2.getOptimalDFTSize(int(cols)))
    if m % 2 != 0:
        m += 1
    if n % 2 != 0:
        n += 1
    return m, n


def swap_quadrants(array: np.ndarray) -> np.ndarray:
    """Swap diagonals Q0<->Q3 and Q1<->Q2 without mutating the caller's array."""
    # STEP 8 / 11 (Quadrant shifting & inverse shifting): Exchange diagonal quadrants so
    # DC sits at the center before filtering and returns to (0, 0) prior to inverse DFT.
    if array.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array for swap_quadrants, got {array.ndim}D.")
    rows, cols = array.shape[:2]
    if rows % 2 != 0 or cols % 2 != 0:
        raise ValueError(
            f"Quadrant swapping requires even dimensions, got ({rows}, {cols})."
        )
    cy = rows // 2
    cx = cols // 2

    out = array.copy()
    q0 = array[:cy, :cx].copy()
    q1 = array[:cy, cx:].copy()
    q2 = array[cy:, :cx].copy()
    q3 = array[cy:, cx:].copy()

    out[:cy, :cx] = q3
    out[cy:, cx:] = q0
    out[:cy, cx:] = q2
    out[cy:, :cx] = q1
    return out


def compute_magnitude_spectrum(
    real_plane: np.ndarray,
    imag_plane: np.ndarray,
) -> np.ndarray:
    """Reproduce C++ ``DFTSHOW``: ``normalize(log(magnitude(re, im) + 1), 0, 1)``."""
    # STEP 7 (Magnitude calculation): Combine complex planes and compress dynamic range via log.
    real_f32 = np.asarray(real_plane, dtype=np.float32)
    imag_f32 = np.asarray(imag_plane, dtype=np.float32)
    mag = cv2.magnitude(real_f32, imag_f32)
    mag_log = np.log(mag + np.float32(1.0))
    return _normalize_float01(mag_log)


def build_ideal_low_pass_mask(
    rows: int,
    cols: int,
    cutoff_radius: float,
) -> np.ndarray:
    """Build circular Ideal Low-Pass mask ``H(u, v) = 1.0 if D(u, v) < D0 else 0.0``."""
    # STEP 9 (Circular mask generation): Vectorized Euclidean distance from center (rows/2, cols/2)
    # preserving strict '<' inequality from ideal_low_pass_dft.cpp.
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Mask dimensions must be positive, got ({rows}, {cols}).")
    if isinstance(cutoff_radius, bool) or not isinstance(cutoff_radius, (int, float)):
        raise ValueError("Cutoff radius D0 must be a non-negative finite number.")
    d0 = float(cutoff_radius)
    if not math.isfinite(d0) or d0 < 0.0:
        raise ValueError(f"Cutoff radius D0 must be >= 0 and finite, got {cutoff_radius!r}.")

    u = np.arange(rows, dtype=np.float32)[:, None] - np.float32(rows / 2.0)
    v = np.arange(cols, dtype=np.float32)[None, :] - np.float32(cols / 2.0)
    distance = np.sqrt(u * u + v * v)
    return (distance < np.float32(d0)).astype(np.float32)


def prepare_dft(image: np.ndarray, preserve_color: bool = True) -> DFTContext:
    """Validate image, compute optimal zero-padded forward DFT once, and cache spectra."""
    # STEP 1 (Image validation): Reject non-array, empty, invalid dtype, or invalid channel inputs.
    validate_image(image)
    if not isinstance(preserve_color, bool):
        raise TypeError(
            f"preserve_color must be a bool, got {type(preserve_color).__name__}."
        )

    # STEP 2 (Luminance / Grayscale extraction): Keep original image unmodified.
    if image.ndim == 2 or not preserve_color:
        target_channel = ensure_grayscale(image)
        color_mode = "grayscale"
        cr_ch: np.ndarray | None = None
        cb_ch: np.ndarray | None = None
        alpha_ch: np.ndarray | None = None
    else:
        if image.shape[2] == 4:
            bgr = image[:, :, :3]
            alpha_ch = image[:, :, 3].copy()
            alpha_ch.setflags(write=False)
            color_mode = "ycrcb_luminance_alpha"
        else:
            bgr = image
            alpha_ch = None
            color_mode = "ycrcb_luminance"

        bgr_u8 = (
            bgr.astype(np.uint8)
            if bgr.dtype == np.uint8
            else np.clip(bgr, 0, 255).astype(np.uint8)
        )
        ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb)
        target_channel, cr_ch, cb_ch = cv2.split(ycrcb)
        cr_ch.setflags(write=False)
        cb_ch.setflags(write=False)

    orig_rows, orig_cols = target_channel.shape[:2]

    # STEP 3 (DFT dimension calculation): Optimal even DFT size (m, n).
    m, n = compute_optimal_dft_shape(orig_rows, orig_cols)

    # STEP 4 (Zero padding): Normalize target channel to float32 [0, 1] into top-left of (m, n) zeros.
    padded = np.zeros((m, n), dtype=np.float32)
    src_float = target_channel.astype(np.float32) * np.float32(1.0 / 255.0)
    padded[:orig_rows, :orig_cols] = src_float

    # STEP 5 (Complex plane preparation): Two-channel (real=padded, imag=zeros) array.
    imag_zeros = np.zeros((m, n), dtype=np.float32)
    complex_input = cv2.merge([padded, imag_zeros])

    # STEP 6 (Forward DFT): Transform padded spatial matrix into frequency domain once.
    complex_unshifted = cv2.dft(complex_input)

    # STEP 7 (Magnitude calculation - before shifting): Visualize raw unshifted spectrum.
    raw_real, raw_imag = cv2.split(complex_unshifted)
    spec_before_f32 = compute_magnitude_spectrum(raw_real, raw_imag)

    # STEP 8 (Quadrant shifting): Center DC frequency component and compute centered spectrum.
    complex_shifted = swap_quadrants(complex_unshifted)
    shifted_real, shifted_imag = cv2.split(complex_shifted)
    spec_centered_f32 = compute_magnitude_spectrum(shifted_real, shifted_imag)

    # Lock internal cached arrays read-only so repeated D0 changes can never mutate cached DFT state.
    complex_unshifted.setflags(write=False)
    shifted_real.setflags(write=False)
    shifted_imag.setflags(write=False)

    max_radius = max(1, min(m, n) // 2)
    default_cutoff = min(DEFAULT_CUTOFF_RADIUS, max_radius)

    return DFTContext(
        original_rows=orig_rows,
        original_cols=orig_cols,
        padded_rows=m,
        padded_cols=n,
        max_radius=max_radius,
        default_cutoff=default_cutoff,
        complex_unshifted=complex_unshifted,
        shifted_real=shifted_real,
        shifted_imag=shifted_imag,
        spectrum_before_f32=spec_before_f32,
        spectrum_centered_f32=spec_centered_f32,
        spectrum_before_u8=float01_to_uint8(spec_before_f32),
        spectrum_centered_u8=float01_to_uint8(spec_centered_f32),
        color_mode=color_mode,
        cr_channel=cr_ch,
        cb_channel=cb_ch,
        alpha_channel=alpha_ch,
        padded_input_u8=float01_to_uint8(padded),
    )


def apply_ideal_low_pass(
    context: DFTContext,
    cutoff_radius: int | float = DEFAULT_CUTOFF_RADIUS,
) -> IdealLowPassResult:
    """Apply an Ideal Circular Low-Pass Filter of radius ``cutoff_radius`` to cached DFT."""
    if not isinstance(context, DFTContext):
        raise TypeError("Expected a DFTContext created by prepare_dft().")
    if isinstance(cutoff_radius, bool) or not isinstance(cutoff_radius, (int, float)):
        raise ValueError("Cutoff radius D0 must be a non-negative integer or float.")
    raw_d0 = float(cutoff_radius)
    if not math.isfinite(raw_d0) or raw_d0 < 0.0:
        raise ValueError(f"Cutoff radius D0 must be >= 0 and finite, got {cutoff_radius!r}.")

    # Clamp D0 cleanly to the valid maximum radius determined by padded dimensions (like C++ min).
    effective_d0 = min(int(round(raw_d0)), context.max_radius)

    # STEP 9 (Circular mask generation): Ideal circular low-pass mask with strict '<' check.
    mask_f32 = build_ideal_low_pass_mask(
        context.padded_rows,
        context.padded_cols,
        effective_d0,
    )

    # STEP 10 (Real and imaginary multiplication): Filter both complex planes equally.
    out_real = cv2.multiply(context.shifted_real, mask_f32)
    out_imag = cv2.multiply(context.shifted_imag, mask_f32)
    filtered_spec_f32 = compute_magnitude_spectrum(out_real, out_imag)
    filtered_complex_shifted = cv2.merge([out_real, out_imag])

    # STEP 11 (Inverse quadrant shifting): Restore original unshifted frequency quadrants.
    filtered_complex_unshifted = swap_quadrants(filtered_complex_shifted)

    # STEP 12 (Inverse DFT): Return filtered frequencies to spatial domain via scaled real IDFT.
    reconstructed = cv2.idft(
        filtered_complex_unshifted,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT,
    )

    # STEP 13 & 14 (Spatial Normalization, Cropping & Optional YCrCb Color Reconstruction):
    if context.color_mode == "grayscale":
        normalized = _normalize_float01(reconstructed)
        full_u8 = float01_to_uint8(normalized)
        processed = full_u8[: context.original_rows, : context.original_cols].copy()
    else:
        assert context.cr_channel is not None and context.cb_channel is not None
        cropped_y_f32 = reconstructed[: context.original_rows, : context.original_cols]
        # Preserve original luminance range relative to [0, 1] so D0 changes do not wash out color saturation.
        filtered_y_u8 = float01_to_uint8(np.clip(cropped_y_f32, 0.0, 1.0))
        ycrcb_out = cv2.merge([filtered_y_u8, context.cr_channel, context.cb_channel])
        bgr_out = cv2.cvtColor(ycrcb_out, cv2.COLOR_YCrCb2BGR)
        if context.color_mode == "ycrcb_luminance_alpha" and context.alpha_channel is not None:
            alpha = context.alpha_channel
            if alpha.dtype == np.uint16:
                alpha_u8 = (alpha // 256).astype(np.uint8)
            elif alpha.dtype != np.uint8:
                alpha_u8 = np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
            else:
                alpha_u8 = alpha
            processed = np.dstack([bgr_out, alpha_u8])
        else:
            processed = bgr_out

    return IdealLowPassResult(
        processed_image=processed,
        spectrum_before=context.spectrum_before_u8.copy(),
        spectrum_centered=context.spectrum_centered_u8.copy(),
        low_pass_mask=float01_to_uint8(mask_f32),
        low_pass_mask_f32=mask_f32,
        filtered_spectrum=float01_to_uint8(filtered_spec_f32),
        original_shape=(context.original_rows, context.original_cols),
        padded_shape=(context.padded_rows, context.padded_cols),
        max_radius=context.max_radius,
        cutoff_radius=effective_d0,
        color_mode=context.color_mode,
        padded_input=context.padded_input_u8.copy() if context.padded_input_u8 is not None else None,
    )


def apply(
    image: np.ndarray,
    cutoff_radius: int | float = DEFAULT_CUTOFF_RADIUS,
    preserve_color: bool = True,
) -> IdealLowPassResult:
    """Convenience one-shot entry point computing DFT and Ideal Circular Low-Pass Filter."""
    context = prepare_dft(image, preserve_color=preserve_color)
    return apply_ideal_low_pass(context, cutoff_radius=cutoff_radius)
