# ============================================================
# PIXELLAB ANPR: STAGE 1 — IMAGE INPUT VALIDATION
# SEARCH TAG: PX:ANPR:INPUT
# PURPOSE: Load local images via PixelLab core I/O and validate size, format, and dimensions.
# ============================================================
"""Stage 1 image loading and strict validation for ANPR."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from anpr.exceptions import InvalidImageError
from anpr.models import ImageMetadata
from core.image_io import SUPPORTED_EXTENSIONS, load_image
from core.validation import validate_image

DEFAULT_MAX_FILE_BYTES: int = 50 * 1024 * 1024
DEFAULT_MIN_DIM: int = 16
DEFAULT_MAX_DIM: int = 12000
DEFAULT_MAX_PIXELS: int = 64_000_000


def load_and_validate_image(
    image_or_path: str | Path | np.ndarray,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    min_dim: int = DEFAULT_MIN_DIM,
    max_dim: int = DEFAULT_MAX_DIM,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[np.ndarray, ImageMetadata]:
    """Load an image path or validate an in-memory array without mutating the source.

    Returns:
        ``(bgr_or_gray_copy, ImageMetadata)`` ready for downstream detection/OCR stages.
    """
    source_path = "<in-memory>"
    file_size_bytes: int | None = None

    if isinstance(image_or_path, (str, Path)):
        file_path = Path(image_or_path)
        source_path = str(file_path)
        if not file_path.is_file():
            raise InvalidImageError(f"Image file not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported image extension '{suffix or '<none>'}'. "
                f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
            )

        file_size_bytes = file_path.stat().st_size
        if file_size_bytes <= 0:
            raise InvalidImageError(f"Image file is empty (0 bytes): {file_path}")
        if file_size_bytes > max_file_bytes:
            raise InvalidImageError(
                f"Image file exceeds maximum allowed size "
                f"({file_size_bytes / (1024 * 1024):.1f} MB > {max_file_bytes / (1024 * 1024):.1f} MB)."
            )

        try:
            loaded = load_image(file_path, preserve_alpha=False)
        except Exception as exc:  # noqa: BLE001
            raise InvalidImageError(f"Failed to decode image '{file_path.name}': {exc}") from exc
    elif isinstance(image_or_path, np.ndarray):
        try:
            loaded = validate_image(image_or_path)
        except Exception as exc:  # noqa: BLE001
            raise InvalidImageError(str(exc)) from exc
    else:
        raise InvalidImageError(
            f"Expected a file path or numpy.ndarray image, got {type(image_or_path).__name__}."
        )

    height, width = loaded.shape[:2]
    if width < min_dim or height < min_dim:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) are below minimum {min_dim}x{min_dim} px."
        )
    if width > max_dim or height > max_dim:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) exceed maximum {max_dim}x{max_dim} px."
        )
    if width * height > max_pixels:
        raise InvalidImageError(
            f"Image pixel count ({width * height:,}) exceeds limit ({max_pixels:,} px)."
        )

    # Preserve original array immutability and drop alpha channel if present in memory.
    if loaded.ndim == 3 and loaded.shape[2] == 4:
        working = loaded[:, :, :3].copy()
    else:
        working = loaded.copy()

    if working.dtype == np.uint16:
        working = (working / 256).astype(np.uint8)
    elif working.dtype != np.uint8:
        working = np.clip(working, 0, 255).astype(np.uint8)

    channels = 1 if working.ndim == 2 else working.shape[2]
    meta = ImageMetadata(
        source_path=source_path,
        width=width,
        height=height,
        channels=channels,
        dtype=str(working.dtype),
        file_size_bytes=file_size_bytes,
    )
    return working, meta
