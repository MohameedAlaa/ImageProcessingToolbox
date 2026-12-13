# ============================================================
# PIXELLAB CORE: IMAGE I/O & QT CONVERSION
# SEARCH TAG: PX:CORE:IMAGE_IO
# PURPOSE: Load/save images with Unicode path support and convert NumPy arrays to QImage.
# ============================================================
"""Unicode-safe image loading, saving, and Qt conversion utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QImage

from core.validation import validate_image

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


MAX_FILE_BYTES: int = 150 * 1024 * 1024  # 150 MB safety cap against oversized inputs
MAX_IMAGE_PIXELS: int = 100_000_000      # 100 MP decompression-bomb guard


def load_image(path: str | Path, *, preserve_alpha: bool = False) -> np.ndarray:
    """Load an image from disk safely (supporting Unicode Windows paths).

    Args:
        path: Filesystem path to a supported image file.
        preserve_alpha: If ``True``, keep 4-channel BGRA alpha instead of stripping to BGR.

    Returns:
        Validated ``uint8`` NumPy array (2D grayscale, 3-ch BGR, or 4-ch BGRA).

    Important Details:
        Uses ``np.fromfile`` + ``cv2.imdecode`` instead of ``cv2.imread`` so
        non-ASCII Windows paths work reliably. Scales 16-bit images to ``uint8``
        and strips alpha from 4-channel BGRA images unless ``preserve_alpha=True``.
    """
    # STEP 1: Verify the target file exists on disk and fits safety size limits.
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Image file is empty: {file_path}")
    if file_size > MAX_FILE_BYTES:
        raise ValueError(
            f"Image file exceeds maximum allowed size ({MAX_FILE_BYTES // (1024 * 1024)} MB): {file_path}"
        )

    # STEP 2: Read raw bytes and decode with OpenCV while preserving original channels.
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    if raw_bytes.size == 0:
        raise ValueError(f"Image file is empty: {file_path}")

    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise ValueError(f"Unable to decode image file: {file_path}")
    if decoded.shape[0] * decoded.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image resolution ({decoded.shape[1]}x{decoded.shape[0]}) exceeds maximum "
            f"allowed pixel budget ({MAX_IMAGE_PIXELS:,} px)."
        )

    # STEP 3: Normalize bit depth to uint8 and optionally drop alpha channel.
    if decoded.dtype == np.uint16:
        decoded = (decoded / 256).astype(np.uint8)
    elif decoded.dtype != np.uint8:
        decoded = np.clip(decoded, 0, 255).astype(np.uint8)

    if decoded.ndim == 3 and decoded.shape[2] == 4 and not preserve_alpha:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR)

    return validate_image(decoded)


def save_image(image: np.ndarray, path: str | Path) -> Path:
    """Save an image array to disk safely (supporting Unicode Windows paths).

    Args:
        image: Validated 2D grayscale or 3D BGR/BGRA NumPy array.
        path: Output file path (defaults to ``.png`` if no suffix is given).

    Returns:
        Resolved ``Path`` written to disk.
    """
    # STEP 1: Validate image and normalize output extension/parent directories.
    validate_image(image)
    out_path = Path(path)
    ext = out_path.suffix.lower() if out_path.suffix else ".png"
    if not out_path.suffix:
        out_path = out_path.with_suffix(".png")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # STEP 2: Convert BGRA to BGR cleanly when writing formats without alpha support.
    to_save = image
    if to_save.ndim == 3 and to_save.shape[2] == 4 and ext in {".jpg", ".jpeg", ".bmp"}:
        to_save = cv2.cvtColor(to_save, cv2.COLOR_BGRA2BGR)

    # STEP 3: Encode in memory and write bytes directly for Unicode path safety.
    ok, encoded = cv2.imencode(ext, to_save)
    if not ok:
        raise ValueError(f"Failed to encode image with extension '{ext}'.")

    out_path.write_bytes(encoded.tobytes())
    return out_path


def numpy_to_qimage(image: np.ndarray) -> QImage:
    """Convert a 2D grayscale or 3D BGR(A) NumPy array into an owned ``QImage``.

    Args:
        image: Validated NumPy array (OpenCV BGR order for 3-channel color).

    Returns:
        Deep-copied ``QImage`` ready for ``QPixmap.fromImage`` display in Qt.

    Important Details:
        OpenCV stores color channels as BGR while Qt expects RGB, so 3-channel
        images are explicitly converted with ``cv2.COLOR_BGR2RGB`` and copied so
        Qt owns its pixel memory independently of NumPy's buffer.
    """
    # STEP 1: Validate array and ensure uint8 range for Qt display formats.
    validate_image(image)

    if image.dtype != np.uint8:
        img = np.clip(image, 0, 255).astype(np.uint8)
    else:
        img = image

    # STEP 2: Map 2D arrays to Format_Grayscale8.
    if img.ndim == 2:
        contiguous = np.ascontiguousarray(img)
        height, width = contiguous.shape
        qimg = QImage(
            contiguous.data,
            width,
            height,
            contiguous.strides[0],
            QImage.Format.Format_Grayscale8,
        )
        return qimg.copy()

    # STEP 3: Map 4-channel BGRA arrays to Format_RGBA8888.
    if img.shape[2] == 4:
        rgba = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        height, width, _ = rgba.shape
        qimg = QImage(
            rgba.data,
            width,
            height,
            rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        )
        return qimg.copy()

    # STEP 4: Convert 3-channel BGR to RGB and map to Format_RGB888.
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    height, width, _ = rgb.shape
    qimg = QImage(
        rgb.data,
        width,
        height,
        rgb.strides[0],
        QImage.Format.Format_RGB888,
    )
    return qimg.copy()
