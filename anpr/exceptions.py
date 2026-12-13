# ============================================================
# PIXELLAB ANPR: DOMAIN EXCEPTIONS
# SEARCH TAG: PX:ANPR:EXCEPTIONS
# PURPOSE: Typed domain exceptions for input validation, model loading, and inference.
# ============================================================
"""Domain-specific exception hierarchy for PixelLab Arabic License Plate Recognition."""

from __future__ import annotations


class ANPRError(Exception):
    """Base exception raised by the Arabic Plate Recognition subsystem."""


class InvalidImageError(ANPRError):
    """Raised when an input image path or array fails validation checks."""


class ModelNotFoundError(ANPRError):
    """Raised when required local ONNX model files are missing."""


class ModelIntegrityError(ANPRError):
    """Raised when a model file fails SHA-256 verification."""


class ModelLoadError(ANPRError):
    """Raised when ONNX Runtime fails to initialize a model session."""


class InferenceError(ANPRError):
    """Raised when plate detection or OCR inference encounters a runtime failure."""
