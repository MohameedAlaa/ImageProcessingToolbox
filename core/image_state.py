# ============================================================
# PIXELLAB CORE: REACTIVE IMAGE STATE
# SEARCH TAG: PX:CORE:IMAGE_STATE
# PURPOSE: Hold an immutable copy of the source image, manage RGB/Grayscale mode & Auto Run state.
# ============================================================
"""Shared reactive image state holding an immutable source copy and active RGB/Grayscale view."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal

from core.sample_images import create_grayscale_test_image, create_rgb_test_image
from core.validation import ensure_grayscale, validate_image


class ImageState(QObject):
    """Stores the active image, source copy, revision token, and shared Auto Run state.

    Purpose:
        Central single source of truth shared across Dashboard and all 25 tool pages.
        Defensive ``.copy()`` calls on ``set_image`` and ``get_image`` guarantee no
        algorithm or widget can ever mutate the original image buffer. Supports
        switching non-destructively between RGB and Grayscale views for loaded images.
    """

    image_changed = Signal(object, str)
    input_mode_changed = Signal(str, str)
    auto_run_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source_image: np.ndarray | None = None
        self._active_image: np.ndarray | None = None
        self._file_path: str = ""
        self._input_mode: str = "none"
        self._source_kind: str = "none"
        self._revision: int = 0
        self._auto_run_enabled: bool = True

    def set_image(
        self,
        image: np.ndarray,
        file_path: str = "",
        source_kind: str | None = None,
    ) -> None:
        """Store a defensive copy of ``image`` and notify all subscribed UI pages."""
        validate_image(image)
        self._source_image = image.copy()
        self._active_image = self._source_image.copy()
        self._file_path = file_path
        self._input_mode = "grayscale" if image.ndim == 2 else "rgb"
        if source_kind is not None:
            self._source_kind = source_kind
        else:
            self._source_kind = "file" if file_path else "memory"
        self._revision += 1

        self.image_changed.emit(self._active_image.copy(), self._file_path)
        self.input_mode_changed.emit(self._input_mode, self._source_kind)

    def load_rgb_sample(self) -> None:
        """Load the deterministic 480x640 RGB (BGR) image (primarily for test fixtures)."""
        self.set_image(
            create_rgb_test_image(),
            file_path="sample_rgb_test.png",
            source_kind="sample_rgb",
        )

    def load_grayscale_sample(self) -> None:
        """Load the deterministic 480x640 2D Grayscale image (primarily for test fixtures)."""
        self.set_image(
            create_grayscale_test_image(),
            file_path="sample_grayscale_test.png",
            source_kind="sample_grayscale",
        )

    def set_input_mode(self, mode: str) -> bool:
        """Switch active input view between ``'rgb'`` and ``'grayscale'`` non-destructively.

        Returns:
            ``True`` when the switch succeeded; ``False`` when no image is loaded or
            when ``'rgb'`` is requested while a native 1-channel grayscale file is active
            (never fakes RGB channels from grayscale).
        """
        if mode not in ("rgb", "grayscale"):
            raise ValueError(f"Input mode must be 'rgb' or 'grayscale', got {mode!r}.")

        if self._source_image is None:
            return False

        if mode == "grayscale":
            if self._input_mode == "grayscale" and self._active_image is not None:
                return True
            self._active_image = ensure_grayscale(self._source_image)
            self._input_mode = "grayscale"
            self._revision += 1
            self.image_changed.emit(self._active_image.copy(), self._file_path)
            self.input_mode_changed.emit(self._input_mode, self._source_kind)
            return True

        # mode == "rgb"
        if self._source_image.ndim == 3:
            if self._input_mode == "rgb" and self._active_image is not None:
                return True
            self._active_image = self._source_image.copy()
            self._input_mode = "rgb"
            self._revision += 1
            self.image_changed.emit(self._active_image.copy(), self._file_path)
            self.input_mode_changed.emit(self._input_mode, self._source_kind)
            return True

        # Native 2D grayscale image cannot fabricate RGB channels.
        return False

    @property
    def revision(self) -> int:
        """Monotonic counter incremented whenever source image or input mode changes."""
        return self._revision

    @property
    def auto_run_enabled(self) -> bool:
        """Return ``True`` when automatic operation execution is enabled across tool pages."""
        return self._auto_run_enabled

    def set_auto_run_enabled(self, enabled: bool) -> None:
        """Enable or disable shared automatic execution across all tool pages."""
        target = bool(enabled)
        if target == self._auto_run_enabled:
            return
        self._auto_run_enabled = target
        self.auto_run_changed.emit(target)

    def get_image(self) -> np.ndarray | None:
        """Return a fresh copy of the active image so callers cannot mutate state."""
        if self._active_image is None:
            return None
        return self._active_image.copy()

    def get_source_image(self) -> np.ndarray | None:
        """Return a fresh copy of the untouched original source image if loaded."""
        if self._source_image is None:
            return None
        return self._source_image.copy()

    def has_image(self) -> bool:
        """Return ``True`` when a valid image is currently loaded."""
        return self._active_image is not None

    @property
    def file_path(self) -> str:
        """Path of the currently loaded image (empty string if loaded from memory)."""
        return self._file_path

    @property
    def input_mode(self) -> str:
        """Active input representation: ``'rgb'``, ``'grayscale'``, or ``'none'``."""
        return self._input_mode

    @property
    def source_kind(self) -> str:
        """Origin of current source: ``'file'``, ``'sample_rgb'``, ``'sample_grayscale'``, ``'memory'``, or ``'none'``."""
        return self._source_kind

    @property
    def source_is_color(self) -> bool:
        """Return ``True`` when the underlying source image has 3+ channels."""
        return self._source_image is not None and self._source_image.ndim == 3

    @property
    def is_native_grayscale(self) -> bool:
        """Return ``True`` when the underlying source image is natively 2D 1-channel."""
        return self._source_image is not None and self._source_image.ndim == 2

    def clear(self) -> None:
        """Clear the loaded image and notify listeners."""
        self._source_image = None
        self._active_image = None
        self._file_path = ""
        self._input_mode = "none"
        self._source_kind = "none"
        self._revision += 1
        self.image_changed.emit(None, "")
        self.input_mode_changed.emit("none", "none")
