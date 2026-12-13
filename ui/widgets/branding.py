# ============================================================
# PIXELLAB GUI WIDGET: OFFICIAL BRANDING ASSET LOADER
# SEARCH TAG: PX:GUI:BRANDING
# PURPOSE: Resolve and load official PixelLab logo and icon assets across source & frozen runs.
# ============================================================
"""Helpers for loading official PixelLab branding images and icons."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap

from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon


def _base_asset_dir() -> Path:
    """Return the official ``assets/branding`` folder in source or PyInstaller ``_MEIPASS``."""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent.parent))
    return root / "assets" / "branding"


def branding_asset_path(filename: str) -> Path:
    """Resolve the absolute path of a file inside ``assets/branding``."""
    return _base_asset_dir() / filename


def load_app_icon() -> QIcon:
    """Load the official multi-resolution PixelLab window/taskbar ``QIcon``."""
    ico_path = branding_asset_path("pixellab_icon.ico")
    if ico_path.is_file():
        icon = QIcon(str(ico_path))
        if not icon.isNull():
            return icon

    png_path = branding_asset_path("pixellab_icon.png")
    if png_path.is_file():
        icon = QIcon(str(png_path))
        if not icon.isNull():
            return icon

    return make_icon("logo", PALETTE["accent_primary"], 24)


def load_icon_pixmap(size: int) -> QPixmap:
    """Load the official geometric P icon pixmap scaled cleanly to ``size x size``."""
    png_path = branding_asset_path("pixellab_icon.png")
    if png_path.is_file():
        pixmap = QPixmap(str(png_path))
        if not pixmap.isNull():
            return pixmap.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    return make_icon("logo", PALETTE["accent_primary"], size).pixmap(size, size)


def load_logo_pixmap(width: int, height: int) -> QPixmap:
    """Load the full official PixelLab logo scaled cleanly within ``width x height``."""
    logo_path = branding_asset_path("pixellab_logo.png")
    if logo_path.is_file():
        pixmap = QPixmap(str(logo_path))
        if not pixmap.isNull():
            return pixmap.scaled(
                width,
                height,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    return load_icon_pixmap(min(width, height))
