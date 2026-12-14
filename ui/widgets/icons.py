# ============================================================
# PIXELLAB GUI WIDGET: SVG ICON GENERATOR
# SEARCH TAG: PX:GUI:ICONS
# PURPOSE: Render crisp vector QIcons from inline SVG glyphs for toolbar and sidebar.
# ============================================================
"""Crisp programmatic vector icons rendered via Qt SVG."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SVG_PATHS: dict[str, str] = {
    "logo": (
        '<rect x="3" y="3" width="8" height="8" rx="1.5" stroke="{c}" stroke-width="2"/>'
        '<rect x="13" y="3" width="8" height="8" rx="1.5" fill="{c}" opacity="0.85"/>'
        '<rect x="3" y="13" width="8" height="8" rx="1.5" fill="{c}" opacity="0.45"/>'
        '<rect x="13" y="13" width="8" height="8" rx="1.5" stroke="{c}" stroke-width="2"/>'
    ),
    "dashboard": (
        '<rect x="3" y="3" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8"/>'
    ),
    "basics": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<circle cx="8.5" cy="9.5" r="1.5" fill="{c}"/>'
        '<path d="M5 17l4.5-4.5 3.5 3.5 2.5-2.5L19 17" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "geometry": (
        '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="8" y="8" width="8" height="8" rx="1" stroke="{c}" stroke-width="1.6"/>'
    ),
    "histogram": (
        '<path d="M4 20V12M9 20V7M14 20V10M19 20V4" stroke="{c}" stroke-width="2.1" stroke-linecap="round"/>'
    ),
    "intensity": (
        '<circle cx="12" cy="12" r="4" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "smoothing": (
        '<circle cx="12" cy="12" r="8" stroke="{c}" stroke-width="1.8"/>'
        '<circle cx="12" cy="12" r="4" stroke="{c}" stroke-width="1.5" opacity="0.7"/>'
        '<circle cx="12" cy="12" r="1.3" fill="{c}"/>'
    ),
    "morphology": (
        '<rect x="3" y="3" width="8" height="8" rx="1.2" fill="{c}" opacity="0.85"/>'
        '<rect x="13" y="13" width="8" height="8" rx="1.2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M13 7h4a2 2 0 012 2v2M11 17H7a2 2 0 01-2-2v-2" stroke="{c}" stroke-width="1.6" stroke-linecap="round"/>'
    ),
    "segmentation": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 4v16" stroke="{c}" stroke-width="1.8" stroke-dasharray="2.5 2"/>'
        '<rect x="5" y="7" width="5" height="10" rx="1" fill="{c}" opacity="0.8"/>'
    ),
    "edges": (
        '<path d="M4 19L19 4M4 11l7-7M13 20l7-7" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "upload": (
        '<path d="M12 16V4M7 9l5-5 5 5" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M4 16v3a2 2 0 002 2h12a2 2 0 002-2v-3" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    ),
    "save": (
        '<path d="M19 21H5a2 2 0 01-2-2V5a2 2 0 012-2h11l5 5v11a2 2 0 01-2 2z" stroke="{c}" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M17 21v-8H7v8M7 3v5h8" stroke="{c}" stroke-width="1.8" stroke-linejoin="round"/>'
    ),
    "play": (
        '<polygon points="6,4 20,12 6,20" fill="{c}"/>'
    ),
    "reset": (
        '<path d="M3 12a9 9 0 103-6.7L3 8" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 3v5h5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "search": (
        '<circle cx="11" cy="11" r="6.5" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M16 16l4.5 4.5" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "panel_left": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M9 4v16" stroke="{c}" stroke-width="1.8"/>'
    ),
    "panel_right": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M15 4v16" stroke="{c}" stroke-width="1.8"/>'
    ),
    "columns": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 4v16" stroke="{c}" stroke-width="1.8"/>'
    ),
    "image": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<circle cx="8.5" cy="9.5" r="1.5" fill="{c}"/>'
        '<path d="M5 18l5-5 4 4 2-2 3 3" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="9" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 11v5" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="12" cy="8" r="1" fill="{c}"/>'
    ),
    "sliders": (
        '<path d="M4 7h16M4 12h16M4 17h16" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="8" cy="7" r="2" fill="{c}"/>'
        '<circle cx="15" cy="12" r="2" fill="{c}"/>'
        '<circle cx="10" cy="17" r="2" fill="{c}"/>'
    ),
    "book": (
        '<path d="M4 5.5A2.5 2.5 0 016.5 3H20v16H6.5A2.5 2.5 0 004 21V5.5z" stroke="{c}" stroke-width="1.8" stroke-linejoin="round"/>'
        '<path d="M8 7h8M8 11h6" stroke="{c}" stroke-width="1.6" stroke-linecap="round"/>'
    ),
    "activity": (
        '<path d="M3 12h4l2.5-6 4 12 2.5-6H21" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "x": (
        '<path d="M6 6l12 12M18 6L6 18" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "chevron_right": (
        '<path d="M9 6l6 6-6 6" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "chevron_down": (
        '<path d="M6 9l6 6 6-6" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "noise": (
        '<rect x="3" y="3" width="18" height="18" rx="2.5" stroke="{c}" stroke-width="1.7"/>'
        '<circle cx="7.5" cy="8" r="1.1" fill="{c}"/>'
        '<circle cx="12.5" cy="7.5" r="0.9" fill="{c}" opacity="0.8"/>'
        '<circle cx="16.5" cy="9.5" r="1.2" fill="{c}"/>'
        '<circle cx="9.5" cy="12" r="1.2" fill="{c}" opacity="0.85"/>'
        '<circle cx="14.5" cy="13" r="1.0" fill="{c}"/>'
        '<circle cx="7.5" cy="16" r="1.0" fill="{c}" opacity="0.75"/>'
        '<circle cx="12" cy="16.5" r="1.1" fill="{c}"/>'
        '<circle cx="16.5" cy="16" r="0.9" fill="{c}" opacity="0.85"/>'
    ),
    "frequency": (
        '<circle cx="12" cy="12" r="8.5" stroke="{c}" stroke-width="1.6"/>'
        '<path d="M5 12c2.2-4.5 4.8-4.5 7 0s4.8 4.5 7 0" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="12" cy="12" r="2" fill="{c}" opacity="0.75"/>'
    ),
    "editor": (
        '<rect x="3" y="3" width="18" height="18" rx="2.5" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M8 16l7.5-7.5 2 2L10 18H8v-2z" stroke="{c}" stroke-width="1.7" stroke-linejoin="round"/>'
        '<path d="M13.5 10.5l2 2" stroke="{c}" stroke-width="1.7"/>'
    ),
    "hand": (
        '<path d="M8 13V6.5a1.2 1.2 0 012.4 0V11m0-5.5a1.2 1.2 0 012.4 0V11m0-4.5a1.2 1.2 0 012.4 0V12m0-3a1.2 1.2 0 012.4 0v5.5a5 5 0 01-5 5h-1.2a5 5 0 01-4.3-2.5L6.5 14a1.2 1.2 0 011.9-1.4L8 13z" stroke="{c}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "crop": (
        '<path d="M6 3v14a1 1 0 001 1h14" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M3 6h14a1 1 0 011 1v14" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "rotate_cw": (
        '<path d="M21 12a9 9 0 11-3-6.7L21 8" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M21 3v5h-5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "rotate_ccw": (
        '<path d="M3 12a9 9 0 103-6.7L3 8" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 3v5h5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "flip_h": (
        '<path d="M12 3v18" stroke="{c}" stroke-width="1.8" stroke-dasharray="2 2"/>'
        '<polygon points="4,7 9,12 4,17" stroke="{c}" stroke-width="1.7" stroke-linejoin="round"/>'
        '<polygon points="20,7 15,12 20,17" fill="{c}"/>'
    ),
    "flip_v": (
        '<path d="M3 12h18" stroke="{c}" stroke-width="1.8" stroke-dasharray="2 2"/>'
        '<polygon points="7,4 12,9 17,4" stroke="{c}" stroke-width="1.7" stroke-linejoin="round"/>'
        '<polygon points="7,20 12,15 17,20" fill="{c}"/>'
    ),
    "resize": (
        '<rect x="3" y="8" width="9" height="9" rx="1.2" stroke="{c}" stroke-width="1.7"/>'
        '<path d="M14 5h5v5M19 5l-6 6" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "select_rect": (
        '<rect x="4" y="5" width="16" height="14" rx="1" stroke="{c}" stroke-width="1.8" stroke-dasharray="3 2.5"/>'
    ),
    "select_ellipse": (
        '<ellipse cx="12" cy="12" rx="8" ry="6.5" stroke="{c}" stroke-width="1.8" stroke-dasharray="3 2.5"/>'
    ),
    "undo": (
        '<path d="M9 14L4 9l5-5" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M4 9h10.5a5.5 5.5 0 010 11H11" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "redo": (
        '<path d="M15 14l5-5-5-5" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M20 9H9.5a5.5 5.5 0 000 11H13" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "zoom_in": (
        '<circle cx="11" cy="11" r="6.5" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M16 16l4.5 4.5M11 8.5v5M8.5 11h5" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "zoom_out": (
        '<circle cx="11" cy="11" r="6.5" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M16 16l4.5 4.5M8.5 11h5" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "fit": (
        '<path d="M4 8V4h4M20 8V4h-4M4 16v4h4M20 16v4h-4" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="8" y="8" width="8" height="8" rx="1" stroke="{c}" stroke-width="1.4" opacity="0.7"/>'
    ),
    "compare": (
        '<rect x="3" y="4" width="18" height="16" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 2v20" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    ),
    "check": (
        '<path d="M5 13l4 4L19 7" stroke="{c}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "send": (
        '<path d="M21 12H8M15 7l6 5-6 5" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M4 5v14" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 103-6.7L3 8" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 3v5h5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M12 7v5l3 2" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    ),
    "alert": (
        '<circle cx="12" cy="12" r="9" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M12 8v5" stroke="{c}" stroke-width="1.9" stroke-linecap="round"/>'
        '<circle cx="12" cy="16.2" r="1" fill="{c}"/>'
    ),
    "plate_ocr": (
        '<rect x="2.5" y="6" width="19" height="12" rx="2.2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M2.5 10h19" stroke="{c}" stroke-width="1.5"/>'
        '<path d="M12 10v8" stroke="{c}" stroke-width="1.4" opacity="0.75"/>'
        '<path d="M5.5 14h4M14.5 14h4" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "copy": (
        '<rect x="9" y="9" width="11" height="11" rx="2" stroke="{c}" stroke-width="1.8"/>'
        '<path d="M6 15H5a2 2 0 01-2-2V5a2 2 0 012-2h8a2 2 0 012 2v1" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "download": (
        '<path d="M12 4v11M7 10l5 5 5-5" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M4 16v3a2 2 0 002 2h12a2 2 0 002-2v-3" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    ),
}


def make_icon(name: str, color: str = "#F3F5F8", size: int = 18) -> QIcon:
    """Create a crisp ``QIcon`` from a built-in SVG glyph."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["basics"]).format(c=color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none">{body}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)
