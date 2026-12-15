# ============================================================
# PIXELLAB GUI EDITOR STUDIO: INTERACTIVE CANVAS
# SEARCH TAG: PX:GUI:EDITOR:CANVAS
# PURPOSE: Render high-DPI image canvas with zoom, pan, checkerboard alpha,
#          crop overlay, rectangular/elliptical selection masks, and Before/After split.
# ============================================================
"""High-DPI QPainter canvas supporting zoom, pan, crop, selection, and Before/After split."""

from __future__ import annotations

from typing import Literal

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.image_io import numpy_to_qimage
from editor.selection import SelectionShape, SelectionState
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon

CanvasTool = Literal["pan", "crop", "select"]
CropAspectPreset = Literal["free", "1:1", "4:3", "16:9", "original"]


class EditorCanvas(QWidget):
    """Interactive zoomable, pannable Editor Studio image canvas."""

    zoom_changed = Signal(float)
    crop_rect_changed = Signal(int, int, int, int)
    selection_changed = Signal(object)
    open_requested = Signal()
    pixel_hovered = Signal(int, int)

    MIN_ZOOM: float = 0.10
    MAX_ZOOM: float = 8.00
    _HANDLE_RADIUS: float = 6.0
    GRID_STEP_PX: int = 24
    GRID_MAJOR_INTERVAL: int = 4

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._original_pixmap: QPixmap | None = None
        self._display_pixmap: QPixmap | None = None
        self._img_w: int = 0
        self._img_h: int = 0

        self._zoom: float = 1.0
        self._fit_mode: bool = True
        self._pan: QPointF = QPointF(0.0, 0.0)

        self._tool_mode: CanvasTool = "pan"
        self._crop_aspect_preset: str = "free"
        self._selection_shape_tool: SelectionShape = "rect"
        self._selection: SelectionState = SelectionState()
        self._crop_rect: tuple[int, int, int, int] | None = None

        self._before_after: bool = False
        self._split_ratio: float = 0.5
        self._grid_enabled: bool = True

        # Active mouse interaction tracking
        self._drag_kind: str | None = None
        self._drag_start_pos: QPointF = QPointF()
        self._drag_start_pan: QPointF = QPointF()
        self._drag_anchor_img: QPointF = QPointF()
        self._drag_orig_rect: tuple[int, int, int, int] = (0, 0, 0, 0)

        self._checker_tile = self._build_checker_tile()
        self._build_empty_overlay()

    def _build_empty_overlay(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(1)

        self._empty_overlay = QFrame()
        self._empty_overlay.setObjectName("EditorEmptyCard")
        self._empty_overlay.setMinimumWidth(340)
        self._empty_overlay.setMaximumWidth(420)
        card_lay = QVBoxLayout(self._empty_overlay)
        card_lay.setContentsMargins(24, 22, 24, 22)
        card_lay.setSpacing(12)

        icon_lbl = QLabel()
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setPixmap(make_icon("editor", PALETTE["accent_primary"], 36).pixmap(36, 36))
        card_lay.addWidget(icon_lbl)

        title = QLabel("Editor Studio")
        title.setObjectName("PageTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_lay.addWidget(title)

        sub = QLabel(
            "Open an image or drop a file here to crop, adjust, add noise, and apply all 33 operations."
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        sub.setMinimumHeight(38)
        sub.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_lay.addWidget(sub)

        self.btn_empty_open = QPushButton("Open Image")
        self.btn_empty_open.setProperty("variant", "primary")
        self.btn_empty_open.setIcon(make_icon("upload", PALETTE["accent_primary_text"], 15))
        self.btn_empty_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_empty_open.setMinimumHeight(36)
        self.btn_empty_open.setToolTip("Open a local image into Editor Studio (Ctrl+O)")
        self.btn_empty_open.clicked.connect(self.open_requested.emit)
        card_lay.addWidget(self.btn_empty_open)

        hint = QLabel("Supports PNG (with transparency), JPEG, and BMP")
        hint.setObjectName("MutedText")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_lay.addWidget(hint)

        outer.addWidget(self._empty_overlay, alignment=Qt.AlignmentFlag.AlignCenter)
        outer.addStretch(1)

    @staticmethod
    def _build_checker_tile(size: int = 16) -> QPixmap:
        tile = QPixmap(size, size)
        painter = QPainter(tile)
        half = size // 2
        light = QColor("#1E2433")
        dark = QColor("#141822")
        painter.fillRect(0, 0, half, half, light)
        painter.fillRect(half, half, half, half, light)
        painter.fillRect(half, 0, half, half, dark)
        painter.fillRect(0, half, half, half, dark)
        painter.end()
        return tile

    def set_images(
        self,
        display_image: np.ndarray | None,
        original_image: np.ndarray | None = None,
        *,
        reset_view: bool = False,
    ) -> None:
        """Update displayed and optional Before/After original pixmaps cleanly."""
        if display_image is None:
            self._display_pixmap = None
            self._original_pixmap = None
            self._img_w = 0
            self._img_h = 0
            self._crop_rect = None
            self._selection = SelectionState()
            self._empty_overlay.show()
            self.update()
            return

        self._empty_overlay.hide()
        new_h, new_w = display_image.shape[:2]
        dims_changed = new_w != self._img_w or new_h != self._img_h
        self._img_w = int(new_w)
        self._img_h = int(new_h)
        self._display_pixmap = QPixmap.fromImage(numpy_to_qimage(display_image))
        if original_image is not None:
            self._original_pixmap = QPixmap.fromImage(numpy_to_qimage(original_image))
        elif reset_view:
            self._original_pixmap = self._display_pixmap

        if reset_view or dims_changed:
            if self._tool_mode == "crop":
                self._init_default_crop_rect()
            else:
                self._crop_rect = None
            if reset_view or self._fit_mode:
                self.fit_to_view()
            else:
                self.update()
        else:
            if self._fit_mode:
                self._apply_fit_geometry()
            self.update()

    def clear(self) -> None:
        """Clear displayed canvas contents."""
        self.set_images(None, None, reset_view=True)

    @property
    def zoom_factor(self) -> float:
        """Current zoom multiplier (``1.0`` == 100% native pixels)."""
        return self._zoom

    @property
    def tool_mode(self) -> CanvasTool:
        """Active canvas interaction mode (``'pan'``, ``'crop'``, or ``'select'``)."""
        return self._tool_mode

    def set_tool_mode(self, mode: CanvasTool) -> None:
        """Switch canvas interaction tool and cursor feedback."""
        self._tool_mode = mode
        if mode == "crop" and self._img_w > 0 and self._img_h > 0:
            if self._crop_rect is None:
                self._init_default_crop_rect()
        if mode == "pan":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    @property
    def crop_aspect_preset(self) -> str:
        """Return currently selected crop aspect ratio preset key."""
        return self._crop_aspect_preset

    def _resolve_crop_ratio(self) -> float | None:
        if self._crop_aspect_preset == "1:1":
            return 1.0
        if self._crop_aspect_preset == "4:3":
            return 4.0 / 3.0
        if self._crop_aspect_preset == "16:9":
            return 16.0 / 9.0
        if self._crop_aspect_preset == "original" and self._img_h > 0:
            return self._img_w / float(self._img_h)
        return None

    def _fit_rect_to_ratio(self, x: int, y: int, w: int, h: int, ratio: float | None) -> tuple[int, int, int, int]:
        if ratio is None or ratio <= 0 or self._img_w <= 0 or self._img_h <= 0:
            x0 = max(0, min(x, self._img_w - 1))
            y0 = max(0, min(y, self._img_h - 1))
            return (x0, y0, max(1, min(w, self._img_w - x0)), max(1, min(h, self._img_h - y0)))
        cx = x + w / 2.0
        cy = y + h / 2.0
        if w / max(1.0, float(h)) >= ratio:
            new_h = max(1, min(h, self._img_h))
            new_w = max(1, int(round(new_h * ratio)))
            if new_w > self._img_w:
                new_w = self._img_w
                new_h = max(1, int(round(new_w / ratio)))
        else:
            new_w = max(1, min(w, self._img_w))
            new_h = max(1, int(round(new_w / ratio)))
            if new_h > self._img_h:
                new_h = self._img_h
                new_w = max(1, int(round(new_h * ratio)))
        nx = int(round(cx - new_w / 2.0))
        ny = int(round(cy - new_h / 2.0))
        nx = max(0, min(nx, self._img_w - new_w))
        ny = max(0, min(ny, self._img_h - new_h))
        return (nx, ny, max(1, new_w), max(1, new_h))

    def set_crop_aspect_ratio(self, preset: str) -> None:
        """Apply crop aspect ratio constraint (``free``, ``1:1``, ``4:3``, ``16:9``, ``original``)."""
        self._crop_aspect_preset = preset if preset in ("free", "1:1", "4:3", "16:9", "original") else "free"
        if self._crop_rect is not None and self._img_w > 0 and self._img_h > 0:
            fitted = self._fit_rect_to_ratio(*self._crop_rect, self._resolve_crop_ratio())
            self._crop_rect = fitted
            self.crop_rect_changed.emit(*fitted)
            self.update()

    def reset_crop_rect(self) -> None:
        """Reset active crop rectangle to default 80% centered frame respecting aspect preset."""
        self._init_default_crop_rect()
        self.update()

    def cancel_crop(self) -> None:
        """Clear pending crop rectangle and switch canvas back to Pan tool."""
        self._crop_rect = None
        self.set_tool_mode("pan")

    def set_selection_shape(self, shape: SelectionShape) -> None:
        """Set active marquee tool shape (``'rect'`` or ``'ellipse'``) and update existing selection."""
        self._selection_shape_tool = shape if shape in ("rect", "ellipse") else "rect"
        if self._selection.is_active and self._selection.shape != self._selection_shape_tool:
            self._selection = SelectionState(
                shape=self._selection_shape_tool,
                x=self._selection.x,
                y=self._selection.y,
                width=self._selection.width,
                height=self._selection.height,
                inverted=self._selection.inverted,
                feather_radius=self._selection.feather_radius,
            )
            self.selection_changed.emit(self._selection)
            self.update()

    def set_selection(self, sel: SelectionState) -> None:
        """Synchronize displayed selection overlay with document state."""
        self._selection = sel
        if sel.shape in ("rect", "ellipse"):
            self._selection_shape_tool = sel.shape
        self.update()

    def set_crop_rect(self, x: int, y: int, width: int, height: int) -> None:
        """Synchronize crop overlay rectangle from numeric inspector inputs."""
        if self._img_w <= 0 or self._img_h <= 0:
            return
        x0 = max(0, min(int(x), self._img_w - 1))
        y0 = max(0, min(int(y), self._img_h - 1))
        w = max(1, min(int(width), self._img_w - x0))
        h = max(1, min(int(height), self._img_h - y0))
        self._crop_rect = (x0, y0, w, h)
        self.update()

    def _init_default_crop_rect(self) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        margin_x = self._img_w // 10 if self._img_w >= 20 else 0
        margin_y = self._img_h // 10 if self._img_h >= 20 else 0
        x = margin_x
        y = margin_y
        w = max(1, self._img_w - 2 * margin_x)
        h = max(1, self._img_h - 2 * margin_y)
        fitted = self._fit_rect_to_ratio(x, y, w, h, self._resolve_crop_ratio())
        self._crop_rect = fitted
        self.crop_rect_changed.emit(*fitted)

    def get_crop_rect(self) -> tuple[int, int, int, int] | None:
        """Return active crop rectangle ``(x, y, width, height)`` in image pixels."""
        return self._crop_rect

    def set_before_after_enabled(self, enabled: bool) -> None:
        """Enable or disable interactive Before/After split divider."""
        self._before_after = bool(enabled)
        self.update()

    def _apply_fit_geometry(self) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        avail_w = max(60, self.width() - 32)
        avail_h = max(60, self.height() - 32)
        scale = min(avail_w / self._img_w, avail_h / self._img_h)
        scale = max(self.MIN_ZOOM, min(scale, self.MAX_ZOOM))
        self._zoom = scale
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)

    def fit_to_view(self) -> None:
        """Fit entire image cleanly inside available canvas area without overflow."""
        self._fit_mode = True
        self._apply_fit_geometry()
        self.update()

    def actual_size(self) -> None:
        """Display image at exact 100% (1:1 image-to-logical-pixel scale)."""
        self._fit_mode = False
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def set_zoom(self, zoom: float, anchor_canvas: QPointF | None = None) -> None:
        """Adjust zoom level cleanly while optionally keeping ``anchor_canvas`` stationary."""
        new_zoom = max(self.MIN_ZOOM, min(float(zoom), self.MAX_ZOOM))
        self._fit_mode = False
        if anchor_canvas is not None and self._img_w > 0 and self._img_h > 0:
            img_x, img_y = self.canvas_to_image(anchor_canvas)
            self._zoom = new_zoom
            # Keep anchored image point fixed under anchor_canvas after zoom update.
            cx = self.width() / 2.0
            cy = self.height() / 2.0
            disp_x = (img_x - self._img_w / 2.0) * self._zoom
            disp_y = (img_y - self._img_h / 2.0) * self._zoom
            self._pan = QPointF(anchor_canvas.x() - cx - disp_x, anchor_canvas.y() - cy - disp_y)
        else:
            self._zoom = new_zoom
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        """Increase zoom by 1.25×."""
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        """Decrease zoom by 0.8×."""
        self.set_zoom(self._zoom * 0.80)

    def _image_draw_rect(self) -> QRectF:
        if self._img_w <= 0 or self._img_h <= 0:
            return QRectF()
        w = self._img_w * self._zoom
        h = self._img_h * self._zoom
        x = (self.width() - w) / 2.0 + self._pan.x()
        y = (self.height() - h) / 2.0 + self._pan.y()
        return QRectF(x, y, w, h)

    def canvas_to_image(self, pt: QPointF) -> tuple[float, float]:
        """Convert widget pixel coordinates to floating-point image coordinates."""
        rect = self._image_draw_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return (0.0, 0.0)
        ix = (pt.x() - rect.left()) / self._zoom
        iy = (pt.y() - rect.top()) / self._zoom
        return (ix, iy)

    def canvas_to_pixel(self, pt: QPointF) -> tuple[int, int] | None:
        """Convert widget coordinates under active zoom and pan to exact ``(row, col)`` or ``None``."""
        if self._img_w <= 0 or self._img_h <= 0:
            return None
        ix, iy = self.canvas_to_image(pt)
        col = int(np.floor(ix))
        row = int(np.floor(iy))
        if 0 <= row < self._img_h and 0 <= col < self._img_w:
            return (row, col)
        return None

    def image_to_canvas(self, img_x: float, img_y: float) -> QPointF:
        """Convert image pixel coordinates to widget canvas coordinates."""
        rect = self._image_draw_rect()
        return QPointF(rect.left() + img_x * self._zoom, rect.top() + img_y * self._zoom)

    def _image_rect_to_canvas(self, x: int, y: int, w: int, h: int) -> QRectF:
        tl = self.image_to_canvas(float(x), float(y))
        br = self.image_to_canvas(float(x + w), float(y + h))
        return QRectF(tl, br)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fit_mode and self._img_w > 0:
            self._apply_fit_geometry()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._img_w <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.set_zoom(self._zoom * factor, anchor_canvas=event.position())
        event.accept()

    def _hit_rect_handle(self, canvas_pt: QPointF, img_rect: tuple[int, int, int, int]) -> str | None:
        r = self._image_rect_to_canvas(*img_rect)
        corners = {
            "tl": r.topLeft(),
            "tr": r.topRight(),
            "bl": r.bottomLeft(),
            "br": r.bottomRight(),
        }
        for name, c_pt in corners.items():
            if (c_pt - canvas_pt).manhattanLength() <= 12.0:
                return f"resize_{name}"
        if r.contains(canvas_pt):
            return "move"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._img_w <= 0:
            return
        pos = event.position()

        # Check draggable Before/After split divider first
        if self._before_after and event.button() == Qt.MouseButton.LeftButton:
            img_r = self._image_draw_rect()
            split_x = img_r.left() + img_r.width() * self._split_ratio
            if abs(pos.x() - split_x) <= 10.0 and img_r.top() <= pos.y() <= img_r.bottom():
                self._drag_kind = "split"
                return

        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._tool_mode == "pan"
        ):
            self._drag_kind = "pan"
            self._drag_start_pos = pos
            self._drag_start_pan = QPointF(self._pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        ix, iy = self.canvas_to_image(pos)
        ix_c = max(0, min(int(round(ix)), self._img_w))
        iy_c = max(0, min(int(round(iy)), self._img_h))

        if self._tool_mode == "crop":
            if self._crop_rect is None:
                self._init_default_crop_rect()
            assert self._crop_rect is not None
            hit = self._hit_rect_handle(pos, self._crop_rect)
            anchor_x = max(0, min(ix_c, max(0, self._img_w - 1)))
            anchor_y = max(0, min(iy_c, max(0, self._img_h - 1)))
            self._drag_anchor_img = QPointF(anchor_x, anchor_y)
            self._drag_orig_rect = self._crop_rect
            if hit == "move":
                self._drag_kind = "crop_move"
            elif hit is not None and hit.startswith("resize_"):
                self._drag_kind = f"crop_{hit}"
            else:
                self._drag_kind = "crop_new"
            return

        if self._tool_mode == "select":
            hit = self._hit_rect_handle(pos, self._selection.to_rect()) if self._selection.is_active else None
            self._drag_anchor_img = QPointF(ix_c, iy_c)
            if hit == "move":
                self._drag_kind = "sel_move"
                self._drag_orig_rect = self._selection.to_rect()
            elif hit is not None and hit.startswith("resize_"):
                self._drag_kind = f"sel_{hit}"
                self._drag_orig_rect = self._selection.to_rect()
            else:
                self._drag_kind = "sel_new"
                self._selection = SelectionState(
                    shape=self._selection_shape_tool,
                    x=max(0, min(ix_c, self._img_w - 1)),
                    y=max(0, min(iy_c, self._img_h - 1)),
                    width=0,
                    height=0,
                    inverted=self._selection.inverted,
                    feather_radius=self._selection.feather_radius,
                )
                self.update()

    def _update_hover_cursor(self, pos: QPointF) -> None:
        if self._img_w <= 0:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._before_after:
            img_r = self._image_draw_rect()
            split_x = img_r.left() + img_r.width() * self._split_ratio
            if abs(pos.x() - split_x) <= 10.0 and img_r.top() <= pos.y() <= img_r.bottom():
                self.setCursor(Qt.CursorShape.SplitHCursor)
                return
        active_rect = (
            self._crop_rect
            if self._tool_mode == "crop" and self._crop_rect is not None
            else (self._selection.to_rect() if self._tool_mode == "select" and self._selection.is_active else None)
        )
        if active_rect is not None:
            hit = self._hit_rect_handle(pos, active_rect)
            if hit in ("resize_tl", "resize_br"):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
                return
            if hit in ("resize_tr", "resize_bl"):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
                return
            if hit == "move":
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._tool_mode == "pan" else Qt.CursorShape.CrossCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._img_w <= 0:
            return
        pos = event.position()
        hovered = self.canvas_to_pixel(pos)
        if hovered is not None:
            self.pixel_hovered.emit(hovered[0], hovered[1])
        else:
            self.pixel_hovered.emit(-1, -1)
        if self._drag_kind is None:
            self._update_hover_cursor(pos)
            return

        if self._drag_kind == "split":
            img_r = self._image_draw_rect()
            if img_r.width() > 1:
                self._split_ratio = max(0.05, min(0.95, (pos.x() - img_r.left()) / img_r.width()))
                self.update()
            return

        if self._drag_kind == "pan":
            self._fit_mode = False
            self._pan = self._drag_start_pan + (pos - self._drag_start_pos)
            self.update()
            return

        ix, iy = self.canvas_to_image(pos)
        ix_c = max(0, min(int(round(ix)), self._img_w))
        iy_c = max(0, min(int(round(iy)), self._img_h))

        if self._drag_kind.startswith("crop_"):
            ox, oy, ow, oh = self._drag_orig_rect
            ax = int(self._drag_anchor_img.x())
            ay = int(self._drag_anchor_img.y())
            ratio = self._resolve_crop_ratio()
            if self._drag_kind == "crop_new":
                raw_w = max(1, abs(ix_c - ax))
                raw_h = max(1, abs(iy_c - ay))
                if ratio is not None:
                    raw_h = max(1, int(round(raw_w / ratio)))
                avail_w = (self._img_w - ax) if ix_c >= ax else max(1, ax)
                avail_h = (self._img_h - ay) if iy_c >= ay else max(1, ay)
                w = min(raw_w, avail_w)
                h = min(raw_h, avail_h)
                if ratio is not None:
                    if w / max(1.0, float(h)) > ratio:
                        w = max(1, min(avail_w, int(round(h * ratio))))
                    else:
                        h = max(1, min(avail_h, int(round(w / ratio))))
                x0 = ax if ix_c >= ax else max(0, ax - w)
                y0 = ay if iy_c >= ay else max(0, ay - h)
            elif self._drag_kind == "crop_move":
                dx = ix_c - ax
                dy = iy_c - ay
                x0 = max(0, min(ox + dx, self._img_w - ow))
                y0 = max(0, min(oy + dy, self._img_h - oh))
                w, h = ow, oh
            else:
                x0, y0, x1, y1 = ox, oy, ox + ow, oy + oh
                corner = self._drag_kind.replace("crop_resize_", "")
                if "l" in corner:
                    x0 = max(0, min(ix_c, x1 - 1))
                if "r" in corner:
                    x1 = min(self._img_w, max(ix_c, x0 + 1))
                if "t" in corner:
                    y0 = max(0, min(iy_c, y1 - 1))
                if "b" in corner:
                    y1 = min(self._img_h, max(iy_c, y0 + 1))
                w, h = x1 - x0, y1 - y0
                if ratio is not None:
                    avail_w = (x1 if "l" in corner else (self._img_w - x0))
                    avail_h = (y1 if "t" in corner else (self._img_h - y0))
                    cand_h = max(1, int(round(w / ratio)))
                    if cand_h <= avail_h:
                        h = cand_h
                    else:
                        h = max(1, avail_h)
                        w = max(1, min(avail_w, int(round(h * ratio))))
                    if "l" in corner:
                        x0 = max(0, x1 - w)
                    if "t" in corner:
                        y0 = max(0, y1 - h)
            x0 = max(0, min(x0, max(0, self._img_w - 1)))
            y0 = max(0, min(y0, max(0, self._img_h - 1)))
            w = max(1, min(w, self._img_w - x0))
            h = max(1, min(h, self._img_h - y0))
            self._crop_rect = (x0, y0, w, h)
            self.crop_rect_changed.emit(*self._crop_rect)
            self.update()
            return

        if self._drag_kind.startswith("sel_"):
            ox, oy, ow, oh = self._drag_orig_rect
            ax = int(self._drag_anchor_img.x())
            ay = int(self._drag_anchor_img.y())
            if self._drag_kind == "sel_new":
                x0 = min(ax, ix_c)
                y0 = min(ay, iy_c)
                w = min(abs(ix_c - ax), self._img_w - x0)
                h = min(abs(iy_c - ay), self._img_h - y0)
            elif self._drag_kind == "sel_move":
                dx = ix_c - ax
                dy = iy_c - ay
                x0 = max(0, min(ox + dx, self._img_w - ow))
                y0 = max(0, min(oy + dy, self._img_h - oh))
                w, h = ow, oh
            else:
                x0, y0, x1, y1 = ox, oy, ox + ow, oy + oh
                corner = self._drag_kind.replace("sel_resize_", "")
                if "l" in corner:
                    x0 = max(0, min(ix_c, x1 - 1))
                if "r" in corner:
                    x1 = min(self._img_w, max(ix_c, x0 + 1))
                if "t" in corner:
                    y0 = max(0, min(iy_c, y1 - 1))
                if "b" in corner:
                    y1 = min(self._img_h, max(iy_c, y0 + 1))
                w, h = x1 - x0, y1 - y0
            self._selection = SelectionState(
                shape=self._selection_shape_tool,
                x=x0,
                y=y0,
                width=w,
                height=h,
                inverted=self._selection.inverted,
                feather_radius=self._selection.feather_radius,
            )
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_kind is None:
            return
        kind = self._drag_kind
        self._drag_kind = None
        if kind == "pan":
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._tool_mode == "pan" else Qt.CursorShape.CrossCursor
            )
        elif kind.startswith("sel_"):
            if self._selection.width < 2 or self._selection.height < 2:
                self._selection = SelectionState(
                    shape="none",
                    inverted=False,
                    feather_radius=self._selection.feather_radius,
                )
            self.selection_changed.emit(self._selection)
            self.update()

    def _draw_workspace_grid(self, painter: QPainter) -> None:
        """Draw a subtle, evenly spaced workspace grid strictly behind the image."""
        if not self._grid_enabled:
            return
        w = float(self.width())
        h = float(self.height())
        if w <= 0.0 or h <= 0.0:
            return

        step = float(self.GRID_STEP_PX)
        major_every = max(1, int(self.GRID_MAJOR_INTERVAL))
        cx = w * 0.5
        cy = h * 0.5

        minor_pen = QPen(QColor(38, 46, 64, 215), 1.0)
        major_pen = QPen(QColor(58, 70, 96, 235), 1.0)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        min_kx = int(np.floor(-cx / step))
        max_kx = int(np.ceil((w - cx) / step))
        for k in range(min_kx, max_kx + 1):
            x = cx + k * step
            if 0.0 <= x <= w:
                painter.setPen(major_pen if (k % major_every == 0) else minor_pen)
                painter.drawLine(QPointF(x, 0.0), QPointF(x, h))

        min_ky = int(np.floor(-cy / step))
        max_ky = int(np.ceil((h - cy) / step))
        for k in range(min_ky, max_ky + 1):
            y = cy + k * step
            if 0.0 <= y <= h:
                painter.setPen(major_pen if (k % major_every == 0) else minor_pen)
                painter.drawLine(QPointF(0.0, y), QPointF(w, y))

        painter.restore()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 1.0)
        painter.fillRect(self.rect(), QColor(PALETTE["bg_well"]))
        self._draw_workspace_grid(painter)

        if self._display_pixmap is None or self._img_w <= 0:
            return

        img_rect = self._image_draw_rect()
        # Opaque well + checkerboard transparency backdrop strictly under image bounds
        painter.save()
        painter.setClipRect(img_rect)
        painter.fillRect(img_rect, QColor(PALETTE["bg_well"]))
        painter.drawTiledPixmap(img_rect, self._checker_tile)
        if self._before_after and self._original_pixmap is not None:
            split_x = img_rect.left() + img_rect.width() * self._split_ratio
            left_clip = QRectF(img_rect.left(), img_rect.top(), split_x - img_rect.left(), img_rect.height())
            right_clip = QRectF(split_x, img_rect.top(), img_rect.right() - split_x, img_rect.height())

            painter.save()
            painter.setClipRect(left_clip)
            painter.drawPixmap(img_rect, self._original_pixmap, QRectF(self._original_pixmap.rect()))
            painter.restore()

            painter.save()
            painter.setClipRect(right_clip)
            painter.drawPixmap(img_rect, self._display_pixmap, QRectF(self._display_pixmap.rect()))
            painter.restore()

            painter.setPen(QPen(QColor("#F8FAFC"), 2.0))
            painter.drawLine(QPointF(split_x, img_rect.top()), QPointF(split_x, img_rect.bottom()))
            self._draw_badge(painter, QPointF(img_rect.left() + 8, img_rect.top() + 8), "BEFORE")
            self._draw_badge(painter, QPointF(max(img_rect.left() + 8, img_rect.right() - 56), img_rect.top() + 8), "AFTER")
        else:
            painter.drawPixmap(img_rect, self._display_pixmap, QRectF(self._display_pixmap.rect()))
        painter.restore()

        # Crisp 1px image frame
        painter.setPen(QPen(QColor("#242B3A"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(img_rect)

        # Draw Crop Overlay when in crop tool
        if self._tool_mode == "crop" and self._crop_rect is not None:
            self._draw_crop_overlay(painter, img_rect, self._crop_rect)

        # Draw Active Selection Marquee Overlay
        if self._selection.is_active:
            self._draw_selection_overlay(painter, img_rect, self._selection)

    @staticmethod
    def _draw_badge(painter: QPainter, top_left: QPointF, text: str) -> None:
        badge_rect = QRectF(top_left.x(), top_left.y(), 50, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(13, 15, 20, 200))
        painter.drawRoundedRect(badge_rect, 4, 4)
        painter.setPen(QColor("#F3F5F8"))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_crop_overlay(
        self,
        painter: QPainter,
        img_rect: QRectF,
        crop: tuple[int, int, int, int],
    ) -> None:
        cr = self._image_rect_to_canvas(*crop)
        outer = QPainterPath()
        outer.addRect(img_rect)
        inner = QPainterPath()
        inner.addRect(cr)
        painter.fillPath(outer.subtracted(inner), QColor(0, 0, 0, 145))

        painter.setPen(QPen(QColor("#2860E8"), 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(cr)

        # Rule-of-thirds guides
        painter.setPen(QPen(QColor(248, 250, 252, 90), 1.0))
        for k in (1, 2):
            gx = cr.left() + cr.width() * k / 3.0
            gy = cr.top() + cr.height() * k / 3.0
            painter.drawLine(QPointF(gx, cr.top()), QPointF(gx, cr.bottom()))
            painter.drawLine(QPointF(cr.left(), gy), QPointF(cr.right(), gy))

        self._draw_corner_handles(painter, cr, QColor("#2860E8"))
        dim_text = f"Crop: {crop[2]} × {crop[3]} px"
        pill_y = max(6.0, cr.top() - 24.0)
        self._draw_dim_pill(painter, QPointF(cr.left(), pill_y), dim_text)

    @staticmethod
    def _draw_dim_pill(painter: QPainter, top_left: QPointF, text: str) -> None:
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 14
        rect = QRectF(top_left.x(), top_left.y(), w, 20)
        painter.setPen(QPen(QColor("#2B4B9E"), 1.0))
        painter.setBrush(QColor(13, 15, 20, 220))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor("#F3F5F8"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_selection_overlay(
        self,
        painter: QPainter,
        img_rect: QRectF,
        sel: SelectionState,
    ) -> None:
        sr = self._image_rect_to_canvas(*sel.to_rect())
        # Subtle dim outside active mask so inverted selections are unmistakably clear
        outer = QPainterPath()
        outer.addRect(img_rect)
        sel_path = QPainterPath()
        if sel.shape == "ellipse":
            sel_path.addEllipse(sr)
        else:
            sel_path.addRect(sr)

        if sel.inverted:
            painter.fillPath(sel_path, QColor(15, 23, 42, 110))
        else:
            painter.fillPath(outer.subtracted(sel_path), QColor(15, 23, 42, 90))

        painter.setPen(QPen(QColor("#F8FAFC"), 1.6, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(sel_path)

        painter.setPen(QPen(QColor("#3B73F5"), 1.2, Qt.PenStyle.DotLine))
        painter.drawPath(sel_path)

        self._draw_corner_handles(painter, sr, QColor("#3B73F5"))
        if self._tool_mode == "select":
            prefix = "Inverted" if sel.inverted else sel.shape.title()
            pill_y = max(6.0, sr.top() - 24.0)
            self._draw_dim_pill(painter, QPointF(sr.left(), pill_y), f"{prefix}: {sel.width} × {sel.height} px")

    def _draw_corner_handles(self, painter: QPainter, rect: QRectF, fill: QColor) -> None:
        r = self._HANDLE_RADIUS
        painter.setPen(QPen(QColor("#F8FAFC"), 1.2))
        painter.setBrush(fill)
        for pt in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
            painter.drawRect(QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2))

