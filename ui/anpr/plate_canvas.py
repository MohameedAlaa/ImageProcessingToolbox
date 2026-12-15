# ============================================================
# PIXELLAB GUI ANPR: INTERACTIVE PLATE OVERLAY & ROI CANVAS
# SEARCH TAG: PX:GUI:ANPR:CANVAS
# PURPOSE: Display vehicle images, clickable detected plate boxes, and manual ROI selection.
# ============================================================
"""High-DPI interactive canvas for plate bounding-box overlays and manual ROI selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from anpr.models import BoundingBox
from core.image_io import numpy_to_qimage
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon


@dataclass(frozen=True)
class CanvasBoxOverlay:
    """Visual bounding box drawn over the vehicle image."""

    index: int
    bbox: BoundingBox
    confidence: float | None
    low_confidence: bool
    source: str
    preview_text: str = ""


class PlateImageCanvas(QWidget):
    """Aspect-preserving canvas displaying vehicle image, plate boxes, and manual drag ROI."""

    open_requested = Signal()
    plate_selected = Signal(int)
    manual_bbox_drawn = Signal(object)  # emits BoundingBox

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._pixmap: QPixmap | None = None
        self._img_w: int = 0
        self._img_h: int = 0

        self._overlays: list[CanvasBoxOverlay] = []
        self._selected_index: int = 0
        self._manual_mode: bool = False
        self._manual_bbox: BoundingBox | None = None

        self._dragging: bool = False
        self._drag_start_img: QPointF | None = None
        self._drag_curr_img: QPointF | None = None

        self._build_empty_overlay()

    def _build_empty_overlay(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.addStretch(1)

        self._empty_card = QFrame()
        self._empty_card.setObjectName("EditorEmptyCard")
        self._empty_card.setMinimumWidth(240)
        self._empty_card.setMaximumWidth(460)
        self._empty_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        lay = QVBoxLayout(self._empty_card)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setPixmap(make_icon("plate_ocr", PALETTE["accent_primary"], 34).pixmap(34, 34))
        lay.addWidget(icon_lbl)

        title = QLabel("Bilingual License Plate Recognition")
        title.setObjectName("PageTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        title.setMinimumHeight(52)
        title.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        lay.addWidget(title)

        sub = QLabel(
            "Open a vehicle image (or a cropped license plate) to detect plate regions, "
            "correct perspective, and recognize Arabic and English plate characters locally."
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        sub.setMinimumHeight(44)
        sub.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(sub)

        self.btn_empty_open = QPushButton("Open Vehicle Image")
        self.btn_empty_open.setProperty("variant", "primary")
        self.btn_empty_open.setIcon(make_icon("upload", PALETTE["accent_primary_text"], 15))
        self.btn_empty_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_empty_open.setMinimumHeight(36)
        self.btn_empty_open.clicked.connect(self.open_requested.emit)
        lay.addWidget(self.btn_empty_open)

        hint = QLabel("Offline ONNX inference · Supports PNG, JPG, JPEG, BMP")
        hint.setObjectName("MutedText")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(hint)

        outer.addWidget(self._empty_card, alignment=Qt.AlignmentFlag.AlignCenter)
        outer.addStretch(1)

    def has_image(self) -> bool:
        return self._pixmap is not None and not self._pixmap.isNull()

    def set_image(self, image: np.ndarray | None) -> None:
        self._overlays = []
        self._selected_index = 0
        self._manual_bbox = None
        self._dragging = False
        if image is None:
            self._pixmap = None
            self._img_w = 0
            self._img_h = 0
            self._empty_card.setVisible(True)
            self.update()
            return

        qimg = numpy_to_qimage(image)
        self._pixmap = QPixmap.fromImage(qimg)
        self._img_w = qimg.width()
        self._img_h = qimg.height()
        self._empty_card.setVisible(False)
        self.update()

    def set_overlays(self, overlays: list[CanvasBoxOverlay], selected_index: int = 0) -> None:
        self._overlays = list(overlays)
        self._selected_index = selected_index
        self.update()

    def set_selected_index(self, index: int) -> None:
        self._selected_index = index
        self.update()

    def set_manual_mode(self, enabled: bool) -> None:
        self._manual_mode = bool(enabled)
        self._dragging = False
        self.setCursor(
            Qt.CursorShape.CrossCursor if self._manual_mode else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def set_manual_bbox(self, bbox: BoundingBox | None) -> None:
        self._manual_bbox = bbox
        self.update()

    def get_manual_bbox(self) -> BoundingBox | None:
        return self._manual_bbox

    def _compute_image_rect(self) -> QRectF:
        if self._pixmap is None or self._img_w <= 0 or self._img_h <= 0:
            return QRectF()
        pad = 12.0
        avail_w = max(10.0, self.width() - 2 * pad)
        avail_h = max(10.0, self.height() - 2 * pad)
        scale = min(avail_w / float(self._img_w), avail_h / float(self._img_h))
        draw_w = self._img_w * scale
        draw_h = self._img_h * scale
        x0 = (self.width() - draw_w) * 0.5
        y0 = (self.height() - draw_h) * 0.5
        return QRectF(x0, y0, draw_w, draw_h)

    def _widget_to_image(self, pos: QPointF) -> QPointF | None:
        rect = self._compute_image_rect()
        if rect.isEmpty() or self._img_w <= 0 or self._img_h <= 0:
            return None
        rx = (pos.x() - rect.x()) / rect.width()
        ry = (pos.y() - rect.y()) / rect.height()
        ix = max(0.0, min(float(self._img_w), rx * self._img_w))
        iy = max(0.0, min(float(self._img_h), ry * self._img_h))
        return QPointF(ix, iy)

    def _image_box_to_widget_rect(self, bbox: BoundingBox, img_rect: QRectF) -> QRectF:
        sx = img_rect.width() / float(max(1, self._img_w))
        sy = img_rect.height() / float(max(1, self._img_h))
        return QRectF(
            img_rect.x() + bbox.x1 * sx,
            img_rect.y() + bbox.y1 * sy,
            bbox.width * sx,
            bbox.height * sy,
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.has_image():
            super().mousePressEvent(event)
            return

        if self._manual_mode:
            pt = self._widget_to_image(event.position())
            if pt is not None:
                self._dragging = True
                self._drag_start_img = pt
                self._drag_curr_img = pt
                self.update()
            return

        # Hit-test detected bounding boxes so user can click to switch active plate
        img_rect = self._compute_image_rect()
        for ov in self._overlays:
            w_rect = self._image_box_to_widget_rect(ov.bbox, img_rect)
            if w_rect.contains(event.position()):
                self._selected_index = ov.index
                self.plate_selected.emit(ov.index)
                self.update()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._manual_mode and self._dragging and self._drag_start_img is not None:
            pt = self._widget_to_image(event.position())
            if pt is not None:
                self._drag_curr_img = pt
                self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if (
            self._manual_mode
            and self._dragging
            and event.button() == Qt.MouseButton.LeftButton
            and self._drag_start_img is not None
        ):
            pt = self._widget_to_image(event.position()) or self._drag_curr_img
            self._dragging = False
            if pt is not None:
                x1 = int(round(min(self._drag_start_img.x(), pt.x())))
                y1 = int(round(min(self._drag_start_img.y(), pt.y())))
                x2 = int(round(max(self._drag_start_img.x(), pt.x())))
                y2 = int(round(max(self._drag_start_img.y(), pt.y())))
                bbox = BoundingBox(x1, y1, x2, y2).clamp(self._img_w, self._img_h)
                if bbox.is_valid(min_width=12, min_height=8):
                    self._manual_bbox = bbox
                    self.manual_bbox_drawn.emit(bbox)
            self._drag_start_img = None
            self._drag_curr_img = None
            self.update()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(PALETTE["bg_well"]))

        if not self.has_image() or self._pixmap is None:
            painter.end()
            return

        img_rect = self._compute_image_rect()
        painter.drawPixmap(img_rect.toRect(), self._pixmap)

        # Draw detected/processed plate bounding boxes
        badge_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        painter.setFont(badge_font)

        for ov in self._overlays:
            is_sel = ov.index == self._selected_index
            is_fallback = ov.source == "full_crop"
            if is_sel:
                color = QColor(
                    PALETTE["accent_amber"]
                    if (ov.low_confidence or is_fallback)
                    else PALETTE["accent_success"]
                )
                pen_w = 2.6
            else:
                color = QColor(PALETTE["accent_amber"] if is_fallback else PALETTE["accent_primary"])
                pen_w = 1.8

            box_rect = self._image_box_to_widget_rect(ov.bbox, img_rect)
            fill_c = QColor(color)
            fill_c.setAlpha(28 if is_sel else 14)
            painter.fillRect(box_rect, fill_c)

            pen = QPen(color, pen_w)
            painter.setPen(pen)
            painter.drawRect(box_rect)

            if ov.confidence is not None:
                conf_txt = f" {ov.confidence * 100:.0f}%"
            elif is_fallback:
                conf_txt = " Full Fallback"
            else:
                conf_txt = " Manual"
            tag = f"#{ov.index + 1}{conf_txt}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(tag) + 12
            th = fm.height() + 6
            tag_y = max(img_rect.y(), box_rect.y() - th - 2)
            tag_rect = QRectF(box_rect.x(), tag_y, tw, th)
            painter.fillRect(tag_rect, color)
            painter.setPen(QColor("#0A0C10" if is_sel else "#F8FAFC"))
            painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

        # Draw live manual selection rectangle (active drag or committed manual box)
        active_manual: BoundingBox | None = None
        if self._dragging and self._drag_start_img is not None and self._drag_curr_img is not None:
            active_manual = BoundingBox(
                int(round(min(self._drag_start_img.x(), self._drag_curr_img.x()))),
                int(round(min(self._drag_start_img.y(), self._drag_curr_img.y()))),
                int(round(max(self._drag_start_img.x(), self._drag_curr_img.x()))),
                int(round(max(self._drag_start_img.y(), self._drag_curr_img.y()))),
            )
        elif self._manual_mode and self._manual_bbox is not None:
            active_manual = self._manual_bbox

        if active_manual is not None and active_manual.is_valid(2, 2):
            m_rect = self._image_box_to_widget_rect(active_manual, img_rect)
            dash_pen = QPen(QColor("#38BDF8"), 2.2, Qt.PenStyle.DashLine)
            painter.setPen(dash_pen)
            fill_m = QColor("#38BDF8")
            fill_m.setAlpha(32)
            painter.fillRect(m_rect, fill_m)
            painter.drawRect(m_rect)

        painter.end()
