# ============================================================
# PIXELLAB GUI WIDGET: ASPECT-PRESERVING IMAGE VIEWER
# SEARCH TAG: PX:GUI:IMAGE_VIEWER
# PURPOSE: Full-well aspect-preserving NumPy image viewer with native-fit & HiDPI zoom readout.
# ============================================================
"""Reusable aspect-ratio-preserving image preview widget for PySide6."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFontMetrics, QMouseEvent, QPixmap, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from core.image_io import numpy_to_qimage
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon


class ImageViewer(QFrame):
    """Displays a NumPy image (grayscale or RGB/BGR) inside a dark recessed canvas well."""

    pixel_clicked = Signal(int, int)

    def __init__(
        self,
        title: str,
        empty_text: str = "No image",
        show_zoom_pill: bool = True,
        compact_header: bool = False,
        parent: QFrame | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ViewerCard")
        self.setMinimumWidth(0)
        self._full_title = title
        self._empty_text = empty_text
        self._show_zoom_pill = show_zoom_pill
        self._compact_header = compact_header
        self._source_pixmap: QPixmap | None = None
        self._base_meta_text: str = "—"

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self._title_label = QLabel(title)
        self._title_label.setObjectName("SectionTitle")
        self._title_label.setToolTip(title)
        self._title_label.setMinimumWidth(0)
        if compact_header:
            self._title_label.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Preferred,
            )

        self._meta_label = QLabel("—")
        self._meta_label.setObjectName("StatusPill")
        if compact_header:
            self._meta_label.setMinimumWidth(0)
        self._meta_label.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        header.addWidget(self._title_label, stretch=1 if compact_header else 0)
        if not compact_header:
            header.addStretch(1)
        header.addWidget(self._meta_label)
        root.addLayout(header)

        # QStackedLayout guarantees the image display QLabel expands to 100% of the well
        # rather than shrinking to minimumSize under an aligned QVBoxLayout.
        well = QFrame()
        well.setObjectName("ImageWell")
        self._well_stack = QStackedLayout(well)
        self._well_stack.setContentsMargins(8, 8, 8, 8)

        empty_widget = QWidget()
        empty_widget.setStyleSheet("background-color: transparent;")
        empty_layout = QVBoxLayout(empty_widget)
        empty_layout.setContentsMargins(8, 8, 8, 8)
        empty_layout.setSpacing(6)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._empty_icon_label = QLabel()
        self._empty_icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_icon_label.setPixmap(
            make_icon("image", PALETTE["text_muted"], 24).pixmap(24, 24)
        )
        empty_layout.addWidget(self._empty_icon_label)

        self._empty_text_label = QLabel(empty_text)
        self._empty_text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_text_label.setObjectName("MutedText")
        self._empty_text_label.setWordWrap(True)
        empty_layout.addWidget(self._empty_text_label)
        self._well_stack.addWidget(empty_widget)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet("background-color: transparent;")
        self._image_label.setMinimumSize(64 if compact_header else 120, 64 if compact_header else 120)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored,
        )
        self._image_label.installEventFilter(self)
        self._well_stack.addWidget(self._image_label)
        self._well_stack.setCurrentIndex(0)

        root.addWidget(well, stretch=1)

    def _update_elided_title(self) -> None:
        """Elide header title cleanly at narrow widths instead of hard clipping characters."""
        if not self._compact_header:
            self._title_label.setText(self._full_title)
            return
        available = max(60, self._title_label.width())
        elided = QFontMetrics(self._title_label.font()).elidedText(
            self._full_title, Qt.TextElideMode.ElideRight, available
        )
        self._title_label.setText(elided)

    def set_title(self, title: str) -> None:
        """Update the viewer header label and full tooltip."""
        self._full_title = title
        self._title_label.setToolTip(title)
        self._update_elided_title()

    def set_image(self, image: np.ndarray | None) -> None:
        """Render a NumPy image array or reset to the empty placeholder if ``None``."""
        if image is None:
            self.clear()
            return

        qimg = numpy_to_qimage(image)
        self._source_pixmap = QPixmap.fromImage(qimg)
        rows, cols = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        mode = "GRAY" if channels == 1 else ("RGBA" if channels == 4 else "RGB")
        full_meta = f"{cols}×{rows} · {mode}"
        self._base_meta_text = f"{cols}×{rows}" if self._compact_header else full_meta
        self._meta_label.setToolTip(full_meta)
        self._meta_label.setText(self._base_meta_text)
        self._well_stack.setCurrentIndex(1)
        self._update_scaled_pixmap()

    def clear(self) -> None:
        """Reset the viewer to its empty state."""
        self._source_pixmap = None
        self._base_meta_text = "—"
        self._meta_label.setText("—")
        self._image_label.setPixmap(QPixmap())
        self._well_stack.setCurrentIndex(0)

    def has_image(self) -> bool:
        """Return ``True`` if a valid pixmap is currently displayed."""
        return self._source_pixmap is not None and not self._source_pixmap.isNull()

    def zoom_percent(self) -> int:
        """Return actual logical fit scale percentage relative to source pixels, or ``0`` if empty."""
        if not self.has_image():
            return 0
        src = self._source_pixmap
        assert src is not None
        shown = self._image_label.pixmap()
        if shown is None or shown.isNull() or src.width() == 0:
            return 100
        logical_w = shown.deviceIndependentSize().width()
        return max(1, int(round((logical_w / float(src.width())) * 100.0)))

    def map_label_pos_to_pixel(self, local_x: float, local_y: float) -> tuple[int, int] | None:
        """Map a coordinate in ``_image_label`` space to exact source ``(row, col)``."""
        if not self.has_image():
            return None
        src = self._source_pixmap
        shown = self._image_label.pixmap()
        if src is None or shown is None or shown.isNull():
            return None
        disp_w = float(shown.deviceIndependentSize().width())
        disp_h = float(shown.deviceIndependentSize().height())
        if disp_w <= 0.0 or disp_h <= 0.0:
            return None
        off_x = (self._image_label.width() - disp_w) * 0.5
        off_y = (self._image_label.height() - disp_h) * 0.5
        rel_x = (local_x - off_x) / disp_w
        rel_y = (local_y - off_y) / disp_h
        if not (0.0 <= rel_x < 1.0 and 0.0 <= rel_y < 1.0):
            return None
        col = min(src.width() - 1, max(0, int(rel_x * src.width())))
        row = min(src.height() - 1, max(0, int(rel_y * src.height())))
        return (row, col)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.has_image():
            lbl_pos = self._image_label.mapFrom(self, event.position().toPoint())
            mapped = self.map_label_pos_to_pixel(float(lbl_pos.x()), float(lbl_pos.y()))
            if mapped is not None:
                self.pixel_clicked.emit(mapped[0], mapped[1])
        super().mousePressEvent(event)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is self._image_label and event.type() == QEvent.Type.Resize:
            if self._source_pixmap is not None:
                self._update_scaled_pixmap()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_elided_title()
        if self._source_pixmap is not None:
            self._update_scaled_pixmap()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._update_elided_title()
        if self._source_pixmap is not None:
            self._update_scaled_pixmap()

    def _compute_display_scale(self, src_w: int, src_h: int, avail_w: int, avail_h: int) -> float:
        """Fit large images to the viewport, keep fitting standard images at 100%, and gently scale tiny icons."""
        fit_scale = min(avail_w / max(1, src_w), avail_h / max(1, src_h))
        if fit_scale < 1.0:
            return fit_scale
        if max(src_w, src_h) < 200:
            target_scale = max(1.0, 240.0 / float(max(1, max(src_w, src_h))))
            return min(fit_scale, target_scale, 4.0)
        return 1.0

    def _update_scaled_pixmap(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        avail_w = self._image_label.width()
        avail_h = self._image_label.height()
        if avail_w <= 4 or avail_h <= 4:
            return

        src_w = self._source_pixmap.width()
        src_h = self._source_pixmap.height()
        scale = self._compute_display_scale(src_w, src_h, avail_w, avail_h)
        logical_w = max(1, int(round(src_w * scale)))
        logical_h = max(1, int(round(src_h * scale)))

        dpr = max(1.0, float(self.devicePixelRatioF()))
        target_w = max(1, int(round(logical_w * dpr)))
        target_h = max(1, int(round(logical_h * dpr)))

        upscaling_small = max(src_w, src_h) <= 128 and scale > 1.0
        tx_mode = (
            Qt.TransformationMode.FastTransformation
            if upscaling_small
            else Qt.TransformationMode.SmoothTransformation
        )
        scaled = self._source_pixmap.scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            tx_mode,
        )
        scaled.setDevicePixelRatio(dpr)
        self._image_label.setPixmap(scaled)

        if self._base_meta_text != "—":
            if self._show_zoom_pill:
                pct = max(1, int(round((scaled.deviceIndependentSize().width() / max(1, src_w)) * 100.0)))
                self._meta_label.setText(f"{self._base_meta_text} · {pct}%")
            else:
                self._meta_label.setText(self._base_meta_text)
