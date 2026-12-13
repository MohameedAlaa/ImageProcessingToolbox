# ============================================================
# PIXELLAB GUI WIDGET: IMAGE COMPARISON CANVAS
# SEARCH TAG: PX:GUI:COMPARISON_CANVAS
# PURPOSE: Coordinate Original & Processed viewers with Side-by-Side / Single view modes.
# ============================================================
"""Reusable Studio comparison canvas for Original vs. Processed images."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon
from ui.widgets.image_viewer import ImageViewer


class ComparisonCanvas(QFrame):
    """Hosts Original and Processed ImageViewers with segmented comparison switching."""

    inspector_toggled = Signal(bool)
    view_mode_changed = Signal(str)

    def __init__(
        self,
        processed_title: str = "Processed Output",
        parent: QFrame | None = None,
    ) -> None:
        super().__init__(parent)
        self._view_mode: str = "side_by_side"
        self._single_mode: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # ---- Compact Studio Canvas Toolbar ----
        self.toolbar = QFrame()
        self.toolbar.setObjectName("CanvasToolbar")
        self.toolbar.setMinimumWidth(0)
        bar_layout = QHBoxLayout(self.toolbar)
        bar_layout.setContentsMargins(8, 5, 8, 5)
        bar_layout.setSpacing(4)

        self._mode_label = QLabel("")
        self._mode_label.hide()

        self.btn_side_by_side = QPushButton("Side by Side")
        self.btn_side_by_side.setProperty("variant", "segment")
        self.btn_side_by_side.setIcon(make_icon("columns", PALETTE["text_secondary"], 13))
        self.btn_side_by_side.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_side_by_side.clicked.connect(lambda: self.set_view_mode("side_by_side"))

        self.btn_original = QPushButton("Original")
        self.btn_original.setProperty("variant", "segment")
        self.btn_original.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_original.clicked.connect(lambda: self.set_view_mode("original"))

        self.btn_processed = QPushButton("Processed")
        self.btn_processed.setProperty("variant", "segment")
        self.btn_processed.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_processed.clicked.connect(lambda: self.set_view_mode("processed"))

        bar_layout.addWidget(self.btn_side_by_side)
        bar_layout.addWidget(self.btn_original)
        bar_layout.addWidget(self.btn_processed)
        bar_layout.addStretch(1)

        self.status_pill = QLabel("Idle")
        self.status_pill.setObjectName("StatusPill")
        bar_layout.addWidget(self.status_pill)

        self.inspector_toggle_btn = QPushButton("Inspector")
        self.inspector_toggle_btn.setProperty("variant", "ghost")
        self.inspector_toggle_btn.setCheckable(True)
        self.inspector_toggle_btn.setChecked(True)
        self.inspector_toggle_btn.setToolTip("Show or hide right Inspector panel")
        self.inspector_toggle_btn.setIcon(make_icon("panel_right", PALETTE["text_secondary"], 14))
        self.inspector_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inspector_toggle_btn.toggled.connect(self.inspector_toggled.emit)
        bar_layout.addWidget(self.inspector_toggle_btn)

        root.addWidget(self.toolbar)

        # ---- Side-by-Side Viewer Containers ----
        self.viewers_row = QHBoxLayout()
        self.viewers_row.setContentsMargins(0, 0, 0, 0)
        self.viewers_row.setSpacing(12)

        self.original_viewer = ImageViewer(
            "Original Image",
            "Open an image (Ctrl+O) or drop one here",
            compact_header=True,
        )
        self.processed_viewer = ImageViewer(
            processed_title,
            "Click Run Operation (F5) to preview output",
            compact_header=True,
        )

        self.viewers_row.addWidget(self.original_viewer, stretch=1)
        self.viewers_row.addWidget(self.processed_viewer, stretch=1)
        root.addLayout(self.viewers_row, stretch=1)

        self.set_view_mode("side_by_side")

    @property
    def view_mode(self) -> str:
        """Active comparison mode: ``'side_by_side'``, ``'original'``, or ``'processed'``."""
        return self._view_mode

    def set_single_mode(self, single: bool) -> None:
        """Hide processed comparison controls for single-image inspection tools (e.g., Image Info)."""
        self._single_mode = single
        for widget in (self.btn_side_by_side, self.btn_original, self.btn_processed):
            widget.setVisible(not single)
        if single:
            self.original_viewer.show()
            self.processed_viewer.hide()
        else:
            self.set_view_mode(self._view_mode)

    def set_view_mode(self, mode: str) -> None:
        """Switch canvas between ``'side_by_side'``, ``'original'``, and ``'processed'``."""
        if mode not in ("side_by_side", "original", "processed"):
            mode = "side_by_side"
        self._view_mode = mode

        if not self._single_mode:
            self.original_viewer.setVisible(mode in ("side_by_side", "original"))
            self.processed_viewer.setVisible(mode in ("side_by_side", "processed"))

        buttons = {
            "side_by_side": self.btn_side_by_side,
            "original": self.btn_original,
            "processed": self.btn_processed,
        }
        for key, btn in buttons.items():
            btn.setProperty("active", "true" if key == mode else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self.view_mode_changed.emit(mode)

    def set_status_text(self, text: str) -> None:
        """Update the right-aligned canvas telemetry pill."""
        self.status_pill.setText(text)
