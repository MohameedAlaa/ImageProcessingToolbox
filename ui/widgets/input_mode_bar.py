# ============================================================
# PIXELLAB GUI WIDGET: RGB / GRAYSCALE INPUT MODE BAR
# SEARCH TAG: PX:GUI:INPUT_MODE_BAR
# PURPOSE: Consistent Open Image, RGB/Grayscale mode toggle, capability badge & conversion notice.
# ============================================================
"""Reusable input selection and RGB/Grayscale mode bar across Dashboard and all 25 tool pages."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core.capabilities import ToolCapability
from core.image_state import ImageState
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon


class InputModeBar(QFrame):
    """Unified input bar for uploading images, switching RGB/Grayscale mode, and inspecting capability."""

    upload_requested = Signal()

    def __init__(
        self,
        image_state: ImageState,
        capability: ToolCapability | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._image_state = image_state
        self._capability = capability
        self.setObjectName("InputModeBar")
        self.setMinimumWidth(0)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.btn_upload = QPushButton("Open Image")
        self.btn_upload.setProperty("variant", "compact")
        self.btn_upload.setIcon(make_icon("upload", PALETTE["text_primary"], 13))
        self.btn_upload.setToolTip("Open an RGB or Grayscale image file from disk (Ctrl+O)")
        self.btn_upload.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_upload.clicked.connect(self.upload_requested.emit)
        row.addWidget(self.btn_upload)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFixedWidth(1)
        sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']};")
        row.addWidget(sep)

        mode_lbl = QLabel("Input Mode:")
        mode_lbl.setObjectName("MutedText")
        row.addWidget(mode_lbl)

        self.btn_mode_rgb = QPushButton("RGB")
        self.btn_mode_rgb.setProperty("variant", "segment")
        self.btn_mode_rgb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_rgb.setToolTip("Use 3-channel RGB (BGR) input image")
        self.btn_mode_rgb.clicked.connect(lambda: self._image_state.set_input_mode("rgb"))
        row.addWidget(self.btn_mode_rgb)

        self.btn_mode_gray = QPushButton("Grayscale")
        self.btn_mode_gray.setProperty("variant", "segment")
        self.btn_mode_gray.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_gray.setToolTip("Use single-channel 2D Grayscale input image")
        self.btn_mode_gray.clicked.connect(lambda: self._image_state.set_input_mode("grayscale"))
        row.addWidget(self.btn_mode_gray)

        row.addStretch(1)

        self.capability_badge = QLabel("")
        self.capability_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        if capability is not None:
            self.capability_badge.setText(capability.badge_label)
            self.capability_badge.setToolTip(
                f"RGB: {capability.rgb_support} | Grayscale: {capability.grayscale_support}\n"
                f"{capability.conversion_behavior}"
            )
            if capability.tool_id == "grayscale_conversion":
                self.capability_badge.setObjectName("CapBadgeConvert")
            elif capability.native_rgb:
                self.capability_badge.setObjectName("CapBadgeBoth")
            else:
                self.capability_badge.setObjectName("CapBadgeGray")
        else:
            self.capability_badge.setObjectName("StatusPill")
            self.capability_badge.setText("No Image Loaded")
        row.addWidget(self.capability_badge)

        root.addLayout(row)

        self.notice_label = QLabel("")
        self.notice_label.setObjectName("ConversionNotice")
        self.notice_label.setWordWrap(True)
        self.notice_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Minimum,
        )
        self.notice_label.hide()
        root.addWidget(self.notice_label)

        self._image_state.image_changed.connect(lambda _img, _path: self._sync_state())
        self._image_state.input_mode_changed.connect(lambda _m, _k: self._sync_state())
        self._sync_state()

    def _sync_state(self) -> None:
        has_img = self._image_state.has_image()
        mode = self._image_state.input_mode
        kind = self._image_state.source_kind
        native_file_gray = (
            has_img
            and self._image_state.is_native_grayscale
            and kind != "sample_grayscale"
        )

        self.btn_mode_gray.setEnabled(has_img)
        self.btn_mode_rgb.setEnabled(has_img and not native_file_gray)

        if not has_img:
            self.btn_mode_rgb.setToolTip(
                "Open an image first to switch between RGB and Grayscale input modes"
            )
            self.btn_mode_gray.setToolTip(
                "Open an image first to switch between RGB and Grayscale input modes"
            )
        elif native_file_gray:
            self.btn_mode_rgb.setToolTip(
                "Loaded file is natively 1-channel Grayscale. Open a color image to use RGB mode."
            )
            self.btn_mode_gray.setToolTip("Active 1-channel 2D Grayscale input image")
        else:
            self.btn_mode_rgb.setToolTip("Use 3-channel RGB (BGR) input image")
            self.btn_mode_gray.setToolTip("Use single-channel 2D Grayscale input image")

        for key, btn in (("rgb", self.btn_mode_rgb), ("grayscale", self.btn_mode_gray)):
            btn.setProperty("active", "true" if (has_img and mode == key) else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if self._capability is None:
            if mode == "rgb":
                self.capability_badge.setText("Active: RGB (3 ch)")
            elif mode == "grayscale":
                self.capability_badge.setText("Active: Grayscale (1 ch)")
            else:
                self.capability_badge.setText("No Image Loaded")

        notice = ""
        if native_file_gray:
            notice = (
                "Native 1-channel Grayscale file loaded — RGB channels cannot be fabricated; "
                "open a color image to use RGB mode."
            )
        elif self._capability is not None:
            if self._capability.requires_grayscale and mode == "rgb":
                notice = (
                    "RGB image active — this algorithm requires single-channel luminance and will "
                    "explicitly convert RGB → Grayscale (Y = 0.299R + 0.587G + 0.114B) before processing."
                )
            elif self._capability.tool_id == "grayscale_conversion" and mode == "grayscale":
                notice = (
                    "Grayscale image active — input is already 1-channel Grayscale; conversion will "
                    "return a defensive pass-through copy."
                )

        if notice:
            self.notice_label.setText(notice)
            self.notice_label.show()
        else:
            self.notice_label.clear()
            self.notice_label.hide()
