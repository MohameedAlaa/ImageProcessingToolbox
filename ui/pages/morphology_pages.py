"""Dedicated GUI tool pages for Morphological Operations (Dilation & Erosion)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.morphology import (
    closing,
    dilation,
    erosion,
    morphological_gradient,
    opening,
    structuring_element,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.image_viewer import ImageViewer


class StructuringElementPreview(QFrame):
    """Compact visual grid preview of the active morphological structuring element."""

    _SHAPE_LABELS: dict[str, str] = {
        "rect": "Rectangular (All Ones)",
        "ellipse": "Elliptical",
        "cross": "Cross",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KernelCard")
        self.setMinimumWidth(0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Structuring Element Preview")
        title.setObjectName("SectionTitle")
        title.setWordWrap(True)
        header.addWidget(title, stretch=1)

        self._dtype_badge = QLabel("CV_8U")
        self._dtype_badge.setObjectName("DivisorBadge")
        header.addWidget(self._dtype_badge)
        layout.addLayout(header)

        self._canvas_label = QLabel()
        self._canvas_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas_label.setMinimumHeight(112)
        self._canvas_label.setMinimumWidth(0)
        layout.addWidget(self._canvas_label)

        self._summary_label = QLabel("")
        self._summary_label.setObjectName("MonoValue")
        self._summary_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

    def set_structuring_element(
        self,
        se: np.ndarray,
        shape: str,
        anchor: tuple[int, int] | None = None,
    ) -> None:
        """Render binary structuring element cells and highlight origin/anchor cleanly."""
        rows, cols = se.shape
        ones = int(np.count_nonzero(se))
        total = int(se.size)
        ax, ay = anchor if anchor is not None else (cols // 2, rows // 2)

        max_dim = max(rows, cols)
        cell_px = max(4, min(14, 108 // max(1, max_dim)))
        width_px = cols * cell_px + 1
        height_px = rows * cell_px + 1

        pixmap = QPixmap(width_px, height_px)
        pixmap.fill(QColor("#0F141E"))
        painter = QPainter(pixmap)
        pen = QPen(QColor("#243046"))
        pen.setWidth(1)
        painter.setPen(pen)

        active_color = QColor("#4F8BFF")
        anchor_color = QColor("#F59E0B")
        inactive_color = QColor("#151C28")
        for r in range(rows):
            for c in range(cols):
                if r == ay and c == ax:
                    fill = anchor_color
                else:
                    fill = active_color if se[r, c] > 0 else inactive_color
                painter.fillRect(c * cell_px + 1, r * cell_px + 1, cell_px - 1, cell_px - 1, fill)
                painter.drawRect(c * cell_px, r * cell_px, cell_px, cell_px)
        painter.end()

        self._canvas_label.setPixmap(pixmap)
        shape_name = self._SHAPE_LABELS.get(shape, shape)
        self._summary_label.setText(
            f"{cols}×{rows} {shape_name} · {ones}/{total} active · Anchor=({ax},{ay})"
        )


class _MorphologyBasePage(BaseToolPage):
    """Shared workspace for Morphological Dilation and Erosion."""

    def __init__(
        self,
        tool_id: str,
        title: str,
        subtitle: str,
        module: Any,
        processed_title: str,
        academic_info: dict[str, str],
        image_state: ImageState,
        parent: QWidget | None = None,
        source_file: str = "02_median_dilation_erosion.cpp",
    ) -> None:
        self._module = module
        self._last_details: dict[str, object] | None = None

        super().__init__(
            tool_id=tool_id,
            title=title,
            subtitle=subtitle,
            source_file=source_file,
            image_state=image_state,
            academic_info=academic_info,
            has_parameters=True,
            default_save_name=f"{tool_id}.png",
            processed_title=processed_title,
            parent=parent,
        )
        self.clear_no_params_notice()

        # ---- Left Secondary Stage Viewer: Intermediate Binary Input (T=128) ----
        self.binary_stage_frame = QFrame()
        self.binary_stage_frame.setMinimumHeight(185)
        bin_layout = QHBoxLayout(self.binary_stage_frame)
        bin_layout.setContentsMargins(0, 0, 0, 0)
        bin_layout.setSpacing(10)

        self.binary_viewer = ImageViewer(
            "Binary Input (Thresholded)",
            "Grayscale → THRESH_BINARY (T=128) passed into morphology",
            show_zoom_pill=False,
            compact_header=True,
        )
        bin_layout.addWidget(self.binary_viewer, stretch=1)
        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.binary_stage_frame, stretch=2)

        # ---- Right Inspector: Pipeline Mode, Threshold, & Structuring Element ----
        mode_card = QFrame()
        mode_card.setObjectName("MatrixCell")
        mode_card.setMinimumWidth(0)
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.setContentsMargins(10, 8, 10, 8)
        mode_layout.setSpacing(6)
        mode_layout.addWidget(QLabel("Pipeline Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.setMinimumWidth(0)
        self.mode_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode_combo.addItem("Academic Binary (T → Morph)", structuring_element.MODE_BINARY)
        self.mode_combo.addItem("Grayscale Morphology", structuring_element.MODE_GRAYSCALE)
        mode_layout.addWidget(self.mode_combo)
        self._mode_note = QLabel(
            "Lab pipeline: Grayscale -> Binary Threshold (128) -> 9x9 Structuring Element."
        )
        self._mode_note.setObjectName("MutedText")
        self._mode_note.setWordWrap(True)
        self._mode_note.setMinimumWidth(0)
        self._mode_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        mode_layout.addWidget(self._mode_note)
        self.controls_layout.addWidget(mode_card)

        # Binary Threshold Card
        self.thresh_card = QFrame()
        self.thresh_card.setObjectName("MatrixCell")
        self.thresh_card.setMinimumWidth(0)
        thresh_layout = QVBoxLayout(self.thresh_card)
        thresh_layout.setContentsMargins(10, 8, 10, 8)
        thresh_layout.setSpacing(6)

        t_head = QHBoxLayout()
        t_head.addWidget(QLabel("Binary Threshold (T):"))
        t_head.addStretch(1)
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setValue(structuring_element.DEFAULT_THRESHOLD)
        t_head.addWidget(self.threshold_spin)
        thresh_layout.addLayout(t_head)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(structuring_element.DEFAULT_THRESHOLD)
        thresh_layout.addWidget(self.threshold_slider)

        self._thresh_rule_lbl = QLabel("Rule: gray > 50 → 255, gray <= 50 → 0")
        self._thresh_rule_lbl.setObjectName("MutedText")
        self._thresh_rule_lbl.setWordWrap(True)
        self._thresh_rule_lbl.setMinimumWidth(0)
        self._thresh_rule_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        thresh_layout.addWidget(self._thresh_rule_lbl)

        self.legacy_preset_button = QPushButton(
            f"Legacy Demo: T={structuring_element.LEGACY_DEMO_THRESHOLD}"
        )
        self.legacy_preset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.legacy_preset_button.setMinimumWidth(0)
        self.legacy_preset_button.setToolTip("Earlier PixelLab demo threshold (Lab 16/17 default is 128).")
        self.legacy_preset_button.clicked.connect(
            lambda: self.threshold_spin.setValue(structuring_element.LEGACY_DEMO_THRESHOLD)
        )
        thresh_layout.addWidget(self.legacy_preset_button)
        self.controls_layout.addWidget(self.thresh_card)

        # Structuring Element Card
        se_card = QFrame()
        se_card.setObjectName("MatrixCell")
        se_card.setMinimumWidth(0)
        se_layout = QVBoxLayout(se_card)
        se_layout.setContentsMargins(10, 8, 10, 8)
        se_layout.setSpacing(8)

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("SE Shape:"))
        shape_row.addStretch(1)
        self.shape_combo = QComboBox()
        self.shape_combo.addItem("Rectangular (Ones)", "rect")
        self.shape_combo.addItem("Elliptical", "ellipse")
        self.shape_combo.addItem("Cross", "cross")
        shape_row.addWidget(self.shape_combo)
        se_layout.addLayout(shape_row)

        dims_row = QHBoxLayout()
        dims_row.setSpacing(6)
        dims_row.addWidget(QLabel("Width:"))
        self.se_width_spin = QSpinBox()
        self.se_width_spin.setRange(1, 21)
        self.se_width_spin.setSingleStep(2)
        self.se_width_spin.setValue(structuring_element.DEFAULT_SE_WIDTH)
        self.se_width_spin.setMaximumWidth(64)
        dims_row.addWidget(self.se_width_spin)

        dims_row.addWidget(QLabel("Height:"))
        self.se_height_spin = QSpinBox()
        self.se_height_spin.setRange(1, 21)
        self.se_height_spin.setSingleStep(2)
        self.se_height_spin.setValue(structuring_element.DEFAULT_SE_HEIGHT)
        self.se_height_spin.setMaximumWidth(64)
        dims_row.addWidget(self.se_height_spin)
        dims_row.addStretch(1)
        se_layout.addLayout(dims_row)

        anchor_row = QHBoxLayout()
        anchor_row.setSpacing(6)
        anchor_row.addWidget(QLabel("Anchor X:"))
        self.anchor_x_spin = QSpinBox()
        self.anchor_x_spin.setRange(-1, 20)
        self.anchor_x_spin.setValue(-1)
        self.anchor_x_spin.setToolTip("Origin X inside SE (-1 = centered at width // 2)")
        self.anchor_x_spin.setMaximumWidth(64)
        anchor_row.addWidget(self.anchor_x_spin)
        anchor_row.addWidget(QLabel("Y:"))
        self.anchor_y_spin = QSpinBox()
        self.anchor_y_spin.setRange(-1, 20)
        self.anchor_y_spin.setValue(-1)
        self.anchor_y_spin.setToolTip("Origin Y inside SE (-1 = centered at height // 2)")
        self.anchor_y_spin.setMaximumWidth(64)
        anchor_row.addWidget(self.anchor_y_spin)
        anchor_row.addStretch(1)
        se_layout.addLayout(anchor_row)

        self.controls_layout.addWidget(se_card)

        self.se_preview = StructuringElementPreview()
        self.controls_layout.addWidget(self.se_preview)
        self.controls_layout.addStretch(1)

        self.anchor_x_spin.valueChanged.connect(lambda _v: self._on_se_changed())
        self.anchor_y_spin.valueChanged.connect(lambda _v: self._on_se_changed())

        # Wire Signals
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.threshold_slider.valueChanged.connect(self._on_thresh_slider)
        self.threshold_spin.valueChanged.connect(self._on_thresh_spin)
        self.shape_combo.currentIndexChanged.connect(self._on_se_changed)
        self.se_width_spin.valueChanged.connect(self._on_se_changed)
        self.se_height_spin.valueChanged.connect(self._on_se_changed)

        self._refresh_se_preview()
        self._update_academic_params()

    def _current_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def _current_shape(self) -> str:
        return str(self.shape_combo.currentData())

    def _refresh_se_preview(self) -> None:
        w = self.se_width_spin.value()
        h = self.se_height_spin.value()
        shape = self._current_shape()
        se = structuring_element.build_structuring_element(w, h, shape)
        self.se_preview.set_structuring_element(se, shape)

    def _update_academic_params(self) -> None:
        mode = self._current_mode()
        w = self.se_width_spin.value()
        h = self.se_height_spin.value()
        shape = self._current_shape()
        t = self.threshold_spin.value()
        if mode == structuring_element.MODE_BINARY:
            self._thresh_rule_lbl.setText(f"Rule: gray > {t} → 255, gray <= {t} → 0")
            self.academic_panel.set_parameters(
                f"Mode = Binary (T={t}), SE = {w}×{h} {shape} (CV_8U)"
            )
        else:
            self._thresh_rule_lbl.setText("Binary threshold bypassed in Grayscale Morphology mode.")
            self.academic_panel.set_parameters(
                f"Mode = Extended Grayscale, SE = {w}×{h} {shape} (CV_8U)"
            )

    def _on_mode_changed(self) -> None:
        is_binary = self._current_mode() == structuring_element.MODE_BINARY
        self.threshold_slider.setEnabled(is_binary)
        self.threshold_spin.setEnabled(is_binary)
        if not is_binary:
            self.binary_viewer.clear()
        self._update_academic_params()
        self.schedule_auto_run(10)

    def _on_thresh_slider(self, value: int) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(value)
        self.threshold_spin.blockSignals(False)
        self._update_academic_params()
        self.schedule_auto_run(60)

    def _on_thresh_spin(self, value: int) -> None:
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(value)
        self.threshold_slider.blockSignals(False)
        self._update_academic_params()
        self.schedule_auto_run(10)

    def _on_se_changed(self) -> None:
        self._refresh_se_preview()
        self._update_academic_params()
        self.schedule_auto_run(10)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_details = None
        if image is None:
            self.binary_viewer.clear()
        else:
            self.binary_viewer.clear()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self._current_mode(),
            self.threshold_spin.value(),
            self.se_width_spin.value(),
            self.se_height_spin.value(),
            self._current_shape(),
        )

    def reset_parameters(self) -> None:
        for widget in (
            self.mode_combo,
            self.threshold_slider,
            self.threshold_spin,
            self.shape_combo,
            self.se_width_spin,
            self.se_height_spin,
        ):
            widget.blockSignals(True)
        try:
            self.mode_combo.setCurrentIndex(0)
            self.threshold_slider.setValue(structuring_element.DEFAULT_THRESHOLD)
            self.threshold_spin.setValue(structuring_element.DEFAULT_THRESHOLD)
            self.shape_combo.setCurrentIndex(0)
            self.se_width_spin.setValue(structuring_element.DEFAULT_SE_WIDTH)
            self.se_height_spin.setValue(structuring_element.DEFAULT_SE_HEIGHT)
        finally:
            for widget in (
                self.mode_combo,
                self.threshold_slider,
                self.threshold_spin,
                self.shape_combo,
                self.se_width_spin,
                self.se_height_spin,
            ):
                widget.blockSignals(False)
        self.threshold_slider.setEnabled(True)
        self.threshold_spin.setEnabled(True)
        self._refresh_se_preview()
        self._update_academic_params()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        info: dict[str, str] = {
            "Pipeline Mode": "Academic Binary" if self._current_mode() == "binary" else "Extended Grayscale",
            "Structuring Element": f"{self.se_width_spin.value()} × {self.se_height_spin.value()} {self._current_shape()}",
            "Origin / Anchor": str(self._resolved_anchor()),
        }
        if self._current_mode() == structuring_element.MODE_BINARY:
            info["Binary Threshold"] = f"T = {self.threshold_spin.value()} (THRESH_BINARY)"
        if self._last_details is not None:
            fg_b = self._last_details.get("foreground_before")
            fg_a = self._last_details.get("foreground_after")
            if fg_b is not None and fg_a is not None:
                delta = int(fg_a) - int(fg_b)
                sign = "+" if delta > 0 else ""
                info["Foreground Area"] = f"{int(fg_b):,} → {int(fg_a):,} px ({sign}{delta:,})"
        return info

    def _resolved_anchor(self) -> tuple[int, int]:
        w = self.se_width_spin.value()
        h = self.se_height_spin.value()
        ax = min(self.anchor_x_spin.value(), w - 1) if self.anchor_x_spin.value() >= 0 else -1
        ay = min(self.anchor_y_spin.value(), h - 1) if self.anchor_y_spin.value() >= 0 else -1
        return structuring_element.validate_anchor(ax, ay, w, h)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Run morphological operation and update binary intermediate preview + SE anchor."""
        w = self.se_width_spin.value()
        h = self.se_height_spin.value()
        ax = min(self.anchor_x_spin.value(), w - 1) if self.anchor_x_spin.value() >= 0 else -1
        ay = min(self.anchor_y_spin.value(), h - 1) if self.anchor_y_spin.value() >= 0 else -1
        details = self._module.apply_detailed(
            image,
            threshold=self.threshold_spin.value(),
            kernel_width=w,
            kernel_height=h,
            shape=self._current_shape(),
            mode=self._current_mode(),
            anchor_x=ax,
            anchor_y=ay,
        )
        self._last_details = details
        se = details.get("structuring_element")
        if isinstance(se, np.ndarray):
            self.se_preview.set_structuring_element(se, self._current_shape(), anchor=details.get("anchor"))  # type: ignore[arg-type]
        bin_img = details.get("binary_image")
        if isinstance(bin_img, np.ndarray):
            self.binary_viewer.set_image(bin_img)
        else:
            self.binary_viewer.clear()
        self._update_academic_params()
        return details["output_image"]  # type: ignore[return-value]


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL DILATION
# SEARCH TAG: PX:GUI:MORPHOLOGY:DILATION
# CONNECTED OPERATION: PX:MORPHOLOGY:DILATION
# PURPOSE: Binary threshold (T=50) + 9x9 structuring element dilation & stage previews.
# ============================================================
class DilationPage(_MorphologyBasePage):
    """Morphological Dilation workstation page."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="dilation",
            title="Morphological Dilation",
            subtitle="Threshold grayscale to binary (T=128) and expand white foreground with a 9×9 structuring element.",
            module=dilation,
            processed_title="Dilated Output",
            academic_info={
                "overview": (
                    "Thresholds the grayscale image into binary foreground (pixel > 128 → 255) and applies "
                    "cv2.dilate using a 9×9 all-ones CV_8U structuring element."
                ),
                "concept": (
                    "Hit / Fit / Miss: Dilation uses the Hit rule — outputting 255 whenever at least one "
                    "SE pixel matches foreground (Miss outputs 0 when zero pixels match). "
                    "This expands object boundaries, bridges narrow gaps, and fills small interior dark holes."
                ),
                "formula": (
                    "Binary: B(y, x) = 255 if gray(y, x) > 128 else 0\n"
                    "(B ⊕ SE)(y, x) = max_{(i, j) ∈ SE} B(y + i, x + j)\n"
                    "Academic Default: T = 128, SE = np.ones((9, 9), CV_8U) (Legacy Demo preset T = 50)"
                ),
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect (CV_8U)",
                "output": "Expanded binary foreground mask showing enlarged bright regions and filled gaps.",
            },
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL OPENING (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:OPENING
# CONNECTED OPERATION: PX:MORPHOLOGY:OPENING
# ============================================================
class OpeningPage(_MorphologyBasePage):
    """Morphological Opening: (A ⊖ B) ⊕ B."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="opening",
            title="Morphological Opening",
            subtitle="Erode then dilate: (A ⊖ B) ⊕ B removes small foreground specks while preserving object size.",
            module=opening,
            processed_title="Opened Output",
            academic_info={
                "overview": "Applies Erosion followed by Dilation using the same configurable Structuring Element and anchor.",
                "concept": (
                    "Fit: SE matches all pixels -> Erosion keeps pixel. Hit: SE matches at least one pixel -> Dilation sets pixel. "
                    "Miss: no match. Opening eliminates small bright noise/protrusions without shrinking larger objects."
                ),
                "formula": "A ○ B = (A ⊖ B) ⊕ B",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Cleaned binary/grayscale image with small isolated specks removed.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL CLOSING (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:CLOSING
# CONNECTED OPERATION: PX:MORPHOLOGY:CLOSING
# ============================================================
class ClosingPage(_MorphologyBasePage):
    """Morphological Closing: (A ⊕ B) ⊖ B."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="closing",
            title="Morphological Closing",
            subtitle="Dilate then erode: (A ⊕ B) ⊖ B fills small dark holes and narrow gaps while preserving object size.",
            module=closing,
            processed_title="Closed Output",
            academic_info={
                "overview": "Applies Dilation followed by Erosion using the same configurable Structuring Element and anchor.",
                "concept": (
                    "Fit / Hit / Miss rules: Dilation bridges narrow breaks and fills interior holes (Hit), "
                    "then Erosion restores outer object boundaries (Fit)."
                ),
                "formula": "A ● B = (A ⊕ B) ⊖ B",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Smoothed binary/grayscale objects with small interior holes and gaps filled.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL GRADIENT (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:GRADIENT
# CONNECTED OPERATION: PX:MORPHOLOGY:GRADIENT
# ============================================================
class MorphologicalGradientPage(_MorphologyBasePage):
    """Morphological Gradient: (A ⊕ B) - (A ⊖ B)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="morphological_gradient",
            title="Morphological Gradient",
            subtitle="Extract morphological boundaries via (A ⊕ B) − (A ⊖ B) with configurable SE and anchor.",
            module=morphological_gradient,
            processed_title="Morphological Gradient",
            academic_info={
                "overview": "Subtracts the eroded image from the dilated image to highlight sharp intensity transitions and object boundaries.",
                "concept": (
                    "Dilation expands object boundaries outward (Hit); Erosion shrinks them inward (Fit). "
                    "Their difference isolates a clean boundary band whose thickness is controlled by SE size."
                ),
                "formula": "G = (A ⊕ B) − (A ⊖ B)",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Boundary/edge contour map highlighting object outlines.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL EROSION
# SEARCH TAG: PX:GUI:MORPHOLOGY:EROSION
# CONNECTED OPERATION: PX:MORPHOLOGY:EROSION
# PURPOSE: Binary threshold (T=50) + 9x9 structuring element erosion & stage previews.
# ============================================================
class ErosionPage(_MorphologyBasePage):
    """Morphological Erosion workstation page."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="erosion",
            title="Morphological Erosion",
            subtitle="Threshold grayscale to binary (T=128) and shrink white foreground with a 9×9 structuring element.",
            module=erosion,
            processed_title="Eroded Output",
            academic_info={
                "overview": (
                    "Thresholds the grayscale image into binary foreground (pixel > 128 → 255) and applies "
                    "cv2.erode using a 9×9 all-ones CV_8U structuring element (separate src2.jpg reference)."
                ),
                "concept": (
                    "Fit / Hit / Miss: Erosion uses the Fit rule — outputting 255 only when every SE pixel "
                    "matches foreground (otherwise Miss/partial match outputs 0). "
                    "This strips boundary pixels, removes isolated bright specks smaller than the SE, and breaks thin bridges."
                ),
                "formula": (
                    "Binary: B(y, x) = 255 if gray(y, x) > 128 else 0\n"
                    "(B ⊖ SE)(y, x) = min_{(i, j) ∈ SE} B(y + i, x + j)\n"
                    "Academic Default: T = 128, SE = np.ones((9, 9), CV_8U) (Legacy Demo preset T = 50)"
                ),
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect (CV_8U)",
                "output": "Shrunk binary foreground mask with boundary noise and small isolated specks removed.",
            },
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL OPENING (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:OPENING
# CONNECTED OPERATION: PX:MORPHOLOGY:OPENING
# ============================================================
class OpeningPage(_MorphologyBasePage):
    """Morphological Opening: (A ⊖ B) ⊕ B."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="opening",
            title="Morphological Opening",
            subtitle="Erode then dilate: (A ⊖ B) ⊕ B removes small foreground specks while preserving object size.",
            module=opening,
            processed_title="Opened Output",
            academic_info={
                "overview": "Applies Erosion followed by Dilation using the same configurable Structuring Element and anchor.",
                "concept": (
                    "Fit: SE matches all pixels -> Erosion keeps pixel. Hit: SE matches at least one pixel -> Dilation sets pixel. "
                    "Miss: no match. Opening eliminates small bright noise/protrusions without shrinking larger objects."
                ),
                "formula": "A ○ B = (A ⊖ B) ⊕ B",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Cleaned binary/grayscale image with small isolated specks removed.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL CLOSING (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:CLOSING
# CONNECTED OPERATION: PX:MORPHOLOGY:CLOSING
# ============================================================
class ClosingPage(_MorphologyBasePage):
    """Morphological Closing: (A ⊕ B) ⊖ B."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="closing",
            title="Morphological Closing",
            subtitle="Dilate then erode: (A ⊕ B) ⊖ B fills small dark holes and narrow gaps while preserving object size.",
            module=closing,
            processed_title="Closed Output",
            academic_info={
                "overview": "Applies Dilation followed by Erosion using the same configurable Structuring Element and anchor.",
                "concept": (
                    "Fit / Hit / Miss rules: Dilation bridges narrow breaks and fills interior holes (Hit), "
                    "then Erosion restores outer object boundaries (Fit)."
                ),
                "formula": "A ● B = (A ⊕ B) ⊖ B",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Smoothed binary/grayscale objects with small interior holes and gaps filled.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )


# ============================================================
# PIXELLAB GUI TOOL: MORPHOLOGICAL GRADIENT (W11)
# SEARCH TAG: PX:GUI:MORPHOLOGY:GRADIENT
# CONNECTED OPERATION: PX:MORPHOLOGY:GRADIENT
# ============================================================
class MorphologicalGradientPage(_MorphologyBasePage):
    """Morphological Gradient: (A ⊕ B) - (A ⊖ B)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="morphological_gradient",
            title="Morphological Gradient",
            subtitle="Extract morphological boundaries via (A ⊕ B) − (A ⊖ B) with configurable SE and anchor.",
            module=morphological_gradient,
            processed_title="Morphological Gradient",
            academic_info={
                "overview": "Subtracts the eroded image from the dilated image to highlight sharp intensity transitions and object boundaries.",
                "concept": (
                    "Dilation expands object boundaries outward (Hit); Erosion shrinks them inward (Fit). "
                    "Their difference isolates a clean boundary band whose thickness is controlled by SE size."
                ),
                "formula": "G = (A ⊕ B) − (A ⊖ B)",
                "parameters": "Mode = Binary (T=128), SE = 9×9 rect, Anchor = Center (-1, -1)",
                "output": "Boundary/edge contour map highlighting object outlines.",
            },
            image_state=image_state,
            parent=parent,
            source_file="Lecture W11 (pp. 4–5)",
        )
