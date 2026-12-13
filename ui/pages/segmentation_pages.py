"""Dedicated GUI tool pages for Segmentation (LoG Edge-Based & Threshold-Based)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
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
from operations.segmentation import log_segmentation, threshold_segmentation
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.kernel_view import KernelMatrixView


# ============================================================
# PIXELLAB GUI TOOL: LOG EDGE-BASED SEGMENTATION
# SEARCH TAG: PX:GUI:SEGMENTATION:LOG
# CONNECTED OPERATION: PX:SEGMENTATION:LOG
# PURPOSE: Display 5x5 LoG kernel (sum=0), Academic CV_8UC1 vs Signed Polarity mode & edge map.
# ============================================================
class LoGSegmentationPage(BaseToolPage):
    """5x5 Laplacian-of-Gaussian edge-based segmentation workstation page."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="log_segmentation",
            title="LoG Edge-Based Segmentation",
            subtitle="Convolve grayscale with the 5×5 Laplacian-of-Gaussian kernel (center +16, sum = 0).",
            source_file="01_edge_threshold_segmentation.cpp",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Convolves grayscale intensity with a fixed 5×5 Laplacian-of-Gaussian (LoG) kernel (sum = 0). "
                    "Note: the reference C++ snippet computes filter2D(..., CV_8UC1) + NORM_MINMAX to visualize an edge map "
                    "rather than producing labeled connected-component regions."
                ),
                "concept": (
                    "LoG combines Gaussian smoothing suppression of high-frequency noise with second-derivative "
                    "isotropic edge localization. In CV_8UC1 Academic Reference mode, negative zero-crossing lobes "
                    "saturate to 0 before normalization; switching to Signed Polarity View (CV_32F) centers 0 at 128 so "
                    "both negative (<128) and positive (>128) lobes remain visible."
                ),
                "formula": (
                    "K_LoG (5×5, sum = 0):\n"
                    "  [ 0,  0, -1,  0,  0]\n"
                    "  [ 0, -1, -2, -1,  0]\n"
                    "  [-1, -2, 16, -2, -1]\n"
                    "  [ 0, -1, -2, -1,  0]\n"
                    "  [ 0,  0, -1,  0,  0]\n"
                    "Academic: normalize(filter2D(gray, CV_8UC1, K_LoG), 0, 255, NORM_MINMAX)"
                ),
                "parameters": "Kernel = 5×5 LoG (sum=0, center=+16), Mode = Academic Reference (CV_8UC1)",
                "output": (
                    "Edge-response boundary map isolating rapid intensity transitions; signed mode maps negative lobes "
                    "below 128, flat zero response to 128, and positive peaks above 128."
                ),
            },
            has_parameters=True,
            default_save_name="log_edge_segmentation.png",
            processed_title="LoG Edge Response",
            parent=parent,
        )
        self.clear_no_params_notice()

        mode_card = QFrame()
        mode_card.setObjectName("MatrixCell")
        mode_card.setMinimumWidth(0)
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.setContentsMargins(10, 8, 10, 8)
        mode_layout.setSpacing(6)
        mode_layout.addWidget(QLabel("Response Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.setMinimumWidth(0)
        self.mode_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode_combo.addItem(
            "Academic (CV_8UC1 + Min-Max)",
            log_segmentation.MODE_ACADEMIC,
        )
        self.mode_combo.addItem(
            "Signed Polarity (CV_32F, 0 = 128)",
            log_segmentation.MODE_SIGNED,
        )
        mode_layout.addWidget(self.mode_combo)

        self._mode_note = QLabel("")
        self._mode_note.setObjectName("MutedText")
        self._mode_note.setWordWrap(True)
        self._mode_note.setMinimumWidth(0)
        self._mode_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        mode_layout.addWidget(self._mode_note)
        self.controls_layout.addWidget(mode_card)

        self.kernel_view = KernelMatrixView(
            title="LoG 5×5 Kernel (Sum = 0)",
            matrix=log_segmentation.RAW_KERNEL,
            divisor=None,
            precision=0,
        )
        self.controls_layout.addWidget(self.kernel_view)

        self._kernel_meta = QLabel("Sum = 0 · Center = +16 · Symmetric 5×5 (C++ CV_32F)")
        self._kernel_meta.setObjectName("MonoValue")
        self._kernel_meta.setWordWrap(True)
        self._kernel_meta.setMinimumWidth(0)
        self._kernel_meta.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.controls_layout.addWidget(self._kernel_meta)
        self.controls_layout.addStretch(1)

        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._sync_mode_readouts()

    def _current_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def _sync_mode_readouts(self) -> None:
        mode = self._current_mode()
        if mode == log_segmentation.MODE_ACADEMIC:
            self._mode_note.setText(
                "C++ reference pipeline: filter2D(CV_8UC1) saturates negative values to 0 before NORM_MINMAX (0..255)."
            )
            self.academic_panel.set_parameters(
                "Kernel = 5×5 LoG (sum=0, center=+16), Mode = Academic Reference (CV_8UC1)"
            )
        else:
            self._mode_note.setText(
                "Extended CV_32F inspection: maps 0 -> 128 mid-gray, negative lobes -> 1..127, positive -> 129..255."
            )
            self.academic_panel.set_parameters(
                "Kernel = 5×5 LoG (sum=0, center=+16), Mode = Signed Polarity (CV_32F)"
            )

    def _on_mode_changed(self) -> None:
        self._sync_mode_readouts()
        self.schedule_auto_run(10)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self._current_mode(),)

    def reset_parameters(self) -> None:
        self.mode_combo.blockSignals(True)
        try:
            self.mode_combo.setCurrentIndex(0)
        finally:
            self.mode_combo.blockSignals(False)
        self._sync_mode_readouts()
        self.schedule_auto_run(10)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_details = None

    def get_diagnostics(self) -> dict[str, str]:
        info: dict[str, str] = {
            "Kernel": "5×5 LoG (center +16, sum = 0)",
            "Mode": (
                "Academic Reference (CV_8UC1)"
                if self._current_mode() == log_segmentation.MODE_ACADEMIC
                else "Signed Polarity (CV_32F)"
            ),
        }
        if self._last_details is not None:
            info["Signed Range (CV_32F)"] = (
                f"[{self._last_details['min_response']:.1f}, {self._last_details['max_response']:.1f}]"
            )
            info["Negative / Positive Pixels"] = (
                f"{int(self._last_details['negative_count']):,} neg / {int(self._last_details['positive_count']):,} pos"
            )
        return info

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:SEGMENTATION:LOG in Academic CV_8UC1 or Signed Polarity mode."""
        details = log_segmentation.apply_detailed(image, mode=self._current_mode())
        self._last_details = details
        self._sync_mode_readouts()
        return details["output_image"]  # type: ignore[return-value]


# ============================================================
# PIXELLAB GUI TOOL: THRESHOLD-BASED SEGMENTATION
# SEARCH TAG: PX:GUI:SEGMENTATION:THRESHOLD
# CONNECTED OPERATION: PX:SEGMENTATION:THRESHOLD
# PURPOSE: Interactive binary threshold slider/spinbox (default 100, reference range 0..200).
# ============================================================
class ThresholdSegmentationPage(BaseToolPage):
    """Global strict-greater-than Threshold-Based Segmentation page."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="threshold_segmentation",
            title="Threshold-Based Segmentation",
            subtitle="Segment grayscale intensities via strict pixel > T -> 255 else 0 (default T = 128).",
            source_file="01_edge_threshold_segmentation.cpp",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Partitions an image into foreground (255) and background (0) using a global threshold T. "
                    "Lab 18 Academic default T = 128 across 0..255 (with Legacy Demo preset T = 100 in 0..200)."
                ),
                "concept": (
                    "Every pixel intensity above the threshold becomes white foreground (255), while intensities less "
                    "than or equal to T become black background (0). Unlike C++ busy-wait trackbar loops, Qt updates "
                    "reactively on slider/spinbox edits."
                ),
                "formula": (
                    "dst(y, x) = 255  if gray(y, x) > T  else  0\n"
                    "Academic Default: T = 128 (0..255); Legacy Demo preset T = 100 (0..200)"
                ),
                "parameters": "Threshold T = 128, Range = Full 0..255",
                "output": "Binary segmentation mask containing strictly {0, 255} values.",
            },
            has_parameters=True,
            default_save_name="threshold_segmentation.png",
            processed_title="Segmented Binary Mask",
            parent=parent,
        )
        self.clear_no_params_notice()

        ctrl_card = QFrame()
        ctrl_card.setObjectName("MatrixCell")
        ctrl_card.setMinimumWidth(0)
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 10, 10, 10)
        ctrl_layout.setSpacing(8)

        head_row = QHBoxLayout()
        head_row.addWidget(QLabel("Threshold (T):"))
        head_row.addStretch(1)
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, threshold_segmentation.EXTENDED_MAX_THRESHOLD)
        self.threshold_spin.setValue(threshold_segmentation.DEFAULT_THRESHOLD)
        head_row.addWidget(self.threshold_spin)
        ctrl_layout.addLayout(head_row)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, threshold_segmentation.EXTENDED_MAX_THRESHOLD)
        self.threshold_slider.setValue(threshold_segmentation.DEFAULT_THRESHOLD)
        ctrl_layout.addWidget(self.threshold_slider)

        self.extend_range_checkbox = QCheckBox("Full range 0–255 (uncheck for legacy 0–200)")
        self.extend_range_checkbox.setChecked(True)
        self.extend_range_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        ctrl_layout.addWidget(self.extend_range_checkbox)

        self.legacy_preset_button = QPushButton(
            f"Legacy Demo: T={threshold_segmentation.LEGACY_DEMO_THRESHOLD} (0–200)"
        )
        self.legacy_preset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.legacy_preset_button.setMinimumWidth(0)
        self.legacy_preset_button.clicked.connect(self._apply_legacy_preset)
        ctrl_layout.addWidget(self.legacy_preset_button)

        self._rule_label = QLabel("")
        self._rule_label.setObjectName("MonoValue")
        self._rule_label.setWordWrap(True)
        self._rule_label.setMinimumWidth(0)
        self._rule_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        ctrl_layout.addWidget(self._rule_label)

        self._coverage_label = QLabel("Foreground Coverage: Run operation to inspect")
        self._coverage_label.setObjectName("MutedText")
        self._coverage_label.setWordWrap(True)
        self._coverage_label.setMinimumWidth(0)
        self._coverage_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        ctrl_layout.addWidget(self._coverage_label)

        self.controls_layout.addWidget(ctrl_card)
        self.controls_layout.addStretch(1)

        self.threshold_slider.valueChanged.connect(self._on_slider_changed)
        self.threshold_spin.valueChanged.connect(self._on_spin_changed)
        self.extend_range_checkbox.toggled.connect(self._on_extend_range_toggled)
        self._sync_readouts()

    def _max_range(self) -> int:
        return (
            threshold_segmentation.EXTENDED_MAX_THRESHOLD
            if self.extend_range_checkbox.isChecked()
            else threshold_segmentation.REFERENCE_MAX_THRESHOLD
        )

    def _sync_readouts(self) -> None:
        t = self.threshold_spin.value()
        max_r = self._max_range()
        range_tag = "Full 0..255" if self.extend_range_checkbox.isChecked() else "Legacy 0..200"
        self._rule_label.setText(f"Rule: pixel > {t} → 255 (white), pixel ≤ {t} → 0 (black)")
        self.academic_panel.set_parameters(f"Threshold T = {t}, Range = {range_tag}")
        if self.threshold_slider.maximum() != max_r:
            self.threshold_slider.blockSignals(True)
            self.threshold_spin.blockSignals(True)
            clamped = min(t, max_r)
            self.threshold_slider.setRange(0, max_r)
            self.threshold_spin.setRange(0, max_r)
            self.threshold_slider.setValue(clamped)
            self.threshold_spin.setValue(clamped)
            self.threshold_slider.blockSignals(False)
            self.threshold_spin.blockSignals(False)

    def _apply_legacy_preset(self) -> None:
        self.extend_range_checkbox.blockSignals(True)
        try:
            self.extend_range_checkbox.setChecked(False)
        finally:
            self.extend_range_checkbox.blockSignals(False)
        self._sync_readouts()
        self.threshold_spin.setValue(threshold_segmentation.LEGACY_DEMO_THRESHOLD)
        self.schedule_auto_run(10)

    def _on_extend_range_toggled(self, _checked: bool) -> None:
        self._sync_readouts()
        self.schedule_auto_run(10)

    def _on_slider_changed(self, value: int) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(value)
        self.threshold_spin.blockSignals(False)
        self._sync_readouts()
        self.schedule_auto_run(60)

    def _on_spin_changed(self, value: int) -> None:
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(value)
        self.threshold_slider.blockSignals(False)
        self._sync_readouts()
        self.schedule_auto_run(10)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_details = None
        if image is None:
            self._coverage_label.setText("Foreground Coverage: Load an image to segment")
        else:
            self._coverage_label.setText("Foreground Coverage: Pending execution")

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.threshold_spin.value(), self.extend_range_checkbox.isChecked())

    def reset_parameters(self) -> None:
        self.extend_range_checkbox.blockSignals(True)
        self.threshold_slider.blockSignals(True)
        self.threshold_spin.blockSignals(True)
        try:
            self.extend_range_checkbox.setChecked(True)
            ref_max = threshold_segmentation.EXTENDED_MAX_THRESHOLD
            self.threshold_slider.setRange(0, ref_max)
            self.threshold_spin.setRange(0, ref_max)
            self.threshold_slider.setValue(threshold_segmentation.DEFAULT_THRESHOLD)
            self.threshold_spin.setValue(threshold_segmentation.DEFAULT_THRESHOLD)
        finally:
            self.extend_range_checkbox.blockSignals(False)
            self.threshold_slider.blockSignals(False)
            self.threshold_spin.blockSignals(False)
        self._sync_readouts()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        info: dict[str, str] = {
            "Threshold Rule": f"gray > {self.threshold_spin.value()} -> 255 (strict '>')",
            "Slider Range": f"0 – {self._max_range()}",
        }
        if self._last_details is not None:
            fg = int(self._last_details["foreground_pixels"])
            bg = int(self._last_details["background_pixels"])
            pct = float(self._last_details["foreground_ratio"]) * 100.0
            info["Foreground Pixels"] = f"{fg:,} ({pct:.1f}%)"
            info["Background Pixels"] = f"{bg:,} ({100.0 - pct:.1f}%)"
        return info

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:SEGMENTATION:THRESHOLD and refresh foreground/background coverage stats."""
        t = self.threshold_spin.value()
        details = threshold_segmentation.apply_detailed(image, threshold=t)
        self._last_details = details
        pct = float(details["foreground_ratio"]) * 100.0
        fg = int(details["foreground_pixels"])
        total = int(details["total_pixels"])
        self._coverage_label.setText(f"Foreground (> {t}): {fg:,} / {total:,} px ({pct:.1f}%)")
        self._sync_readouts()
        return details["output_image"]  # type: ignore[return-value]
