"""Dedicated GUI tool pages for Segmentation (LoG Edge-Based & Threshold-Based)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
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
from operations.segmentation import (
    huffman_compression,
    iterative_thresholding,
    log_segmentation,
    region_growing,
    threshold_segmentation,
)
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


# ============================================================
# PIXELLAB GUI TOOL: ITERATIVE GLOBAL THRESHOLDING (W12)
# SEARCH TAG: PX:GUI:SEGMENTATION:ITERATIVE_THRESHOLDING
# ============================================================
class IterativeThresholdingPage(BaseToolPage):
    """Lecture W12 Iterative Global Thresholding with iteration history."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="iterative_thresholding",
            title="Iterative Global Thresholding",
            subtitle="Automatically converge on global threshold T = 0.5 · (μ1 + μ2) until |T_new − T| ≤ ΔT.",
            source_file="Lecture W12 (p. 1)",
            image_state=image_state,
            academic_info={
                "overview": "Partitions pixels into G1 (> T) and G2 (≤ T), updates T = 0.5·(μ1 + μ2) until convergence, and outputs the binary mask.",
                "concept": "Lecture W12 p.1 example: 5×5 matrix starts at T0=157 -> μ1=203, μ2=88 -> T1=146 -> T2=146 (Δ=0, STOP).",
                "formula": "G1 = {f(x,y) > T},  G2 = {f(x,y) ≤ T}\nT_new = 0.5 · (μ1 + μ2)\nStop when |T_new − T| ≤ ΔT (or empty group)",
                "parameters": "Initial T = Auto (Image Mean), ΔT = 0.50",
                "output": "Converged binary segmentation mask plus full per-iteration T, μ1, μ2 history.",
            },
            has_parameters=True,
            default_save_name="iterative_threshold.png",
            processed_title="Converged Binary Mask",
            parent=parent,
        )
        self.clear_no_params_notice()

        card = QFrame()
        card.setObjectName("MatrixCell")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        self.auto_init_check = QCheckBox("Auto Initial Threshold (Image Mean)")
        self.auto_init_check.setChecked(True)
        lay.addWidget(self.auto_init_check)

        t_row = QHBoxLayout()
        t_row.addWidget(QLabel("Manual Initial T:"))
        self.init_t_spin = QSpinBox()
        self.init_t_spin.setRange(0, 255)
        self.init_t_spin.setValue(128)
        self.init_t_spin.setEnabled(False)
        t_row.addWidget(self.init_t_spin)
        lay.addLayout(t_row)

        dt_row = QHBoxLayout()
        dt_row.addWidget(QLabel("Convergence ΔT:"))
        self.delta_spin = QDoubleSpinBox()
        self.delta_spin.setRange(0.0, 10.0)
        self.delta_spin.setSingleStep(0.1)
        self.delta_spin.setDecimals(2)
        self.delta_spin.setValue(iterative_thresholding.DEFAULT_DELTA_T)
        dt_row.addWidget(self.delta_spin)
        lay.addLayout(dt_row)

        self.controls_layout.addWidget(card)

        self._history_label = QLabel("Run operation to view iteration convergence history.")
        self._history_label.setObjectName("MonoValue")
        self._history_label.setWordWrap(True)
        self.controls_layout.addWidget(self._history_label)
        self.controls_layout.addStretch(1)

        self.auto_init_check.toggled.connect(self._on_auto_toggled)
        self.init_t_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())
        self.delta_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())

    def _on_auto_toggled(self, checked: bool) -> None:
        self.init_t_spin.setEnabled(not checked)
        self.schedule_auto_run()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.auto_init_check.isChecked(), self.init_t_spin.value(), round(self.delta_spin.value(), 2))

    def reset_parameters(self) -> None:
        self.auto_init_check.setChecked(True)
        self.init_t_spin.setValue(128)
        self.delta_spin.setValue(iterative_thresholding.DEFAULT_DELTA_T)
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_details:
            return {}
        d = self._last_details
        return {
            "Initial T": f"{d['initial_threshold']:.2f}",
            "Final T": f"{d['final_threshold']:.2f}",
            "Iterations": f"{d['iterations']} ({d['stop_reason']})",
            "Foreground": f"{d['foreground_ratio']:.1%}",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        init_t = None if self.auto_init_check.isChecked() else float(self.init_t_spin.value())
        det = iterative_thresholding.apply_detailed(
            image,
            initial_threshold=init_t,
            delta_t=float(self.delta_spin.value()),
        )
        self._last_details = det
        lines = [
            f"T0={det['initial_threshold']:.2f} → T_final={det['final_threshold']:.2f} "
            f"({det['iterations']} iters, {det['stop_reason']})"
        ]
        for entry in det["history"][:6]:
            lines.append(
                f"#{entry['iteration']}: T={entry['threshold']:.1f}, μ1={entry['m1']:.1f}, "
                f"μ2={entry['m2']:.1f} → {entry['new_threshold']:.1f}"
            )
        self._history_label.setText("\n".join(lines))
        return det["output_image"]


# ============================================================
# PIXELLAB GUI TOOL: REGION GROWING SEGMENTATION (W12)
# SEARCH TAG: PX:GUI:SEGMENTATION:REGION_GROWING
# ============================================================
class RegionGrowingPage(BaseToolPage):
    """Lecture W12 Region Growing Segmentation (4-way connectivity default)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="region_growing",
            title="Region Growing",
            subtitle="Grow a connected region from (Seed X, Seed Y) using 4-way connectivity and intensity tolerance.",
            source_file="Lecture W12 (p. 2)",
            image_state=image_state,
            academic_info={
                "overview": "Starts at seed pixel (Seed X, Seed Y) and admits connected neighbors matching the similarity criterion.",
                "concept": "Lecture W12 default uses 4-way connectivity and |candidate − seed_intensity| ≤ tolerance (click input image to pick seed!).",
                "formula": "Admit q if |I(q) − I(seed)| ≤ tolerance  (4-connectivity default)",
                "parameters": f"Connectivity = 4-way, Tolerance = {region_growing.DEFAULT_TOLERANCE}",
                "output": "Binary region mask highlighting all pixels connected to the seed within tolerance.",
            },
            has_parameters=True,
            default_save_name="region_growing.png",
            processed_title="Grown Region Mask",
            parent=parent,
        )
        self.clear_no_params_notice()

        card = QFrame()
        card.setObjectName("MatrixCell")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        seed_grid = QGridLayout()
        seed_grid.addWidget(QLabel("Seed X (Col):"), 0, 0)
        self.seed_x_spin = QSpinBox()
        self.seed_x_spin.setRange(0, 0)
        seed_grid.addWidget(self.seed_x_spin, 0, 1)
        seed_grid.addWidget(QLabel("Seed Y (Row):"), 1, 0)
        self.seed_y_spin = QSpinBox()
        self.seed_y_spin.setRange(0, 0)
        seed_grid.addWidget(self.seed_y_spin, 1, 1)
        lay.addLayout(seed_grid)

        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Tolerance (T):"))
        self.tol_spin = QSpinBox()
        self.tol_spin.setRange(0, 255)
        self.tol_spin.setValue(region_growing.DEFAULT_TOLERANCE)
        tol_row.addWidget(self.tol_spin)
        lay.addLayout(tol_row)

        conn_row = QHBoxLayout()
        conn_row.addWidget(QLabel("Connectivity:"))
        self.conn_combo = QComboBox()
        self.conn_combo.setMinimumWidth(0)
        self.conn_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.conn_combo.setMinimumContentsLength(10)
        self.conn_combo.addItem("4-Way (Lecture Default)", "4")
        self.conn_combo.addItem("8-Way", "8")
        conn_row.addWidget(self.conn_combo, stretch=1)
        lay.addLayout(conn_row)

        crit_row = QHBoxLayout()
        crit_row.addWidget(QLabel("Rule:"))
        self.crit_combo = QComboBox()
        self.crit_combo.setMinimumWidth(0)
        self.crit_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.crit_combo.setMinimumContentsLength(10)
        self.crit_combo.addItem("|candidate − seed| ≤ T (Default)", region_growing.CRITERION_SEED)
        self.crit_combo.addItem("|candidate − neighbor| ≤ T (W12 p.2)", region_growing.CRITERION_NEIGHBOR)
        crit_row.addWidget(self.crit_combo, stretch=1)
        lay.addLayout(crit_row)

        self.controls_layout.addWidget(card)

        self._stats_label = QLabel("Click the input image to pick a seed or run Region Growing.")
        self._stats_label.setObjectName("MonoValue")
        self._stats_label.setWordWrap(True)
        self._stats_label.setMinimumWidth(0)
        self._stats_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls_layout.addWidget(self._stats_label)
        self.controls_layout.addStretch(1)

        self.comparison_canvas.original_viewer.pixel_clicked.connect(self._on_seed_clicked)
        self.seed_x_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())
        self.seed_y_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())
        self.tol_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())
        self.conn_combo.currentIndexChanged.connect(lambda _i: self.schedule_auto_run())
        self.crit_combo.currentIndexChanged.connect(lambda _i: self.schedule_auto_run())

    def _on_seed_clicked(self, row: int, col: int) -> None:
        self.seed_x_spin.blockSignals(True)
        self.seed_y_spin.blockSignals(True)
        try:
            self.seed_x_spin.setValue(max(0, min(col, self.seed_x_spin.maximum())))
            self.seed_y_spin.setValue(max(0, min(row, self.seed_y_spin.maximum())))
        finally:
            self.seed_x_spin.blockSignals(False)
            self.seed_y_spin.blockSignals(False)
        self.schedule_auto_run(10)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_details = None
        self.seed_x_spin.blockSignals(True)
        self.seed_y_spin.blockSignals(True)
        try:
            if image is None:
                self.seed_x_spin.setRange(0, 0)
                self.seed_y_spin.setRange(0, 0)
            else:
                rows, cols = image.shape[:2]
                self.seed_x_spin.setRange(0, cols - 1)
                self.seed_y_spin.setRange(0, rows - 1)
                self.seed_x_spin.setValue(cols // 2)
                self.seed_y_spin.setValue(rows // 2)
        finally:
            self.seed_x_spin.blockSignals(False)
            self.seed_y_spin.blockSignals(False)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.seed_x_spin.value(),
            self.seed_y_spin.value(),
            self.tol_spin.value(),
            self.conn_combo.currentData(),
            self.crit_combo.currentData(),
        )

    def reset_parameters(self) -> None:
        self.tol_spin.setValue(region_growing.DEFAULT_TOLERANCE)
        self.conn_combo.setCurrentIndex(0)
        self.crit_combo.setCurrentIndex(0)
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_details:
            return {}
        d = self._last_details
        return {
            "Seed": f"({d['seed_x']}, {d['seed_y']}) = {d['seed_intensity']}",
            "Connectivity": f"{d['connectivity']}-way",
            "Tolerance": str(d["tolerance"]),
            "Region Size": f"{d['region_size']:,} px ({d['region_ratio']:.1%})",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        det = region_growing.apply_detailed(
            image,
            seed_x=self.seed_x_spin.value(),
            seed_y=self.seed_y_spin.value(),
            tolerance=self.tol_spin.value(),
            connectivity=str(self.conn_combo.currentData()),
            criterion=str(self.crit_combo.currentData()),
        )
        self._last_details = det
        self._stats_label.setText(
            f"Seed ({det['seed_x']}, {det['seed_y']}) intensity = {det['seed_intensity']}\n"
            f"Region Size: {det['region_size']:,} / {det['total_pixels']:,} px ({det['region_ratio']:.1%})"
        )
        return det["output_image"]


# ============================================================
# PIXELLAB GUI TOOL: HUFFMAN COMPRESSION WORKBENCH (W12)
# SEARCH TAG: PX:GUI:SEGMENTATION:HUFFMAN_COMPRESSION
# ============================================================
class HuffmanCompressionPage(BaseToolPage):
    """Lecture W12 Image Compression Workbench (Real Huffman Lossless + Optional Quantization Demo)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="huffman_compression",
            title="Huffman Compression Workbench",
            subtitle="Real deterministic Huffman lossless encoder/decoder with bitstream, CRC32, L_avg, CR, RMSE & PSNR.",
            source_file="Lecture W12 (pp. 4–5)",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Builds a deterministic Huffman codebook from pixel probabilities, serializes a complete binary "
                    "PXHF bitstream with metadata + CRC32, decodes it back, and verifies exact pixel reconstruction."
                ),
                "concept": (
                    "Lecture W12 p.5 example: counts {10:36, 50:90, 75:54, 100:270, 180:90, 200:360} -> "
                    "L_avg = 2.2 bits/symbol, CR_theoretical = 8 / 2.2 ≈ 3.636. "
                    "Optional Educational Quantization Extension demonstrates non-zero RMSE/finite PSNR."
                ),
                "formula": (
                    "L_avg = Σ p_i · len(code_i)\n"
                    "CR_theoretical = 8 / L_avg,   CR_actual = original_bytes / artifact_bytes\n"
                    "RMSE = sqrt(mean((I − I_rec)²)),   PSNR = 20 · log10(255 / RMSE)"
                ),
                "parameters": "Mode = Lossless Huffman (Exact W12)",
                "output": "Decoded reconstructed image (exact match for Lossless Huffman: RMSE = 0, PSNR = ∞).",
            },
            has_parameters=True,
            default_save_name="huffman_reconstructed.png",
            processed_title="Decoded Reconstruction",
            parent=parent,
        )
        self.clear_no_params_notice()

        card = QFrame()
        card.setObjectName("MatrixCell")
        card.setMinimumWidth(0)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.setMinimumWidth(0)
        self.mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mode_combo.setMinimumContentsLength(10)
        self.mode_combo.addItem("Lossless Huffman (Exact W12)", huffman_compression.MODE_LOSSLESS_HUFFMAN)
        self.mode_combo.addItem("Educational Quantization Extension", huffman_compression.MODE_QUANTIZATION_EXT)
        mode_row.addWidget(self.mode_combo, stretch=1)
        lay.addLayout(mode_row)

        q_row = QHBoxLayout()
        q_row.addWidget(QLabel("Quantization Step:"))
        self.q_step_spin = QSpinBox()
        self.q_step_spin.setMinimumWidth(0)
        self.q_step_spin.setMaximumWidth(86)
        self.q_step_spin.setRange(2, 64)
        self.q_step_spin.setSingleStep(2)
        self.q_step_spin.setValue(16)
        self.q_step_spin.setEnabled(False)
        q_row.addStretch(1)
        q_row.addWidget(self.q_step_spin)
        lay.addLayout(q_row)

        self.lecture_btn = QPushButton("Verify W12 Preset (L_avg=2.2, CR≈3.63)")
        self.lecture_btn.setToolTip("Verify Lecture W12 Example (L_avg = 2.2, CR ≈ 3.63)")
        self.lecture_btn.setMinimumWidth(0)
        self.lecture_btn.clicked.connect(self._verify_lecture_example)
        lay.addWidget(self.lecture_btn)

        self.controls_layout.addWidget(card)

        self._metrics_label = QLabel("Run operation to encode, decode, and inspect Huffman metrics.")
        self._metrics_label.setObjectName("MonoValue")
        self._metrics_label.setWordWrap(True)
        self._metrics_label.setMinimumWidth(0)
        self._metrics_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls_layout.addWidget(self._metrics_label)
        self.controls_layout.addStretch(1)

        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.q_step_spin.valueChanged.connect(lambda _v: self.schedule_auto_run())

    def _on_mode_changed(self) -> None:
        is_ext = self.mode_combo.currentData() == huffman_compression.MODE_QUANTIZATION_EXT
        self.q_step_spin.setEnabled(is_ext)
        self.schedule_auto_run(10)

    def _verify_lecture_example(self) -> None:
        ex = huffman_compression.run_lecture_huffman_example()
        cb_str = ", ".join(f"{k}:{v}" for k, v in sorted(ex["codebook"].items()))
        self._metrics_label.setText(
            f"Lecture W12 Example (900 px, 6 symbols):\n"
            f"L_avg = {ex['l_avg']:.4f} bits/symbol · CR_th = {ex['cr_theoretical']:.4f}×\n"
            f"CR_actual = {ex['cr_actual']:.3f}× ({ex['compressed_bytes']}B / {ex['original_bytes']}B)\n"
            f"RMSE = {ex['metrics']['rmse']:.4f} · PSNR = ∞ (Exact Lossless)\n"
            f"Codebook: {cb_str}"
        )

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.mode_combo.currentData(), self.q_step_spin.value())

    def reset_parameters(self) -> None:
        self.mode_combo.setCurrentIndex(0)
        self.q_step_spin.setValue(16)
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_details:
            return {}
        d = self._last_details
        psnr_str = "∞ (Exact Lossless)" if d["identical"] else f"{d['psnr']:.2f} dB"
        return {
            "L_avg": f"{d['l_avg']:.4f} bits/symbol",
            "CR Theoretical": f"{d['cr_theoretical']:.4f}×",
            "CR Actual": f"{d['cr_actual']:.4f}× ({d['compressed_bytes']:,} / {d['original_bytes']:,} B)",
            "RMSE": f"{d['rmse']:.4f}",
            "PSNR": psnr_str,
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        det = huffman_compression.apply_detailed(
            image,
            mode=str(self.mode_combo.currentData()),
            quantization_step=self.q_step_spin.value(),
        )
        self._last_details = det
        psnr_str = "∞ (Exact Lossless)" if det["identical"] else f"{det['psnr']:.2f} dB"
        top_codes = ", ".join(
            f"{k}:{det['codebook'][k]}"
            for k, _ in sorted(det["counts"].items(), key=lambda kv: -kv[1])[:6]
        )
        self._metrics_label.setText(
            f"L_avg = {det['l_avg']:.4f} bits/sym · CR_th = {det['cr_theoretical']:.3f}× · CR_act = {det['cr_actual']:.3f}×\n"
            f"Size: {det['original_bytes']:,} B → {det['compressed_bytes']:,} B ({det['bitstream_bits']:,} bits)\n"
            f"RMSE = {det['rmse']:.4f} · PSNR = {psnr_str}\n"
            f"Top Codes: {top_codes}"
        )
        return det["output_image"]
