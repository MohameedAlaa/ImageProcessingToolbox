"""Dedicated GUI tool pages for Histogram Processing (2 operations)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.histogram import (
    contrast_stretching,
    histogram_calculation,
    histogram_equalization,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.histogram_canvas import HistogramCanvas


# ============================================================
# PIXELLAB GUI TOOL: HISTOGRAM CALCULATION
# SEARCH TAG: PX:GUI:HISTOGRAM:CALCULATION
# CONNECTED OPERATION: PX:HISTOGRAM:CALCULATION
# PURPOSE: Display Matplotlib 0..255 bar plot, bin spinbox inspector, and frequency table.
# ============================================================
class HistogramCalculationPage(BaseToolPage):
    """Compute grayscale intensity counts (0..255), plot Matplotlib chart, and inspect bins."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="histogram_calculation",
            title="Histogram Calculation & Bin Inspector",
            subtitle="Compute intensity frequencies across gray levels 0–255 and inspect individual counts.",
            source_file="main (4).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Counts how many pixels fall into each gray intensity level from 0 (black) to 255 (white).",
                "concept": "An image histogram h(g) represents the discrete intensity distribution of a grayscale image.",
                "formula": "h[g] = count of pixels (r, c) where Gray[r, c] == g\nfor g ∈ {0, 1, ..., 255}",
                "parameters": "Inspected Intensity Bin = 128",
                "output": "Bar plot of intensity counts and an interactive table of all non-zero gray levels.",
            },
            has_parameters=True,
            allow_save=True,
            default_save_name="grayscale_histogram_src.png",
            processed_title="Grayscale Image",
            parent=parent,
        )
        self.clear_no_params_notice()
        self._last_hist: np.ndarray | None = None
        self._total_pixels: int = 0

        self.hist_canvas = HistogramCanvas()
        self.hist_canvas.setMinimumHeight(210)
        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.hist_canvas, stretch=2)

        inspect_lbl = QLabel("Inspect Gray Level (0–255):")
        self.controls_layout.addWidget(inspect_lbl)

        inspect_row = QHBoxLayout()
        inspect_row.setSpacing(8)
        self.bin_spin = QSpinBox()
        self.bin_spin.setRange(0, 255)
        self.bin_spin.setValue(128)
        self.bin_spin.valueChanged.connect(self._update_bin_readout)
        inspect_row.addWidget(self.bin_spin)

        self._bin_readout = QLabel("Count: —")
        self._bin_readout.setObjectName("MonoValue")
        self._bin_readout.setWordWrap(True)
        inspect_row.addWidget(self._bin_readout, stretch=1)
        self.controls_layout.addLayout(inspect_row)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Intensity", "Pixel Count", "Share (%)"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setMinimumHeight(140)
        self._table.setMaximumHeight(200)
        self._table.horizontalHeader().setStretchLastSection(True)
        self.controls_layout.addWidget(self._table)

        self.detect_checkbox = QCheckBox("Bright Object Detection (Lab 05)")
        self.detect_checkbox.setChecked(False)
        self.detect_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_checkbox.setToolTip(
            "Highlight pixels >= threshold to 255 while preserving pixels < threshold (Lab 05)."
        )
        self.controls_layout.addWidget(self.detect_checkbox)

        detect_row = QHBoxLayout()
        detect_row.setSpacing(8)
        detect_row.addWidget(QLabel("Threshold:"))
        self.detect_threshold_spin = QSpinBox()
        self.detect_threshold_spin.setRange(0, 255)
        self.detect_threshold_spin.setValue(histogram_calculation.DEFAULT_OBJECT_THRESHOLD)
        self.detect_threshold_spin.setEnabled(False)
        detect_row.addWidget(self.detect_threshold_spin)
        detect_row.addStretch(1)
        self.controls_layout.addLayout(detect_row)

        self._detect_readout = QLabel("")
        self._detect_readout.setObjectName("MutedText")
        self._detect_readout.setWordWrap(True)
        self._detect_readout.setMinimumWidth(0)
        self._detect_readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.controls_layout.addWidget(self._detect_readout)

        self.detect_checkbox.toggled.connect(self._on_detect_changed)
        self.detect_threshold_spin.valueChanged.connect(self._on_detect_changed)

    def _on_detect_changed(self, *_args: object) -> None:
        self.detect_threshold_spin.setEnabled(self.detect_checkbox.isChecked())
        self.processed_viewer.set_title(
            "Bright Object Highlight" if self.detect_checkbox.isChecked() else "Grayscale Image"
        )
        self.schedule_auto_run(10)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.bin_spin.value(),
            self.detect_checkbox.isChecked(),
            self.detect_threshold_spin.value(),
        )

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_hist = None
        self._total_pixels = 0
        self._bin_readout.setText("Count: —")
        self._table.setRowCount(0)
        self.hist_canvas.clear_plot()

    def reset_parameters(self) -> None:
        self.detect_checkbox.blockSignals(True)
        self.detect_threshold_spin.blockSignals(True)
        try:
            self.detect_checkbox.setChecked(False)
            self.detect_threshold_spin.setValue(histogram_calculation.DEFAULT_OBJECT_THRESHOLD)
            self.detect_threshold_spin.setEnabled(False)
        finally:
            self.detect_checkbox.blockSignals(False)
            self.detect_threshold_spin.blockSignals(False)
        self._detect_readout.setText("")
        self.processed_viewer.set_title("Grayscale Image")
        self.bin_spin.setValue(128)
        self._update_bin_readout()
        self.schedule_auto_run(10)

    def _update_bin_readout(self) -> None:
        level = self.bin_spin.value()
        self.academic_panel.set_parameters(f"Inspected Intensity Bin = {level}")
        if self._last_hist is None or self._total_pixels == 0:
            self._bin_readout.setText("Count: —")
            return
        count = int(self._last_hist[level])
        pct = (count / self._total_pixels) * 100.0
        self._bin_readout.setText(f"hist[{level}] = {count:,} px ({pct:.2f}%)")

    def get_diagnostics(self) -> dict[str, str]:
        if self._last_hist is None:
            return {}
        active_bins = int(np.count_nonzero(self._last_hist))
        return {
            "Active Gray Levels": f"{active_bins} / 256",
            "Selected Bin": self._bin_readout.text(),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:HISTOGRAM:CALCULATION, plot Matplotlib bars, and fill bin table."""
        res = histogram_calculation.apply(image)
        self._last_hist = res["histogram"]
        self._total_pixels = res["total_pixels"]

        self.hist_canvas.plot_single(self._last_hist, "Grayscale Histogram (0–255)")
        self._update_bin_readout()

        non_zero = res["non_zero_counts"]
        self._table.setRowCount(len(non_zero))
        for row_idx, (intensity, count) in enumerate(non_zero.items()):
            pct = (count / self._total_pixels) * 100.0 if self._total_pixels else 0.0
            self._table.setItem(row_idx, 0, QTableWidgetItem(str(intensity)))
            self._table.setItem(row_idx, 1, QTableWidgetItem(f"{count:,}"))
            self._table.setItem(row_idx, 2, QTableWidgetItem(f"{pct:.2f}%"))
        if self.detect_checkbox.isChecked():
            det = histogram_calculation.detect_object(
                image, threshold=self.detect_threshold_spin.value()
            )
            self._detect_readout.setText(
                f"Bright pixels (gray >= {det['threshold']}): {det['highlighted_pixels']:,} / {det['total_pixels']:,} "
                f"({det['highlighted_ratio'] * 100.0:.1f}%) — {'object detected' if det['detected'] else 'no object'}"
            )
            return det["output_image"]
        self._detect_readout.setText("")
        return res["gray_image"]


# ============================================================
# PIXELLAB GUI TOOL: HISTOGRAM EQUALIZATION
# SEARCH TAG: PX:GUI:HISTOGRAM:EQUALIZATION
# CONNECTED OPERATION: PX:HISTOGRAM:EQUALIZATION
# PURPOSE: Compare Classic Global HE and CLAHE with YCrCb luminance preservation.
# ============================================================
class HistogramEqualizationPage(BaseToolPage):
    """Apply CLAHE or Classic Global HE on grayscale or YCrCb luminance with histograms."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="histogram_equalization",
            title="Histogram Equalization",
            subtitle="Enhance contrast via CLAHE or Classic Global HE (with YCrCb luminance preservation for RGB).",
            source_file="main (4).cpp",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Supports two contrast enhancement modes: Classic Global Histogram Equalization (original main (4).cpp "
                    "CDF mapping) and CLAHE (Contrast Limited Adaptive Histogram Equalization) with YCrCb color preservation."
                ),
                "concept": (
                    "Global HE stretches contrast using a single whole-image CDF, which can over-brighten uniform backgrounds "
                    "and amplify noise. Adaptive HE (AHE) computes local tile histograms, while CLAHE clips histogram peaks at "
                    "Clip Limit and redistributes excess counts before bilinear tile interpolation. On RGB inputs, equalizing "
                    "only Y in YCrCb enhances luminance contrast while preserving Cr/Cb chrominance without hue distortion."
                ),
                "formula": (
                    "Classic Global HE: s_k = round(255 * sum_{j=0..k} n_j / N)   [cv2.equalizeHist]\n"
                    "CLAHE: Local N x N tile CDF clipped at ClipLimit, bilinearly interpolated\n"
                    "Color Mode: BGR -> YCrCb -> equalize(Y) + preserve(Cr, Cb) -> BGR"
                ),
                "parameters": "Mode = CLAHE, Clip Limit = 2.0, Tile Grid = 8 × 8, Color = YCrCb Luminance",
                "output": "Contrast-enhanced output aligned alongside original image and before/after 256-bin histograms.",
            },
            has_parameters=True,
            allow_save=True,
            default_save_name="equalized.png",
            processed_title="Equalized Output",
            parent=parent,
        )
        self.clear_no_params_notice()
        self._last_result: dict[str, object] | None = None

        self.hist_canvas = HistogramCanvas()
        self.hist_canvas.setMinimumHeight(210)
        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.hist_canvas, stretch=2)

        # ---- Right Inspector: Mode Selection (CLAHE vs Classic Global HE) ----
        mode_card = QFrame()
        mode_card.setObjectName("MatrixCell")
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.setContentsMargins(10, 8, 10, 8)
        mode_layout.setSpacing(6)
        mode_hdr = QLabel("Equalization Mode")
        mode_hdr.setObjectName("SectionTitle")
        mode_layout.addWidget(mode_hdr)

        self.mode_group = QButtonGroup(self)
        self.clahe_radio = QRadioButton("CLAHE — Adaptive Contrast Limited")
        self.clahe_radio.setToolTip(
            "Tile-based local histogram equalization with clip-limit control (reduces over-enhancement)."
        )
        self.classic_radio = QRadioButton("Classic Global HE (Academic C++)")
        self.classic_radio.setToolTip(
            "Original main (4).cpp global CDF equalization using cv2.equalizeHist."
        )
        self.clahe_radio.setChecked(True)
        self.mode_group.addButton(self.clahe_radio, 0)
        self.mode_group.addButton(self.classic_radio, 1)
        mode_layout.addWidget(self.clahe_radio)
        mode_layout.addWidget(self.classic_radio)
        self.controls_layout.addWidget(mode_card)

        # ---- CLAHE Parameters Card ----
        self.clahe_controls_widget = QFrame()
        self.clahe_controls_widget.setObjectName("MatrixCell")
        clahe_layout = QVBoxLayout(self.clahe_controls_widget)
        clahe_layout.setContentsMargins(10, 8, 10, 8)
        clahe_layout.setSpacing(8)

        clip_row = QHBoxLayout()
        clip_row.addWidget(QLabel("Clip Limit:"))
        clip_row.addStretch(1)
        self.clip_limit_spin = QDoubleSpinBox()
        self.clip_limit_spin.setRange(
            histogram_equalization.MIN_CLIP_LIMIT,
            histogram_equalization.MAX_CLIP_LIMIT,
        )
        self.clip_limit_spin.setSingleStep(0.5)
        self.clip_limit_spin.setDecimals(1)
        self.clip_limit_spin.setValue(histogram_equalization.DEFAULT_CLIP_LIMIT)
        clip_row.addWidget(self.clip_limit_spin)
        clahe_layout.addLayout(clip_row)

        self.clip_limit_slider = QSlider(Qt.Orientation.Horizontal)
        self.clip_limit_slider.setRange(
            int(round(histogram_equalization.MIN_CLIP_LIMIT * 10)),
            int(round(histogram_equalization.MAX_CLIP_LIMIT * 10)),
        )
        self.clip_limit_slider.setValue(
            int(round(histogram_equalization.DEFAULT_CLIP_LIMIT * 10))
        )
        clahe_layout.addWidget(self.clip_limit_slider)

        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Tile Grid Size:"))
        grid_row.addStretch(1)
        self.tile_grid_spin = QSpinBox()
        self.tile_grid_spin.setRange(
            histogram_equalization.MIN_TILE_GRID_SIZE,
            histogram_equalization.MAX_TILE_GRID_SIZE,
        )
        self.tile_grid_spin.setSingleStep(1)
        self.tile_grid_spin.setValue(histogram_equalization.DEFAULT_TILE_GRID_SIZE)
        grid_row.addWidget(self.tile_grid_spin)
        clahe_layout.addLayout(grid_row)

        self.tile_grid_slider = QSlider(Qt.Orientation.Horizontal)
        self.tile_grid_slider.setRange(
            histogram_equalization.MIN_TILE_GRID_SIZE,
            histogram_equalization.MAX_TILE_GRID_SIZE,
        )
        self.tile_grid_slider.setValue(histogram_equalization.DEFAULT_TILE_GRID_SIZE)
        clahe_layout.addWidget(self.tile_grid_slider)

        self.tile_grid_readout = QLabel(
            f"{histogram_equalization.DEFAULT_TILE_GRID_SIZE} × "
            f"{histogram_equalization.DEFAULT_TILE_GRID_SIZE} tiles"
        )
        self.tile_grid_readout.setObjectName("MonoValue")
        clahe_layout.addWidget(self.tile_grid_readout)
        self.controls_layout.addWidget(self.clahe_controls_widget)

        # ---- Color Handling Card ----
        color_card = QFrame()
        color_card.setObjectName("MatrixCell")
        color_layout = QVBoxLayout(color_card)
        color_layout.setContentsMargins(10, 8, 10, 8)
        color_layout.setSpacing(6)

        self.preserve_color_checkbox = QCheckBox("Preserve Color via YCrCb Luminance")
        self.preserve_color_checkbox.setChecked(True)
        color_layout.addWidget(self.preserve_color_checkbox)

        self._color_note_label = QLabel(
            "Load an image to configure YCrCb color luminance vs grayscale handling."
        )
        self._color_note_label.setObjectName("MutedText")
        self._color_note_label.setWordWrap(True)
        color_layout.addWidget(self._color_note_label)
        self.controls_layout.addWidget(color_card)

        self._summary_label = QLabel("Run operation to compare original and equalized histograms.")
        self._summary_label.setObjectName("MutedText")
        self._summary_label.setWordWrap(True)
        self.controls_layout.addWidget(self._summary_label)
        self.controls_layout.addStretch(1)

        # Signal wiring
        self.mode_group.idClicked.connect(lambda _id: self._on_params_changed())
        self.clip_limit_spin.valueChanged.connect(self._on_clip_spin_changed)
        self.clip_limit_slider.valueChanged.connect(self._on_clip_slider_changed)
        self.tile_grid_spin.valueChanged.connect(self._on_tile_spin_changed)
        self.tile_grid_slider.valueChanged.connect(self._on_tile_slider_changed)
        self.preserve_color_checkbox.toggled.connect(lambda _chk: self._on_params_changed())

        self._sync_color_handling_state(None)
        self._refresh_param_ui()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.current_mode(),
            round(self.clip_limit_spin.value(), 2),
            self.tile_grid_spin.value(),
            self.preserve_color_checkbox.isChecked(),
        )

    def current_mode(self) -> str:
        """Return ``'clahe'`` or ``'classic'`` based on the active mode radio button."""
        return (
            histogram_equalization.MODE_CLASSIC
            if self.classic_radio.isChecked()
            else histogram_equalization.MODE_CLAHE
        )

    def _on_clip_spin_changed(self, value: float) -> None:
        self.clip_limit_slider.blockSignals(True)
        self.clip_limit_slider.setValue(int(round(value * 10)))
        self.clip_limit_slider.blockSignals(False)
        self._on_params_changed()

    def _on_clip_slider_changed(self, slider_val: int) -> None:
        self.clip_limit_spin.blockSignals(True)
        self.clip_limit_spin.setValue(slider_val / 10.0)
        self.clip_limit_spin.blockSignals(False)
        self._on_params_changed()

    def _on_tile_spin_changed(self, value: int) -> None:
        self.tile_grid_slider.blockSignals(True)
        self.tile_grid_slider.setValue(value)
        self.tile_grid_slider.blockSignals(False)
        self.tile_grid_readout.setText(f"{value} × {value} tiles")
        self._on_params_changed()

    def _on_tile_slider_changed(self, value: int) -> None:
        self.tile_grid_spin.blockSignals(True)
        self.tile_grid_spin.setValue(value)
        self.tile_grid_spin.blockSignals(False)
        self.tile_grid_readout.setText(f"{value} × {value} tiles")
        self._on_params_changed()

    def _sync_color_handling_state(self, image: np.ndarray | None) -> None:
        if image is None:
            self.preserve_color_checkbox.setEnabled(True)
            self._color_note_label.setText(
                "Equalizes Y luminance only (Cr/Cb preserved) on RGB inputs to prevent hue shift; "
                "uncheck for Academic Grayscale."
            )
            return
        if image.ndim == 2:
            self.preserve_color_checkbox.setEnabled(False)
            self._color_note_label.setText(
                "Grayscale input — single intensity channel equalized directly."
            )
        else:
            self.preserve_color_checkbox.setEnabled(True)
            self._color_note_label.setText(
                "Equalizes Y luminance only (Cr/Cb preserved) to prevent RGB hue shift; "
                "uncheck for Academic Grayscale."
            )

    def _refresh_param_ui(self) -> None:
        mode = self.current_mode()
        is_clahe = mode == histogram_equalization.MODE_CLAHE
        self.clahe_controls_widget.setEnabled(is_clahe)
        self.processed_viewer.set_title(
            "Equalized Output (CLAHE)" if is_clahe else "Equalized Output (Classic)"
        )
        img = self._image_state.get_image()
        if img is not None and img.ndim == 2:
            color_str = "Grayscale (1 ch)"
        elif self.preserve_color_checkbox.isChecked():
            color_str = "YCrCb Luminance (RGB color preserved)"
        else:
            color_str = "Academic Grayscale (RGB -> Gray)"

        if is_clahe:
            param_text = (
                f"Mode = CLAHE, Clip Limit = {self.clip_limit_spin.value():.1f}, "
                f"Tile Grid = {self.tile_grid_spin.value()} × {self.tile_grid_spin.value()}, "
                f"Color = {color_str}"
            )
        else:
            param_text = f"Mode = Classic Global HE (cv2.equalizeHist), Color = {color_str}"
        self.academic_panel.set_parameters(param_text)

    def _on_params_changed(self) -> None:
        self._refresh_param_ui()
        self.schedule_auto_run()

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_result = None
        self.hist_canvas.clear_plot("Run operation to compare original vs equalized histograms")
        self._summary_label.setText("Run operation to compare original and equalized histograms.")
        self._sync_color_handling_state(image)
        self._refresh_param_ui()

    def reset_parameters(self) -> None:
        """Restore CLAHE default parameters (Clip 2.0, 8x8 tiles, Preserve Color ON)."""
        self.clahe_radio.setChecked(True)
        self.clip_limit_spin.blockSignals(True)
        self.clip_limit_slider.blockSignals(True)
        self.clip_limit_spin.setValue(histogram_equalization.DEFAULT_CLIP_LIMIT)
        self.clip_limit_slider.setValue(
            int(round(histogram_equalization.DEFAULT_CLIP_LIMIT * 10))
        )
        self.clip_limit_spin.blockSignals(False)
        self.clip_limit_slider.blockSignals(False)

        self.tile_grid_spin.blockSignals(True)
        self.tile_grid_slider.blockSignals(True)
        self.tile_grid_spin.setValue(histogram_equalization.DEFAULT_TILE_GRID_SIZE)
        self.tile_grid_slider.setValue(histogram_equalization.DEFAULT_TILE_GRID_SIZE)
        self.tile_grid_spin.blockSignals(False)
        self.tile_grid_slider.blockSignals(False)
        self.tile_grid_readout.setText(
            f"{histogram_equalization.DEFAULT_TILE_GRID_SIZE} × "
            f"{histogram_equalization.DEFAULT_TILE_GRID_SIZE} tiles"
        )

        self.preserve_color_checkbox.blockSignals(True)
        self.preserve_color_checkbox.setChecked(True)
        self.preserve_color_checkbox.blockSignals(False)
        self._sync_color_handling_state(self._image_state.get_image())
        self._refresh_param_ui()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        mode = self.current_mode()
        diag: dict[str, str] = {
            "Selected Mode": (
                "CLAHE (Adaptive Contrast Limited)"
                if mode == histogram_equalization.MODE_CLAHE
                else "Classic Global HE (cv2.equalizeHist)"
            ),
            "Histogram Summary": self._summary_label.text(),
        }
        if mode == histogram_equalization.MODE_CLAHE:
            diag["CLAHE Clip Limit"] = f"{self.clip_limit_spin.value():.1f}"
            diag["CLAHE Tile Grid"] = (
                f"{self.tile_grid_spin.value()} × {self.tile_grid_spin.value()}"
            )
        if self._last_result is not None:
            metrics = self._last_result["metrics"]  # type: ignore[index]
            ch_mode = self._last_result["color_handling"]
            diag["Color Handling"] = (
                "YCrCb Luminance (Cr/Cb preserved)"
                if ch_mode == "ycrcb_luminance"
                else "Grayscale (1 ch)"
            )
            diag["Luminance Mean"] = (
                f"{metrics['mean_before']:.1f} -> {metrics['mean_after']:.1f}"
            )
            diag["Contrast Std Dev"] = (
                f"{metrics['std_before']:.1f} -> {metrics['std_after']:.1f}"
            )
            diag["Active Bins"] = (
                f"{metrics['active_bins_before']} -> {metrics['active_bins_after']} / 256"
            )
        return diag

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:HISTOGRAM:EQUALIZATION and plot before/after histograms."""
        mode = self.current_mode()
        clip_limit = self.clip_limit_spin.value()
        tile_grid = self.tile_grid_spin.value()
        preserve_color = self.preserve_color_checkbox.isChecked()
        self._refresh_param_ui()

        res = histogram_equalization.apply(
            image,
            mode=mode,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid,
            preserve_color=preserve_color,
        )
        self._last_result = res

        if res["color_handling"] == "ycrcb_luminance":
            orig_title = "Original Luminance (Y)"
            eq_title = (
                "CLAHE Luminance (Y)"
                if mode == histogram_equalization.MODE_CLAHE
                else "Classic Luminance (Y)"
            )
        else:
            orig_title = "Original Grayscale"
            eq_title = (
                "CLAHE Grayscale"
                if mode == histogram_equalization.MODE_CLAHE
                else "Classic Grayscale"
            )

        self.hist_canvas.plot_comparison(
            res["original_histogram"],
            res["equalized_histogram"],
            orig_title=orig_title,
            eq_title=eq_title,
        )

        m = res["metrics"]
        self._summary_label.setText(
            f"Mode: {mode.upper()}  ·  Mean: {m['mean_before']:.1f} → {m['mean_after']:.1f}  ·  "
            f"Std: {m['std_before']:.1f} → {m['std_after']:.1f}  ·  "
            f"Bins: {m['active_bins_before']} → {m['active_bins_after']}"
        )
        return res["equalized_image"]


# ============================================================
# PIXELLAB GUI TOOL: PIECEWISE-LINEAR CONTRAST STRETCHING (W6)
# SEARCH TAG: PX:GUI:HISTOGRAM:CONTRAST_STRETCHING
# CONNECTED OPERATION: PX:HISTOGRAM:CONTRAST_STRETCHING
# PURPOSE: Piecewise-linear contrast stretching with 3 slopes, transfer curve & histograms.
# ============================================================
class ContrastStretchingPage(BaseToolPage):
    """Lecture W6 Piecewise-Linear Contrast Stretching with transfer function and histograms."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_result: dict[str, object] | None = None
        super().__init__(
            tool_id="contrast_stretching",
            title="Contrast Stretching (Piecewise)",
            subtitle="Remap intensities across 3 linear segments (r1, r2, s1, s2, L) with transfer function & histograms.",
            source_file="Lecture W6 (pp. 1–3)",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Expands a known input intensity range [r1, r2] into a wider output range [s1, s2] "
                    "using three piecewise-linear segments with slopes α, β, and γ."
                ),
                "concept": (
                    "Preferred when the target intensity band is known. Lecture W6 example: "
                    "3-bit (L=8) image with r1=3, r2=5, s1=2, s2=6 yields α=0.667, β=2.0, γ=0.5."
                ),
                "formula": (
                    "α = s1 / r1,  β = (s2 - s1) / (r2 - r1),  γ = (L - 1 - s2) / (L - 1 - r2)\n"
                    "s = α·r  [0 ≤ r ≤ r1]\n"
                    "s = β·(r - r1) + s1  [r1 < r ≤ r2]\n"
                    "s = γ·(r - r2) + s2  [r2 < r ≤ L - 1]"
                ),
                "parameters": "L = 256, r1 = 70, r2 = 180, s1 = 20, s2 = 235",
                "output": "Contrast-stretched grayscale image paired with input/output histograms and piecewise slopes.",
            },
            has_parameters=True,
            allow_save=True,
            default_save_name="contrast_stretched.png",
            processed_title="Contrast Stretched",
            parent=parent,
        )
        self.clear_no_params_notice()

        self.comparison_canvas.setMinimumHeight(225)
        self.hist_canvas = HistogramCanvas()
        self.hist_canvas.setMinimumHeight(180)
        self.hist_canvas.setMaximumHeight(230)
        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.hist_canvas, stretch=2)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("MatrixCell")
        ctrl_card.setMinimumWidth(0)
        ctrl_lay = QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(8, 8, 8, 8)
        ctrl_lay.setSpacing(6)

        l_row = QHBoxLayout()
        l_row.addWidget(QLabel("Levels (L):"))
        self.levels_spin = QSpinBox()
        self.levels_spin.setMinimumWidth(0)
        self.levels_spin.setRange(2, 256)
        self.levels_spin.setValue(contrast_stretching.DEFAULT_LEVELS)
        l_row.addWidget(self.levels_spin)
        ctrl_lay.addLayout(l_row)

        bp_row1 = QHBoxLayout()
        bp_row1.addWidget(QLabel("r1:"))
        self.r1_spin = QSpinBox()
        self.r1_spin.setMinimumWidth(0)
        self.r1_spin.setRange(0, 255)
        self.r1_spin.setValue(contrast_stretching.DEFAULT_R1)
        bp_row1.addWidget(self.r1_spin, stretch=1)
        bp_row1.addWidget(QLabel("r2:"))
        self.r2_spin = QSpinBox()
        self.r2_spin.setMinimumWidth(0)
        self.r2_spin.setRange(0, 255)
        self.r2_spin.setValue(contrast_stretching.DEFAULT_R2)
        bp_row1.addWidget(self.r2_spin, stretch=1)
        ctrl_lay.addLayout(bp_row1)

        bp_row2 = QHBoxLayout()
        bp_row2.addWidget(QLabel("s1:"))
        self.s1_spin = QSpinBox()
        self.s1_spin.setMinimumWidth(0)
        self.s1_spin.setRange(0, 255)
        self.s1_spin.setValue(contrast_stretching.DEFAULT_S1)
        bp_row2.addWidget(self.s1_spin, stretch=1)
        bp_row2.addWidget(QLabel("s2:"))
        self.s2_spin = QSpinBox()
        self.s2_spin.setMinimumWidth(0)
        self.s2_spin.setRange(0, 255)
        self.s2_spin.setValue(contrast_stretching.DEFAULT_S2)
        bp_row2.addWidget(self.s2_spin, stretch=1)
        ctrl_lay.addLayout(bp_row2)

        preset_row = QHBoxLayout()
        self.lecture_btn = QPushButton("W6 Preset (L=8, 3,5→2,6)")
        self.lecture_btn.setToolTip("Lecture W6 Preset (L=8, r1=3, r2=5, s1=2, s2=6)")
        self.lecture_btn.setMinimumWidth(0)
        self.lecture_btn.clicked.connect(self._apply_lecture_preset)
        preset_row.addWidget(self.lecture_btn)
        ctrl_lay.addLayout(preset_row)

        self.controls_layout.addWidget(ctrl_card)

        self._slopes_label = QLabel("Run operation to compute piecewise slopes α, β, γ and transfer LUT.")
        self._slopes_label.setObjectName("MonoValue")
        self._slopes_label.setWordWrap(True)
        self._slopes_label.setMinimumWidth(0)
        self._slopes_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls_layout.addWidget(self._slopes_label)
        self.controls_layout.addStretch(1)

        self.levels_spin.valueChanged.connect(self._on_levels_changed)
        for sp in (self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
            sp.valueChanged.connect(self._on_bp_changed)

    def _on_levels_changed(self, levels: int) -> None:
        max_l = max(1, levels - 1)
        for sp in (self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
            sp.blockSignals(True)
            sp.setRange(0, max_l)
            if sp.value() > max_l:
                sp.setValue(max_l)
            sp.blockSignals(False)
        self._on_bp_changed()

    def _on_bp_changed(self) -> None:
        if self.r1_spin.value() > self.r2_spin.value():
            self.r2_spin.blockSignals(True)
            self.r2_spin.setValue(self.r1_spin.value())
            self.r2_spin.blockSignals(False)
        if self.s1_spin.value() > self.s2_spin.value():
            self.s2_spin.blockSignals(True)
            self.s2_spin.setValue(self.s1_spin.value())
            self.s2_spin.blockSignals(False)
        self.academic_panel.set_parameters(
            f"L={self.levels_spin.value()}, r1={self.r1_spin.value()}, r2={self.r2_spin.value()}, "
            f"s1={self.s1_spin.value()}, s2={self.s2_spin.value()}"
        )
        self.schedule_auto_run()

    def _apply_lecture_preset(self) -> None:
        p = contrast_stretching.LECTURE_PRESET
        for sp in (self.levels_spin, self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
            sp.blockSignals(True)
        try:
            self.levels_spin.setValue(p["levels"])
            max_l = p["levels"] - 1
            for sp in (self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
                sp.setRange(0, max_l)
            self.r1_spin.setValue(p["r1"])
            self.r2_spin.setValue(p["r2"])
            self.s1_spin.setValue(p["s1"])
            self.s2_spin.setValue(p["s2"])
        finally:
            for sp in (self.levels_spin, self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
                sp.blockSignals(False)
        self._on_bp_changed()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.levels_spin.value(),
            self.r1_spin.value(),
            self.r2_spin.value(),
            self.s1_spin.value(),
            self.s2_spin.value(),
        )

    def reset_parameters(self) -> None:
        for sp in (self.levels_spin, self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
            sp.blockSignals(True)
        try:
            self.levels_spin.setValue(contrast_stretching.DEFAULT_LEVELS)
            for sp in (self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
                sp.setRange(0, 255)
            self.r1_spin.setValue(contrast_stretching.DEFAULT_R1)
            self.r2_spin.setValue(contrast_stretching.DEFAULT_R2)
            self.s1_spin.setValue(contrast_stretching.DEFAULT_S1)
            self.s2_spin.setValue(contrast_stretching.DEFAULT_S2)
        finally:
            for sp in (self.levels_spin, self.r1_spin, self.r2_spin, self.s1_spin, self.s2_spin):
                sp.blockSignals(False)
        self._on_bp_changed()

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_result = None
        self.hist_canvas.clear_plot("Load an image and run Contrast Stretching")

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_result:
            return {}
        r = self._last_result
        return {
            "Levels (L)": str(r["levels"]),
            "Slopes (α / β / γ)": f"{r['alpha']:.4f} / {r['beta']:.4f} / {r['gamma']:.4f}",
            "Breakpoints": f"({r['r1']}, {r['s1']}) → ({r['r2']}, {r['s2']})",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        res = contrast_stretching.apply_detailed(
            image,
            r1=self.r1_spin.value(),
            r2=self.r2_spin.value(),
            s1=self.s1_spin.value(),
            s2=self.s2_spin.value(),
            levels=self.levels_spin.value(),
        )
        self._last_result = res
        self.hist_canvas.plot_contrast_stretching(
            res["original_histogram"],
            res["output_histogram"],
            res["r_values"],
            res["s_float"],
            int(res["levels"]),
        )
        lut_preview = res["lut"].tolist() if res["levels"] <= 16 else f"len={len(res['lut'])}"
        self._slopes_label.setText(
            f"α = {res['alpha']:.4f}  ·  β = {res['beta']:.4f}  ·  γ = {res['gamma']:.4f}\n"
            f"Transfer LUT: {lut_preview}"
        )
        return res["output_image"]
