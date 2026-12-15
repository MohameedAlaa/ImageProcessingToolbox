"""Dedicated GUI tool pages for Intensity Transformations (5 operations)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from core.image_state import ImageState
from operations.intensity import (
    bit_plane_slicing,
    gray_level_slicing,
    logarithmic,
    negative,
    power_gamma,
)
from ui.pages.base_tool_page import BaseToolPage


# ============================================================
# PIXELLAB GUI TOOL: IMAGE NEGATIVE
# SEARCH TAG: PX:GUI:INTENSITY:NEGATIVE
# CONNECTED OPERATION: PX:INTENSITY:NEGATIVE
# PURPOSE: Execute linear negative inversion and display side-by-side comparison.
# ============================================================
class NegativePage(BaseToolPage):
    """Apply linear image negative: Output = 255 - Input."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="negative",
            title="Image Negative",
            subtitle="Invert grayscale pixel intensities using Output = 255 - Input.",
            source_file="main (5).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Produces a photographic negative by subtracting each grayscale pixel from 255.",
                "concept": "Enhances white or gray details embedded in dark regions of an image.",
                "formula": "s = 255 - r",
                "parameters": "L - 1 = 255 (8-bit grayscale)",
                "output": "Dark intensities become bright and bright intensities become dark.",
            },
            has_parameters=False,
            default_save_name="negative.png",
            processed_title="Negative Output",
            parent=parent,
        )
        self.controls_layout.addStretch(1)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:INTENSITY:NEGATIVE and return inverted grayscale output."""
        return negative.apply(image)


# ============================================================
# PIXELLAB GUI TOOL: LOGARITHMIC TRANSFORMATION
# SEARCH TAG: PX:GUI:INTENSITY:LOGARITHMIC
# CONNECTED OPERATION: PX:INTENSITY:LOGARITHMIC
# PURPOSE: Execute log(Input + 1) contrast expansion and display normalized result.
# ============================================================
class LogarithmicPage(BaseToolPage):
    """Apply logarithmic intensity transformation: log(Input + 1) normalized 0..255."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="logarithmic",
            title="Logarithmic Transformation",
            subtitle="Expand dark intensity values using log(Input + 1) normalized to 0–255.",
            source_file="main (5).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Applies natural logarithm to (Input + 1) and rescales the range to [0, 255].",
                "concept": "Compresses wide dynamic ranges by mapping narrow low-intensity values to a wider output span.",
                "formula": "s = log(r + 1)\nOutput = normalize(s, 0, 255, NORM_MINMAX)",
                "parameters": "Offset +1 avoids log(0); min-max normalized to 8-bit",
                "output": "Dark regions gain visibility while high-intensity peaks are compressed.",
            },
            has_parameters=False,
            default_save_name="logarithmic.png",
            processed_title="Logarithmic Output",
            parent=parent,
        )
        self.controls_layout.addStretch(1)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:INTENSITY:LOGARITHMIC and return normalized 8-bit result."""
        return logarithmic.apply(image)


# ============================================================
# PIXELLAB GUI TOOL: POWER TRANSFORMATION (GAMMA)
# SEARCH TAG: PX:GUI:INTENSITY:POWER
# CONNECTED OPERATION: PX:INTENSITY:POWER
# PURPOSE: Capture exponent (default 1.5), update academic panel, and preview output.
# ============================================================
class PowerGammaPage(BaseToolPage):
    """Apply power-law transformation Output = Input ^ 1.5 normalized to 0..255."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="power_gamma",
            title="Power Transformation (Gamma)",
            subtitle="Apply Input ^ exponent (default 1.5) and normalize to 0–255.",
            source_file="main (5).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Raises raw grayscale intensities to the power of 1.5 (configurable) and normalizes to [0, 255].",
                "concept": "Power-law curves with exponent > 1 darken mid-tones and emphasize bright highlights.",
                "formula": "s = r ^ 1.5\nOutput = normalize(s, 0, 255, NORM_MINMAX)",
                "parameters": f"Exponent = {power_gamma.DEFAULT_EXPONENT:.1f}",
                "output": "Darker mid-tones and steeper highlight contrast compared to raw input.",
            },
            has_parameters=True,
            default_save_name="power_gamma.png",
            processed_title="Power Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel("Exponent:"))
        self.exp_spin = QDoubleSpinBox()
        self.exp_spin.setRange(0.1, 5.0)
        self.exp_spin.setSingleStep(0.1)
        self.exp_spin.setValue(power_gamma.DEFAULT_EXPONENT)
        self.exp_spin.valueChanged.connect(self._on_exponent_changed)
        row.addWidget(self.exp_spin)
        row.addStretch(1)
        self.controls_layout.addLayout(row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.gamma_preset_buttons: dict[float, QPushButton] = {}
        for gamma in (0.5, 1.0, 1.5, 2.0):
            btn = QPushButton(f"γ={gamma:g}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumWidth(0)
            btn.setToolTip(f"Set exponent to {gamma:g}")
            btn.clicked.connect(lambda _checked=False, g=gamma: self.exp_spin.setValue(g))
            preset_row.addWidget(btn)
            self.gamma_preset_buttons[gamma] = btn
        self.controls_layout.addLayout(preset_row)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (round(self.exp_spin.value(), 4),)

    def _on_exponent_changed(self, value: float) -> None:
        self.academic_panel.set_parameters(f"Exponent = {value:.2f}")
        self.schedule_auto_run()

    def reset_parameters(self) -> None:
        self.exp_spin.blockSignals(True)
        try:
            self.exp_spin.setValue(power_gamma.DEFAULT_EXPONENT)
        finally:
            self.exp_spin.blockSignals(False)
        self.academic_panel.set_parameters(f"Exponent = {power_gamma.DEFAULT_EXPONENT:.2f}")
        self.schedule_auto_run(10)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Collect exponent value and invoke PX:INTENSITY:POWER."""
        exp = self.exp_spin.value()
        self.academic_panel.set_parameters(f"Exponent = {exp:.2f}")
        return power_gamma.apply(image, exponent=exp)


# ============================================================
# PIXELLAB GUI TOOL: BIT PLANE SLICING
# SEARCH TAG: PX:GUI:INTENSITY:BIT_PLANE
# CONNECTED OPERATION: PX:INTENSITY:BIT_PLANE
# PURPOSE: Select bit mask (default 64) and display binary bit-plane output.
# ============================================================
class BitPlaneSlicingPage(BaseToolPage):
    """Isolate a bit plane via bitwise AND (default mask = 64)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="bit_plane_slicing",
            title="Bit Plane Slicing",
            subtitle="Extract binary bit-plane contribution using bitwise AND with mask 64 (2^6).",
            source_file="main (5).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Tests whether a selected bit is set in each 8-bit grayscale pixel and outputs a binary 0/255 image.",
                "concept": "Higher bit planes (64, 128) carry major structural contrast while lower planes (1, 2) hold fine noise.",
                "formula": "Output = 255  if (Input & mask) != 0  else 0\nDefault mask = 64 (Bit 6)",
                "parameters": f"Mask = {bit_plane_slicing.DEFAULT_MASK} (Bit 6)",
                "output": "Pure binary (0 or 255) mask highlighting pixels whose selected bit equals 1.",
            },
            has_parameters=True,
            default_save_name="bit_plane.png",
            processed_title="Binary Bit Plane",
            parent=parent,
        )
        self.clear_no_params_notice()

        self.controls_layout.addWidget(QLabel("Bit Plane Mask:"))
        self.mask_combo = QComboBox()
        for bit_idx, mask_val in enumerate(bit_plane_slicing.VALID_MASKS):
            self.mask_combo.addItem(f"Mask {mask_val}  (Bit {bit_idx}, 2^{bit_idx})", mask_val)
        default_idx = bit_plane_slicing.VALID_MASKS.index(bit_plane_slicing.DEFAULT_MASK)
        self.mask_combo.setCurrentIndex(default_idx)
        self.mask_combo.currentIndexChanged.connect(self._on_mask_changed)
        self.controls_layout.addWidget(self.mask_combo)

        self.reconstruct_check = QCheckBox("Bit-Plane Reconstruction Mode (Combine Selected Bits)")
        self.reconstruct_check.setChecked(False)
        self.reconstruct_check.toggled.connect(self._on_mask_changed)
        self.controls_layout.addWidget(self.reconstruct_check)

        planes_grid = QGridLayout()
        self.plane_checks: dict[int, QCheckBox] = {}
        for bit in range(8):
            cb = QCheckBox(f"Bit {bit}")
            cb.setChecked(bit >= 4)
            cb.toggled.connect(self._on_mask_changed)
            planes_grid.addWidget(cb, bit // 4, bit % 4)
            self.plane_checks[bit] = cb
        self.controls_layout.addLayout(planes_grid)
        self.controls_layout.addStretch(1)

    def _selected_planes(self) -> list[int]:
        return [b for b, cb in self.plane_checks.items() if cb.isChecked()]

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            int(self.mask_combo.currentData()),
            self.reconstruct_check.isChecked(),
            tuple(self._selected_planes()),
        )

    def _update_param_text(self) -> None:
        if self.reconstruct_check.isChecked():
            self.academic_panel.set_parameters(f"Reconstruct Bits = {self._selected_planes()}")
        else:
            mask_val = int(self.mask_combo.currentData())
            self.academic_panel.set_parameters(f"Mask = {mask_val}")

    def _on_mask_changed(self) -> None:
        self._update_param_text()
        self.schedule_auto_run(10)

    def reset_parameters(self) -> None:
        default_idx = bit_plane_slicing.VALID_MASKS.index(bit_plane_slicing.DEFAULT_MASK)
        self.mask_combo.blockSignals(True)
        self.reconstruct_check.blockSignals(True)
        try:
            self.mask_combo.setCurrentIndex(default_idx)
            self.reconstruct_check.setChecked(False)
            for b, cb in self.plane_checks.items():
                cb.blockSignals(True)
                cb.setChecked(b >= 4)
                cb.blockSignals(False)
        finally:
            self.mask_combo.blockSignals(False)
            self.reconstruct_check.blockSignals(False)
        self._update_param_text()
        self.schedule_auto_run(10)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Read selected bit mask or reconstruction planes and invoke PX:INTENSITY:BIT_PLANE."""
        self._update_param_text()
        if self.reconstruct_check.isChecked():
            planes = self._selected_planes() or [7]
            return bit_plane_slicing.reconstruct_planes(image, planes)
        mask_val = int(self.mask_combo.currentData())
        return bit_plane_slicing.apply(image, mask=mask_val)


# ============================================================
# PIXELLAB GUI TOOL: GRAY LEVEL SLICING
# SEARCH TAG: PX:GUI:INTENSITY:GRAY_LEVEL
# CONNECTED OPERATION: PX:INTENSITY:GRAY_LEVEL
# PURPOSE: Configure strict Lower (130) and Upper (200) thresholds and display output.
# ============================================================
class GrayLevelSlicingPage(BaseToolPage):
    """Highlight pixels strictly inside (A, B) to 255; Preserve or Suppress the rest (Lab 11)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="gray_level_slicing",
            title="Gray Level Slicing",
            subtitle="Highlight pixels strictly between Lower (A=100) and Upper (B=200) to 255; Preserve or Suppress the rest.",
            source_file="main (5).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Maps pixels with intensity strictly between A and B to pure white (255). Preserve keeps other pixels; Suppress sets them to a constant C.",
                "concept": "Gray-level slicing with background preservation isolates a target intensity band without losing scene context.",
                "formula": "Output = 255    if (A < Input < B)\nPreserve: Output = Input otherwise\nSuppress: Output = C     otherwise",
                "parameters": f"Lower = {gray_level_slicing.DEFAULT_LOWER}, Upper = {gray_level_slicing.DEFAULT_UPPER}",
                "output": "Target intensity band highlighted to 255; other values unchanged (Preserve) or set to C (Suppress).",
            },
            has_parameters=True,
            default_save_name="gray_level_slicing.png",
            processed_title="Sliced Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        thresh_grid = QGridLayout()
        thresh_grid.setHorizontalSpacing(10)
        thresh_grid.setVerticalSpacing(4)
        thresh_grid.addWidget(QLabel("Lower (>)"), 0, 0)
        thresh_grid.addWidget(QLabel("Upper (<)"), 0, 1)
        self.lower_spin = QSpinBox()
        self.lower_spin.setRange(0, 254)
        self.lower_spin.setValue(gray_level_slicing.DEFAULT_LOWER)
        self.lower_spin.valueChanged.connect(self._on_thresholds_changed)
        thresh_grid.addWidget(self.lower_spin, 1, 0)

        self.upper_spin = QSpinBox()
        self.upper_spin.setRange(1, 255)
        self.upper_spin.setValue(gray_level_slicing.DEFAULT_UPPER)
        self.upper_spin.valueChanged.connect(self._on_thresholds_changed)
        thresh_grid.addWidget(self.upper_spin, 1, 1)
        self.controls_layout.addLayout(thresh_grid)

        mode_row = QGridLayout()
        mode_row.setHorizontalSpacing(10)
        mode_row.setVerticalSpacing(4)
        mode_row.addWidget(QLabel("Outside band"), 0, 0)
        mode_row.addWidget(QLabel("Constant C"), 0, 1)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Preserve", gray_level_slicing.MODE_PRESERVE)
        self.mode_combo.addItem("Suppress", gray_level_slicing.MODE_SUPPRESS)
        self.mode_combo.setToolTip("Preserve keeps original intensity; Suppress sets it to C.")
        self.mode_combo.currentIndexChanged.connect(self._on_thresholds_changed)
        mode_row.addWidget(self.mode_combo, 1, 0)
        self.outside_spin = QSpinBox()
        self.outside_spin.setRange(0, 255)
        self.outside_spin.setValue(gray_level_slicing.DEFAULT_OUTSIDE_VALUE)
        self.outside_spin.setEnabled(False)
        self.outside_spin.valueChanged.connect(self._on_thresholds_changed)
        mode_row.addWidget(self.outside_spin, 1, 1)
        self.controls_layout.addLayout(mode_row)

        preset_row = QGridLayout()
        preset_row.setHorizontalSpacing(8)
        self.lab_preset_button = QPushButton("Lab 11: 100–200")
        self.lab_preset_button.clicked.connect(
            lambda: self._apply_band_preset(gray_level_slicing.DEFAULT_LOWER, gray_level_slicing.DEFAULT_UPPER)
        )
        self.legacy_preset_button = QPushButton("Legacy: 130–200")
        self.legacy_preset_button.clicked.connect(
            lambda: self._apply_band_preset(gray_level_slicing.LEGACY_LOWER, gray_level_slicing.LEGACY_UPPER)
        )
        for col, btn in enumerate((self.lab_preset_button, self.legacy_preset_button)):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumWidth(0)
            preset_row.addWidget(btn, 0, col)
        self.controls_layout.addLayout(preset_row)

        self._threshold_warning = QLabel(
            "Lower must be strictly less than Upper (0 ≤ Lower < Upper ≤ 255)."
        )
        self._threshold_warning.setStyleSheet("color: #F43F5E; font-size: 11.5px; font-weight: 600;")
        self._threshold_warning.setWordWrap(True)
        self._threshold_warning.hide()
        self.controls_layout.addWidget(self._threshold_warning)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.lower_spin.value(),
            self.upper_spin.value(),
            self.mode_combo.currentData(),
            self.outside_spin.value(),
        )

    def _apply_band_preset(self, low: int, high: int) -> None:
        self.lower_spin.blockSignals(True)
        self.upper_spin.blockSignals(True)
        try:
            self.upper_spin.setValue(high)
            self.lower_spin.setValue(low)
        finally:
            self.lower_spin.blockSignals(False)
            self.upper_spin.blockSignals(False)
        self._on_thresholds_changed()

    def has_valid_parameters(self) -> bool:
        return self.lower_spin.value() < self.upper_spin.value()

    def _update_params(self) -> None:
        low = self.lower_spin.value()
        high = self.upper_spin.value()
        invalid = low >= high
        self._threshold_warning.setVisible(invalid)
        suppress = self.mode_combo.currentData() == gray_level_slicing.MODE_SUPPRESS
        self.outside_spin.setEnabled(suppress)
        tail = f", Suppress C = {self.outside_spin.value()}" if suppress else ", Preserve"
        self.academic_panel.set_parameters(f"Lower = {low}, Upper = {high} (strict){tail}")

    def _on_thresholds_changed(self) -> None:
        self._update_params()
        if self.has_valid_parameters():
            self.schedule_auto_run()

    def reset_parameters(self) -> None:
        widgets = (self.lower_spin, self.upper_spin, self.mode_combo, self.outside_spin)
        for w in widgets:
            w.blockSignals(True)
        try:
            self.lower_spin.setValue(gray_level_slicing.DEFAULT_LOWER)
            self.upper_spin.setValue(gray_level_slicing.DEFAULT_UPPER)
            self.mode_combo.setCurrentIndex(0)
            self.outside_spin.setValue(gray_level_slicing.DEFAULT_OUTSIDE_VALUE)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._update_params()
        self.schedule_auto_run(10)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Collect Lower/Upper spinbox thresholds and invoke PX:INTENSITY:GRAY_LEVEL."""
        low = self.lower_spin.value()
        high = self.upper_spin.value()
        self._update_params()
        return gray_level_slicing.apply(
            image,
            lower=low,
            upper=high,
            mode=self.mode_combo.currentData(),
            outside_value=self.outside_spin.value(),
        )
