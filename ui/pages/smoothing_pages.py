"""Dedicated GUI tool pages for Smoothing Filters (8 operations)."""

from __future__ import annotations

from typing import Any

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
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.smoothing import (
    border_handling,
    circular_filter,
    cone_filter,
    gaussian_filter,
    max_filter,
    median_filter,
    min_filter,
    pyramidal_filter,
    traditional_filter,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.kernel_view import KernelMatrixView


class _SmoothingBasePage(BaseToolPage):
    """Shared base for the four fixed-kernel smoothing filter pages."""

    def __init__(
        self,
        tool_id: str,
        title: str,
        subtitle: str,
        module: Any,
        formula: str,
        concept: str,
        image_state: ImageState,
        parent: QWidget | None = None,
        source_file: str = "main (6).cpp",
    ) -> None:
        self._module = module
        k_shape = f"{module.RAW_KERNEL.shape[0]}×{module.RAW_KERNEL.shape[1]}"
        super().__init__(
            tool_id=tool_id,
            title=title,
            subtitle=subtitle,
            source_file=source_file,
            image_state=image_state,
            academic_info={
                "overview": f"Convolves the image with the exact {k_shape} kernel divided by {module.DIVISOR}.",
                "concept": concept,
                "formula": formula,
                "parameters": f"Kernel Size = {k_shape}, Divisor = {module.DIVISOR}",
                "output": "Smoothed image with high-frequency noise and sharp transitions attenuated.",
            },
            has_parameters=True,
            default_save_name=f"{tool_id}.png",
            processed_title="Smoothed Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        border_card = QFrame()
        border_card.setObjectName("MatrixCell")
        border_card.setMinimumWidth(0)
        border_lay = QHBoxLayout(border_card)
        border_lay.setContentsMargins(8, 8, 8, 8)
        border_lay.addWidget(QLabel("Border Handling:"))
        self.border_combo = QComboBox()
        self.border_combo.setMinimumWidth(0)
        self.border_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.border_combo.setMinimumContentsLength(10)
        self.border_combo.addItem("Reflection (Mirror)", border_handling.BORDER_REFLECTION)
        self.border_combo.addItem("Ignore (Preserve Border)", border_handling.BORDER_IGNORE)
        self.border_combo.addItem("Null (Zero Padding)", border_handling.BORDER_NULL)
        self.border_combo.currentIndexChanged.connect(lambda _i: self.schedule_auto_run(10))
        border_lay.addWidget(self.border_combo, stretch=1)
        self.controls_layout.addWidget(border_card)

        self.kernel_view = KernelMatrixView(
            title=f"{title} Kernel ({k_shape})",
            matrix=module.RAW_KERNEL,
            divisor=module.DIVISOR,
            precision=0,
        )
        self.controls_layout.addWidget(self.kernel_view)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.border_combo.currentData(),)

    def reset_parameters(self) -> None:
        self.border_combo.setCurrentIndex(0)
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        k_shape = f"{self._module.RAW_KERNEL.shape[0]}×{self._module.RAW_KERNEL.shape[1]}"
        return {
            "Kernel Dimensions": k_shape,
            "Normalization Divisor": f"÷ {self._module.DIVISOR}",
            "Border Handling": str(self.border_combo.currentText()),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke the bound smoothing filter module's apply(image, border_mode=...) function."""
        return self._module.apply(image, border_mode=str(self.border_combo.currentData()))


# ============================================================
# PIXELLAB GUI TOOL: TRADITIONAL SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:TRADITIONAL
# CONNECTED OPERATION: PX:SMOOTHING:TRADITIONAL
# PURPOSE: Display 3x3 Traditional kernel (divisor 9) and smoothed output.
# ============================================================
class TraditionalFilterPage(_SmoothingBasePage):
    """3x3 Traditional uniform averaging filter (divisor 9)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="traditional_filter",
            title="Traditional Filter",
            subtitle="Apply uniform 3×3 spatial averaging with normalization divisor 9.",
            module=traditional_filter,
            concept="Every pixel in the 3×3 neighborhood contributes equally (weight 1/9), acting as a standard box low-pass filter.",
            formula="K = (1 / 9) * [[1, 1, 1],\n               [1, 1, 1],\n               [1, 1, 1]]",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: PYRAMIDAL SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:PYRAMIDAL
# CONNECTED OPERATION: PX:SMOOTHING:PYRAMIDAL
# PURPOSE: Display 5x5 Pyramidal kernel (divisor 81) and smoothed output.
# ============================================================
class PyramidalFilterPage(_SmoothingBasePage):
    """5x5 Pyramidal weighted smoothing filter (divisor 81)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="pyramidal_filter",
            title="Pyramidal Filter",
            subtitle="Apply 5×5 pyramidal weighted spatial smoothing with normalization divisor 81.",
            module=pyramidal_filter,
            concept="Weights increase linearly toward the center (peak 9) like a pyramid, reducing ringing compared to a flat box filter.",
            formula="K = (1 / 81) * [[1,2,3,2,1], [2,4,6,4,2],\n                [3,6,9,6,3], [2,4,6,4,2], [1,2,3,2,1]]",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: CIRCULAR SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:CIRCULAR
# CONNECTED OPERATION: PX:SMOOTHING:CIRCULAR
# PURPOSE: Display 5x5 Circular kernel (divisor 21) and smoothed output.
# ============================================================
class CircularFilterPage(_SmoothingBasePage):
    """5x5 Circular disk averaging filter (divisor 21)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="circular_filter",
            title="Circular Filter",
            subtitle="Apply 5×5 circular-support averaging filter with normalization divisor 21.",
            module=circular_filter,
            concept="Zeros out the 4 corners of a 5×5 mask to approximate an isotropic circular disk neighborhood.",
            formula="K = (1 / 21) * [[0,1,1,1,0], [1,1,1,1,1],\n                [1,1,1,1,1], [1,1,1,1,1], [0,1,1,1,0]]",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: CONE SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:CONE
# CONNECTED OPERATION: PX:SMOOTHING:CONE
# PURPOSE: Display 5x5 Cone kernel (divisor 25) and smoothed output.
# ============================================================
class ConeFilterPage(_SmoothingBasePage):
    """5x5 Cone weighted smoothing filter (divisor 25)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="cone_filter",
            title="Cone Filter",
            subtitle="Apply 5×5 cone-shaped weighted smoothing with normalization divisor 25.",
            module=cone_filter,
            concept="Concentrates weight at the center (5) and inner ring (2) with zeroed corners for smooth radial falloff.",
            formula="K = (1 / 25) * [[0,0,1,0,0], [0,2,2,2,0],\n                [1,2,5,2,1], [0,2,2,2,0], [0,0,1,0,0]]",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: GAUSSIAN SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:GAUSSIAN
# CONNECTED OPERATION: PX:SMOOTHING:GAUSSIAN
# PURPOSE: Display 3x3 Gaussian kernel (divisor 16) and smoothed output (Lab 12).
# ============================================================
class GaussianFilterPage(_SmoothingBasePage):
    """3x3 Gaussian weighted smoothing filter (divisor 16)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="gaussian_filter",
            title="Gaussian Filter",
            subtitle="Apply 3×3 Gaussian weighted smoothing with normalization divisor 16.",
            module=gaussian_filter,
            concept="Center weight 4, axial neighbors 2, corners 1 approximate a Gaussian bell, blurring less harshly than a box filter.",
            formula="K = (1 / 16) * [[1, 2, 1],\n                [2, 4, 2],\n                [1, 2, 1]]",
            image_state=image_state,
            parent=parent,
            source_file="Image_Processing_Labs_Results.pdf",
        )


# ============================================================
# PIXELLAB GUI TOOL: ORDER-STATISTIC FILTER PAGES (MEDIAN / MIN / MAX)
# SEARCH TAG: PX:GUI:SMOOTHING:ORDER_STATISTICS
# CONNECTED OPERATION: PX:SMOOTHING:ORDER_STATISTICS
# PURPOSE: Shared page for Lab 15 Min / Median / Max neighborhood filters.
# ============================================================
class _OrderStatisticPage(BaseToolPage):
    """Shared page: odd window size, optional Extended Color Mode, optional OpenCV mode."""

    _TOOL_ID = ""
    _TITLE = ""
    _STAT_LABEL = ""
    _MODULE: Any = None
    _SOURCE = "Image_Processing_Labs_Results.pdf"
    _CONCEPT = ""
    _FORMULA = ""
    _OUTPUT = ""
    _HAS_OPENCV_MODE = False

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        mod = self._MODULE
        super().__init__(
            tool_id=self._TOOL_ID,
            title=self._TITLE,
            subtitle=f"Replace each pixel with the neighborhood {self._STAT_LABEL} (default {mod.DEFAULT_KSIZE}×{mod.DEFAULT_KSIZE}).",
            source_file=self._SOURCE,
            image_state=image_state,
            academic_info={
                "overview": (
                    f"Sorts the intensities in each odd ksize × ksize window and selects the {self._STAT_LABEL}. "
                    "Academic mode converts RGB to grayscale and keeps the border pixels unchanged."
                ),
                "concept": self._CONCEPT,
                "formula": self._FORMULA,
                "parameters": f"ksize = {mod.DEFAULT_KSIZE}×{mod.DEFAULT_KSIZE}, Mode = Academic Grayscale",
                "output": self._OUTPUT,
            },
            has_parameters=True,
            default_save_name=f"{self._TOOL_ID}.png",
            processed_title=f"{self._TITLE} Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        ctrl_card = QFrame()
        ctrl_card.setObjectName("MatrixCell")
        ctrl_card.setMinimumWidth(0)
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 10, 10, 10)
        ctrl_layout.setSpacing(8)

        row = QHBoxLayout()
        row.addWidget(QLabel("Kernel Size:"))
        row.addStretch(1)
        self.ksize_combo = QComboBox()
        self.ksize_combo.setMinimumWidth(0)
        self.ksize_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ksize_combo.setMinimumContentsLength(8)
        for k in mod.SUPPORTED_KSIZES:
            suffix = " (Default)" if k == mod.DEFAULT_KSIZE else ""
            self.ksize_combo.addItem(f"{k} × {k}{suffix}", k)
        self.ksize_combo.setCurrentIndex(mod.SUPPORTED_KSIZES.index(mod.DEFAULT_KSIZE))
        self.ksize_combo.setToolTip("Odd square window size")
        row.addWidget(self.ksize_combo)
        ctrl_layout.addLayout(row)

        border_row = QHBoxLayout()
        border_row.addWidget(QLabel("Border:"))
        self.border_combo = QComboBox()
        self.border_combo.setMinimumWidth(0)
        self.border_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.border_combo.setMinimumContentsLength(10)
        self.border_combo.addItem("Ignore (Preserve Border)", border_handling.BORDER_IGNORE)
        self.border_combo.addItem("Reflection (Mirror)", border_handling.BORDER_REFLECTION)
        self.border_combo.addItem("Null (Zero Padding)", border_handling.BORDER_NULL)
        self.border_combo.currentIndexChanged.connect(self._on_params_changed)
        border_row.addWidget(self.border_combo, stretch=1)
        ctrl_layout.addLayout(border_row)

        self._ksize_readout = QLabel("")
        self._ksize_readout.setObjectName("MonoValue")
        self._ksize_readout.setWordWrap(True)
        self._ksize_readout.setMinimumWidth(0)
        self._ksize_readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        ctrl_layout.addWidget(self._ksize_readout)

        self.color_mode_checkbox = QCheckBox("Extended Color Mode (Channel-wise RGB)")
        self.color_mode_checkbox.setChecked(False)
        self.color_mode_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.color_mode_checkbox.setToolTip(
            "Unchecked (Default): Academic grayscale.\nChecked: filter each BGR channel independently."
        )
        ctrl_layout.addWidget(self.color_mode_checkbox)

        self.opencv_checkbox: QCheckBox | None = None
        if self._HAS_OPENCV_MODE:
            self.opencv_checkbox = QCheckBox("Legacy OpenCV medianBlur (full image)")
            self.opencv_checkbox.setChecked(False)
            self.opencv_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
            self.opencv_checkbox.setToolTip(
                "Unchecked (Default): Lab 15 manual sorted window, border pixels preserved.\n"
                "Checked: cv2.medianBlur over the full image (legacy C++ reference uses ksize 7)."
            )
            ctrl_layout.addWidget(self.opencv_checkbox)
            self.legacy_preset_button = QPushButton("Legacy Preset: OpenCV, 7 × 7")
            self.legacy_preset_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.legacy_preset_button.clicked.connect(self._apply_legacy_preset)
            ctrl_layout.addWidget(self.legacy_preset_button)

        self._mode_note = QLabel("")
        self._mode_note.setObjectName("MutedText")
        self._mode_note.setWordWrap(True)
        self._mode_note.setMinimumWidth(0)
        self._mode_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        ctrl_layout.addWidget(self._mode_note)

        self.controls_layout.addWidget(ctrl_card)
        self.controls_layout.addStretch(1)

        self.ksize_combo.currentIndexChanged.connect(self._on_params_changed)
        self.color_mode_checkbox.toggled.connect(self._on_params_changed)
        if self.opencv_checkbox is not None:
            self.opencv_checkbox.toggled.connect(self._on_params_changed)
        self._sync_readouts(self._image_state.get_image())

    def _use_opencv(self) -> bool:
        return self.opencv_checkbox is not None and self.opencv_checkbox.isChecked()

    def _current_ksize(self) -> int:
        return int(self.ksize_combo.currentData())

    def _apply_legacy_preset(self) -> None:
        mod = self._MODULE
        self.ksize_combo.blockSignals(True)
        try:
            self.ksize_combo.setCurrentIndex(mod.SUPPORTED_KSIZES.index(mod.LEGACY_OPENCV_KSIZE))
            if self.opencv_checkbox is not None:
                self.opencv_checkbox.setChecked(True)
        finally:
            self.ksize_combo.blockSignals(False)
        self._on_params_changed()

    def _mode_label(self, image: np.ndarray | None) -> str:
        if self._use_opencv():
            base = "OpenCV medianBlur (full image)"
        else:
            base = "Academic Manual (borders preserved)"
        if image is not None and image.ndim == 2:
            return f"{base}, Grayscale (1 ch)"
        if self.color_mode_checkbox.isChecked():
            return f"{base}, Extended Color"
        return f"{base}, Grayscale conversion"

    def _sync_readouts(self, image: np.ndarray | None) -> None:
        k = self._current_ksize()
        self._ksize_readout.setText(f"Active Kernel: {k} × {k} ({k * k} neighborhood pixels)")
        is_gray_input = image is not None and image.ndim == 2
        self.color_mode_checkbox.setEnabled(not is_gray_input)
        if is_gray_input:
            self._mode_note.setText("Grayscale input — filtered directly as one channel.")
        elif self.color_mode_checkbox.isChecked():
            self._mode_note.setText("Extended Color Mode: BGR channels are filtered independently (beyond the grayscale reference).")
        else:
            self._mode_note.setText("Academic Reference Mode: RGB input is converted to grayscale first.")
        self.academic_panel.set_parameters(f"ksize = {k}×{k}, Mode = {self._mode_label(image)}")

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._sync_readouts(image)

    def _on_params_changed(self) -> None:
        self._sync_readouts(self._image_state.get_image())
        self.schedule_auto_run(10)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self._current_ksize(), self.color_mode_checkbox.isChecked(), self._use_opencv())

    def reset_parameters(self) -> None:
        mod = self._MODULE
        widgets = [self.ksize_combo, self.color_mode_checkbox]
        if self.opencv_checkbox is not None:
            widgets.append(self.opencv_checkbox)
        for w in widgets:
            w.blockSignals(True)
        try:
            self.ksize_combo.setCurrentIndex(mod.SUPPORTED_KSIZES.index(mod.DEFAULT_KSIZE))
            self.color_mode_checkbox.setChecked(False)
            if self.opencv_checkbox is not None:
                self.opencv_checkbox.setChecked(False)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._sync_readouts(self._image_state.get_image())
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        k = self._current_ksize()
        return {
            "Window Size": f"{k} × {k} ({k * k} samples)",
            "Processing Mode": self._mode_label(self._image_state.get_image()),
            "Border Handling": str(self.border_combo.currentText()),
            "Filter Type": f"Order-statistic filter ({self._STAT_LABEL})",
        }

    def _call_module(self, image: np.ndarray) -> np.ndarray:
        return self._MODULE.apply(
            image,
            ksize=self._current_ksize(),
            preserve_color=self.color_mode_checkbox.isChecked(),
            border_mode=str(self.border_combo.currentData()),
        )

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        self._sync_readouts(image)
        return self._call_module(image)


# ============================================================
# PIXELLAB GUI TOOL: MEDIAN SMOOTHING FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:MEDIAN
# CONNECTED OPERATION: PX:SMOOTHING:MEDIAN
# PURPOSE: Select odd median window (default 3x3 Lab 15), optional color mode, optional legacy OpenCV mode.
# ============================================================
class MedianFilterPage(_OrderStatisticPage):
    """Non-linear Median Filter for impulse (salt-and-pepper) noise removal."""

    _TOOL_ID = "median_filter"
    _TITLE = "Median Filter"
    _STAT_LABEL = "median"
    _MODULE = median_filter
    _HAS_OPENCV_MODE = True
    _CONCEPT = (
        "Each center pixel is replaced by the median of the sorted local neighborhood. Extreme outliers fall at the "
        "ends of the sorted list, so salt-and-pepper spikes vanish while step edges stay crisp."
    )
    _FORMULA = (
        "g(y, x) = sorted_window(img, y, x, offset)[len // 2],  offset = ksize // 2\n"
        "Academic default: 3×3 (9 samples), border pixels preserved.\n"
        "Legacy preset: cv2.medianBlur(src, 7)"
    )
    _OUTPUT = "Denoised image with impulse noise suppressed and object boundaries preserved."

    def _call_module(self, image: np.ndarray) -> np.ndarray:
        return median_filter.apply(
            image,
            ksize=self._current_ksize(),
            preserve_color=self.color_mode_checkbox.isChecked(),
            mode=median_filter.MODE_OPENCV if self._use_opencv() else median_filter.MODE_ACADEMIC_MANUAL,
            border_mode=str(self.border_combo.currentData()),
        )


# ============================================================
# PIXELLAB GUI TOOL: MIN FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:MIN
# CONNECTED OPERATION: PX:SMOOTHING:MIN
# PURPOSE: Select odd window size and run the Lab 15 Min neighborhood filter.
# ============================================================
class MinFilterPage(_OrderStatisticPage):
    """Min order-statistic filter (erodes bright salt noise)."""

    _TOOL_ID = "min_filter"
    _TITLE = "Min Filter"
    _STAT_LABEL = "minimum"
    _MODULE = min_filter
    _CONCEPT = "Selecting the smallest value in each window removes isolated bright (salt) pixels and shrinks bright regions."
    _FORMULA = "g(y, x) = sorted_window(img, y, x, offset)[0],  offset = ksize // 2"
    _OUTPUT = "Darker image with bright impulse noise removed; border pixels unchanged."


# ============================================================
# PIXELLAB GUI TOOL: MAX FILTER
# SEARCH TAG: PX:GUI:SMOOTHING:MAX
# CONNECTED OPERATION: PX:SMOOTHING:MAX
# PURPOSE: Select odd window size and run the Lab 15 Max neighborhood filter.
# ============================================================
class MaxFilterPage(_OrderStatisticPage):
    """Max order-statistic filter (removes dark pepper noise)."""

    _TOOL_ID = "max_filter"
    _TITLE = "Max Filter"
    _STAT_LABEL = "maximum"
    _MODULE = max_filter
    _CONCEPT = "Selecting the largest value in each window removes isolated dark (pepper) pixels and grows bright regions."
    _FORMULA = "g(y, x) = sorted_window(img, y, x, offset)[-1],  offset = ksize // 2"
    _OUTPUT = "Brighter image with dark impulse noise removed; border pixels unchanged."
