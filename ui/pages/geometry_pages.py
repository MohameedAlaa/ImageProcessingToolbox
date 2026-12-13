"""Dedicated GUI tool pages for Geometric Transformations (5 operations)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.geometry import flipping, rotation, scaling, skewing, translation
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.kernel_view import KernelMatrixView


# ============================================================
# PIXELLAB GUI TOOL: IMAGE TRANSLATION
# SEARCH TAG: PX:GUI:GEOMETRY:TRANSLATION
# CONNECTED OPERATION: PX:GEOMETRY:TRANSLATION
# PURPOSE: Capture Tx/Ty offsets, display 2x3 matrix, and preview translated image.
# ============================================================
class TranslationPage(BaseToolPage):
    """Translate image spatially by (Tx, Ty) with live 2x3 translation matrix."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="translation",
            title="Image Translation",
            subtitle="Shift the image along X and Y axes using a 2x3 affine translation matrix.",
            source_file="main (3).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Shifts every pixel by horizontal offset Tx and vertical offset Ty.",
                "concept": "Translation is represented in homogeneous coordinates by a 2x3 affine matrix passed to warpAffine.",
                "formula": "x' = x + Tx,   y' = y + Ty\nM = [[1, 0, Tx], [0, 1, Ty]]",
                "parameters": f"Tx = {int(translation.DEFAULT_TX)}, Ty = {int(translation.DEFAULT_TY)}",
                "output": "Image shifted by (Tx, Ty) pixels with zero-padded uncovered borders.",
            },
            has_parameters=True,
            default_save_name="translated.png",
            processed_title="Translated Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        form_grid = QGridLayout()
        form_grid.setHorizontalSpacing(10)
        form_grid.setVerticalSpacing(4)
        form_grid.addWidget(QLabel("Tx (px)"), 0, 0)
        form_grid.addWidget(QLabel("Ty (px)"), 0, 1)
        self.tx_spin = QSpinBox()
        self.tx_spin.setRange(-2000, 2000)
        self.tx_spin.setValue(int(translation.DEFAULT_TX))
        self.tx_spin.valueChanged.connect(self._on_params_changed)
        form_grid.addWidget(self.tx_spin, 1, 0)

        self.ty_spin = QSpinBox()
        self.ty_spin.setRange(-2000, 2000)
        self.ty_spin.setValue(int(translation.DEFAULT_TY))
        self.ty_spin.valueChanged.connect(self._on_params_changed)
        form_grid.addWidget(self.ty_spin, 1, 1)
        self.controls_layout.addLayout(form_grid)

        self.matrix_view = KernelMatrixView(
            "Translation Matrix (2×3)",
            translation.build_translation_matrix(),
            precision=1,
        )
        self.controls_layout.addWidget(self.matrix_view)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.tx_spin.value(), self.ty_spin.value())

    def _update_matrix(self) -> None:
        tx = self.tx_spin.value()
        ty = self.ty_spin.value()
        self.matrix_view.set_matrix(translation.build_translation_matrix(tx, ty))
        self.academic_panel.set_parameters(f"Tx = {tx}, Ty = {ty}")

    def _on_params_changed(self) -> None:
        self._update_matrix()
        self.schedule_auto_run()

    def reset_parameters(self) -> None:
        self.tx_spin.blockSignals(True)
        self.ty_spin.blockSignals(True)
        try:
            self.tx_spin.setValue(int(translation.DEFAULT_TX))
            self.ty_spin.setValue(int(translation.DEFAULT_TY))
        finally:
            self.tx_spin.blockSignals(False)
            self.ty_spin.blockSignals(False)
        self._update_matrix()
        self.schedule_auto_run(10)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Collect Tx/Ty spinbox values and invoke PX:GEOMETRY:TRANSLATION."""
        return translation.apply(image, tx=float(self.tx_spin.value()), ty=float(self.ty_spin.value()))


# ============================================================
# PIXELLAB GUI TOOL: IMAGE ROTATION
# SEARCH TAG: PX:GUI:GEOMETRY:ROTATION
# CONNECTED OPERATION: PX:GEOMETRY:ROTATION
# PURPOSE: Capture angle/scale, show live manual rotation matrix, and display output.
# ============================================================
class RotationPage(BaseToolPage):
    """Rotate image around its center using the manually constructed 2x3 matrix."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="rotation",
            title="Image Rotation (Manual Matrix)",
            subtitle="Rotate around image center using trigonometry without calling getRotationMatrix2D.",
            source_file="main (3).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Rotates an image counter-clockwise around its center (cols/2, rows/2) by a given angle and uniform scale.",
                "concept": "Computes alpha = scale·cos(θ) and beta = scale·sin(θ) to build the exact 2x3 affine rotation matrix manually.",
                "formula": "α = scale·cos(θ),  β = scale·sin(θ)\nM = [[α, β, (1-α)·cx - β·cy],\n     [-β, α, β·cx + (1-α)·cy]]",
                "parameters": f"Angle = {rotation.DEFAULT_ANGLE}°, Scale = {rotation.DEFAULT_SCALE}",
                "output": "Rotated image centered on the original canvas dimensions.",
            },
            has_parameters=True,
            default_save_name="rotated.png",
            processed_title="Rotated Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        form_grid = QGridLayout()
        form_grid.setHorizontalSpacing(10)
        form_grid.setVerticalSpacing(4)
        form_grid.addWidget(QLabel("Angle (°)"), 0, 0)
        form_grid.addWidget(QLabel("Uniform Scale"), 0, 1)
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-360.0, 360.0)
        self.angle_spin.setSingleStep(5.0)
        self.angle_spin.setValue(rotation.DEFAULT_ANGLE)
        self.angle_spin.valueChanged.connect(self._on_params_changed)
        form_grid.addWidget(self.angle_spin, 1, 0)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.1, 5.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(rotation.DEFAULT_SCALE)
        self.scale_spin.valueChanged.connect(self._on_params_changed)
        form_grid.addWidget(self.scale_spin, 1, 1)
        self.controls_layout.addLayout(form_grid)

        self.matrix_view = KernelMatrixView(
            "Manual Rotation Matrix (2×3)",
            rotation.build_rotation_matrix((100.0, 100.0)),
            precision=3,
        )
        self.controls_layout.addWidget(self.matrix_view)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (round(self.angle_spin.value(), 4), round(self.scale_spin.value(), 4))

    def _current_center(self) -> tuple[float, float]:
        img = self._image_state.get_image()
        if img is None:
            return (100.0, 100.0)
        rows, cols = img.shape[:2]
        return (cols / 2.0, rows / 2.0)

    def _update_matrix(self) -> None:
        angle = self.angle_spin.value()
        scale = self.scale_spin.value()
        center = self._current_center()
        self.matrix_view.set_matrix(rotation.build_rotation_matrix(center, angle, scale))
        self.academic_panel.set_parameters(
            f"Angle = {angle:.1f}°, Scale = {scale:.2f}, Center = ({center[0]:.1f}, {center[1]:.1f})"
        )

    def _on_params_changed(self) -> None:
        self._update_matrix()
        self.schedule_auto_run()

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._update_matrix()

    def reset_parameters(self) -> None:
        self.angle_spin.blockSignals(True)
        self.scale_spin.blockSignals(True)
        try:
            self.angle_spin.setValue(rotation.DEFAULT_ANGLE)
            self.scale_spin.setValue(rotation.DEFAULT_SCALE)
        finally:
            self.angle_spin.blockSignals(False)
            self.scale_spin.blockSignals(False)
        self._update_matrix()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        center = self._current_center()
        return {
            "Rotation Center": f"({center[0]:.1f}, {center[1]:.1f})",
            "Angle": f"{self.angle_spin.value():.1f}°",
            "Uniform Scale": f"{self.scale_spin.value():.2f}×",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Sync live matrix preview and invoke PX:GEOMETRY:ROTATION."""
        self._update_matrix()
        return rotation.apply(
            image,
            angle=self.angle_spin.value(),
            scale=self.scale_spin.value(),
        )


# ============================================================
# PIXELLAB GUI TOOL: IMAGE FLIPPING
# SEARCH TAG: PX:GUI:GEOMETRY:FLIPPING
# CONNECTED OPERATION: PX:GEOMETRY:FLIPPING
# PURPOSE: Select flip code (0, 1, or -1) via radio buttons and display flipped output.
# ============================================================
class FlippingPage(BaseToolPage):
    """Flip image across X-axis (0), Y-axis (1), or both axes (-1)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="flipping",
            title="Image Flipping",
            subtitle="Mirror pixel coordinates vertically (0), horizontally (1), or along both axes (-1).",
            source_file="main (3).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Reflects the image around the X-axis, Y-axis, or both axes simultaneously.",
                "concept": "OpenCV cv2.flip uses flipCode=0 (vertical), flipCode=1 (horizontal), and flipCode=-1 (both axes).",
                "formula": "code 0:  dst(i, j) = src(rows - 1 - i, j)\ncode 1:  dst(i, j) = src(i, cols - 1 - j)\ncode -1: dst(i, j) = src(rows - 1 - i, cols - 1 - j)",
                "parameters": "Flip Code = 0 (X-axis)",
                "output": "Mirrored image with identical dimensions and exact pixel values.",
            },
            has_parameters=True,
            default_save_name="flipped.png",
            processed_title="Flipped Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        self._group = QButtonGroup(self)
        modes = [
            (flipping.FLIP_X, "X-Axis (flipCode = 0)"),
            (flipping.FLIP_Y, "Y-Axis (flipCode = 1)"),
            (flipping.FLIP_BOTH, "Both Axes (flipCode = -1)"),
        ]
        for code, text in modes:
            radio = QRadioButton(text)
            if code == flipping.FLIP_X:
                radio.setChecked(True)
            self._group.addButton(radio, code)
            self.controls_layout.addWidget(radio)

        self._group.idClicked.connect(self._on_flip_clicked)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self._group.checkedId(),)

    def _on_mode_changed(self, code: int) -> None:
        labels = {0: "0 (X-axis)", 1: "1 (Y-axis)", -1: "-1 (Both axes)"}
        self.academic_panel.set_parameters(f"Flip Code = {labels.get(code, code)}")

    def _on_flip_clicked(self, code: int) -> None:
        self._on_mode_changed(code)
        self.schedule_auto_run(10)

    def reset_parameters(self) -> None:
        btn = self._group.button(flipping.FLIP_X)
        if btn is not None:
            btn.setChecked(True)
        self._on_mode_changed(flipping.FLIP_X)
        self.schedule_auto_run(10)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Read selected radio button flipCode and invoke PX:GEOMETRY:FLIPPING."""
        code = self._group.checkedId()
        self._on_mode_changed(code)
        return flipping.apply(image, flip_code=code)


# ============================================================
# PIXELLAB GUI TOOL: IMAGE SCALING
# SEARCH TAG: PX:GUI:GEOMETRY:SCALING
# CONNECTED OPERATION: PX:GEOMETRY:SCALING
# PURPOSE: Provide Academic Mode (C++ half-crop + 2x) and Custom Mode (0.25..4.0 X/Y scaling with aspect lock).
# ============================================================
class ScalingPage(BaseToolPage):
    """Scale images via Academic Mode (top-left half crop + 2x) or Custom Mode (full image)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="scaling",
            title="Image Scaling",
            subtitle="Choose Academic Mode (C++ top-left crop + 2×) or Custom Mode (full-image X/Y scaling).",
            source_file="main (3).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Resizes images using Nearest Neighbor interpolation in either Academic Mode (C++ original) or Custom Mode (full-image X/Y factors).",
                "concept": "Nearest Neighbor copies the closest source pixel without blending. Academic Mode preserves the exact C++ half-crop + 2× pipeline; Custom Mode scales the full canvas.",
                "formula": "Academic: crop = src[0:H//2, 0:W//2],  out = resize(crop, fx=2, fy=2, INTER_NEAREST)\nCustom:   out = resize(src, (round(W*fx), round(H*fy)), INTER_NEAREST)",
                "parameters": "Mode = Academic (Fixed Top-Left Half Crop + 2.0× INTER_NEAREST)",
                "output": "Resized output image matching exact Nearest Neighbor pixel dimensions.",
            },
            has_parameters=True,
            default_save_name="scaled_zoom.png",
            processed_title="Scaled Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        # GUI STAGE 1: Mode selector (Academic Mode default vs Custom Mode).
        self.mode_group = QButtonGroup(self)
        self.academic_radio = QRadioButton("Academic Mode (Half Crop + 2×)")
        self.academic_radio.setToolTip(
            "Fixed original C++ behavior: crop top-left half (cols//2 × rows//2) and resize 2× with INTER_NEAREST."
        )
        self.custom_radio = QRadioButton("Custom Mode (Full Image Scaling)")
        self.academic_radio.setChecked(True)
        self.mode_group.addButton(self.academic_radio, 0)
        self.mode_group.addButton(self.custom_radio, 1)
        self.roi_radio = QRadioButton("ROI Zoom (Top-Left Region, Lab 04)")
        self.roi_radio.setToolTip(
            "Crop the top-left region (cols/Div X × rows/Div Y) and resize it by Scale X / Scale Y with INTER_NEAREST."
        )
        self.mode_group.addButton(self.roi_radio, 2)
        self.controls_layout.addWidget(self.academic_radio)
        self.controls_layout.addWidget(self.custom_radio)
        self.controls_layout.addWidget(self.roi_radio)

        # GUI STAGE 2: Custom Mode controls (Scale X, Scale Y bounded [0.25, 4.0], Aspect Lock).
        self.custom_controls_widget = QFrame()
        self.custom_controls_widget.setObjectName("MatrixCell")
        custom_layout = QVBoxLayout(self.custom_controls_widget)
        custom_layout.setContentsMargins(10, 8, 10, 8)
        custom_layout.setSpacing(8)

        factors_grid = QGridLayout()
        factors_grid.setHorizontalSpacing(10)
        factors_grid.setVerticalSpacing(4)
        factors_grid.addWidget(QLabel("Scale X"), 0, 0)
        factors_grid.addWidget(QLabel("Scale Y"), 0, 1)
        self.scale_x_spin = QDoubleSpinBox()
        self.scale_x_spin.setRange(scaling.MIN_CUSTOM_SCALE, scaling.MAX_CUSTOM_SCALE)
        self.scale_x_spin.setSingleStep(0.25)
        self.scale_x_spin.setDecimals(2)
        self.scale_x_spin.setValue(scaling.DEFAULT_CUSTOM_SCALE_X)
        factors_grid.addWidget(self.scale_x_spin, 1, 0)

        self.scale_y_spin = QDoubleSpinBox()
        self.scale_y_spin.setRange(scaling.MIN_CUSTOM_SCALE, scaling.MAX_CUSTOM_SCALE)
        self.scale_y_spin.setSingleStep(0.25)
        self.scale_y_spin.setDecimals(2)
        self.scale_y_spin.setValue(scaling.DEFAULT_CUSTOM_SCALE_Y)
        factors_grid.addWidget(self.scale_y_spin, 1, 1)
        custom_layout.addLayout(factors_grid)

        self.aspect_ratio_checkbox = QCheckBox("Maintain Aspect Ratio")
        self.aspect_ratio_checkbox.setChecked(True)
        custom_layout.addWidget(self.aspect_ratio_checkbox)

        self.controls_layout.addWidget(self.custom_controls_widget)

        # ROI Zoom controls: crop divisors for the top-left region (Lab 04 xzoom / yzoom).
        self.roi_controls_widget = QFrame()
        self.roi_controls_widget.setObjectName("MatrixCell")
        roi_layout = QGridLayout(self.roi_controls_widget)
        roi_layout.setContentsMargins(10, 8, 10, 8)
        roi_layout.setHorizontalSpacing(10)
        roi_layout.setVerticalSpacing(4)
        roi_layout.addWidget(QLabel("ROI Div X"), 0, 0)
        roi_layout.addWidget(QLabel("ROI Div Y"), 0, 1)
        self.roi_div_x_spin = QDoubleSpinBox()
        self.roi_div_y_spin = QDoubleSpinBox()
        for col, spin in enumerate((self.roi_div_x_spin, self.roi_div_y_spin)):
            spin.setRange(scaling.MIN_ROI_DIVISOR, scaling.MAX_ROI_DIVISOR)
            spin.setSingleStep(0.5)
            spin.setDecimals(2)
            spin.setValue(scaling.DEFAULT_ROI_DIV_X)
            spin.setToolTip("Crop width/height = image size ÷ divisor (1 = full image).")
            spin.valueChanged.connect(self._on_roi_div_changed)
            roi_layout.addWidget(spin, 1, col)
        self.controls_layout.addWidget(self.roi_controls_widget)

        # GUI STAGE 3: Predicted output dimension telemetry readout.
        self._prediction_label = QLabel("Load an image to view predicted output dimensions.")
        self._prediction_label.setObjectName("MonoValue")
        self._prediction_label.setWordWrap(True)
        self._prediction_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Minimum,
        )
        self.controls_layout.addWidget(self._prediction_label)
        self.controls_layout.addStretch(1)

        # GUI STAGE 4: Connect mode, aspect lock, and X/Y spinboxes.
        self.mode_group.idClicked.connect(lambda _id: self._on_mode_changed())
        self.scale_x_spin.valueChanged.connect(self._on_scale_x_changed)
        self.scale_y_spin.valueChanged.connect(self._on_scale_y_changed)
        self.aspect_ratio_checkbox.toggled.connect(self._on_aspect_toggled)

        self._on_mode_changed()

    def current_mode(self) -> str:
        """Return ``'academic'``, ``'custom'`` or ``'roi_zoom'`` based on the active radio button."""
        if self.roi_radio.isChecked():
            return scaling.MODE_ROI_ZOOM
        return scaling.MODE_CUSTOM if self.custom_radio.isChecked() else scaling.MODE_ACADEMIC

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.current_mode(),
            round(self.scale_x_spin.value(), 4),
            round(self.scale_y_spin.value(), 4),
            round(self.roi_div_x_spin.value(), 4),
            round(self.roi_div_y_spin.value(), 4),
        )

    def _on_roi_div_changed(self, _value: float) -> None:
        self._update_info()
        self.schedule_auto_run()

    def _on_mode_changed(self) -> None:
        mode = self.current_mode()
        is_custom = mode == scaling.MODE_CUSTOM
        is_roi = mode == scaling.MODE_ROI_ZOOM
        self.custom_controls_widget.setEnabled(is_custom or is_roi)
        self.roi_controls_widget.setEnabled(is_roi)
        self.processed_viewer.set_title(
            "Custom Scaled Output" if is_custom else ("ROI Zoom Output" if is_roi else "Zoomed Top-Left Region")
        )
        self._update_info()
        self.schedule_auto_run(10)

    def _on_aspect_toggled(self, checked: bool) -> None:
        if checked:
            self.scale_y_spin.blockSignals(True)
            self.scale_y_spin.setValue(self.scale_x_spin.value())
            self.scale_y_spin.blockSignals(False)
        self._update_info()
        self.schedule_auto_run(10)

    def _on_scale_x_changed(self, value: float) -> None:
        if self.aspect_ratio_checkbox.isChecked():
            self.scale_y_spin.blockSignals(True)
            self.scale_y_spin.setValue(value)
            self.scale_y_spin.blockSignals(False)
        self._update_info()
        self.schedule_auto_run()

    def _on_scale_y_changed(self, value: float) -> None:
        if self.aspect_ratio_checkbox.isChecked():
            self.scale_x_spin.blockSignals(True)
            self.scale_x_spin.setValue(value)
            self.scale_x_spin.blockSignals(False)
        self._update_info()
        self.schedule_auto_run()

    def _update_info(self) -> None:
        mode = self.current_mode()
        fx = self.scale_x_spin.value()
        fy = self.scale_y_spin.value()
        img = self._image_state.get_image()

        if img is not None:
            r, c = img.shape[:2]
            if mode == scaling.MODE_ACADEMIC and (r < 2 or c < 2):
                self._prediction_label.setText(
                    f"Input: {c} × {r} px  —  Academic Mode requires at least 2 × 2 px."
                )
            else:
                dims = scaling.predict_output_dimensions(
                    rows=r,
                    cols=c,
                    mode=mode,
                    scale_x=fx,
                    scale_y=fy,
                    roi_div_x=self.roi_div_x_spin.value(),
                    roi_div_y=self.roi_div_y_spin.value(),
                )
                if mode == scaling.MODE_ACADEMIC:
                    self._prediction_label.setText(
                        f"Input: {c} × {r} px  |  Top-Left Crop: {dims['crop_width']} × {dims['crop_height']} px  "
                        f"→  Predicted Output: {dims['output_width']} × {dims['output_height']} px (Fixed 2×)"
                    )
                elif mode == scaling.MODE_ROI_ZOOM:
                    self._prediction_label.setText(
                        f"Input: {c} × {r} px  |  ROI Crop: {dims['crop_width']} × {dims['crop_height']} px  "
                        f"→  Predicted Output: {dims['output_width']} × {dims['output_height']} px "
                        f"({fx:.2f}× X, {fy:.2f}× Y)"
                    )
                else:
                    self._prediction_label.setText(
                        f"Input: {c} × {r} px (Full Image)  →  "
                        f"Predicted Output: {dims['output_width']} × {dims['output_height']} px "
                        f"({fx:.2f}× X, {fy:.2f}× Y)"
                    )
        else:
            if mode == scaling.MODE_ACADEMIC:
                self._prediction_label.setText(
                    "Academic Mode: Top-left half crop + fixed 2× INTER_NEAREST (load an image to preview size)."
                )
            elif mode == scaling.MODE_ROI_ZOOM:
                self._prediction_label.setText(
                    f"ROI Zoom Mode: Top-left (cols/{self.roi_div_x_spin.value():.2f}, "
                    f"rows/{self.roi_div_y_spin.value():.2f}) × ({fx:.2f} X, {fy:.2f} Y) "
                    "INTER_NEAREST (load an image to preview size)."
                )
            else:
                self._prediction_label.setText(
                    f"Custom Mode: Full image × ({fx:.2f} X, {fy:.2f} Y) INTER_NEAREST (load an image to preview size)."
                )

        if mode == scaling.MODE_ACADEMIC:
            self.academic_panel.set_parameters(
                "Mode = Academic (Fixed Top-Left Half Crop + 2.0× INTER_NEAREST)"
            )
        elif mode == scaling.MODE_ROI_ZOOM:
            self.academic_panel.set_parameters(
                f"Mode = ROI Zoom (Top-Left cols/{self.roi_div_x_spin.value():.2f}, rows/{self.roi_div_y_spin.value():.2f}), "
                f"Scale X = {fx:.2f}×, Scale Y = {fy:.2f}×, Interpolation = INTER_NEAREST"
            )
        else:
            lock_str = "Locked" if self.aspect_ratio_checkbox.isChecked() else "Independent"
            self.academic_panel.set_parameters(
                f"Mode = Custom (Full Image), Scale X = {fx:.2f}×, Scale Y = {fy:.2f}×, "
                f"Aspect Ratio = {lock_str}, Interpolation = INTER_NEAREST"
            )

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._update_info()

    def reset_parameters(self) -> None:
        """Restore Academic Mode and reset Custom scale controls to 1.00× locked."""
        self.academic_radio.setChecked(True)
        self.aspect_ratio_checkbox.blockSignals(True)
        self.aspect_ratio_checkbox.setChecked(True)
        self.aspect_ratio_checkbox.blockSignals(False)
        self.scale_x_spin.blockSignals(True)
        self.scale_y_spin.blockSignals(True)
        self.scale_x_spin.setValue(scaling.DEFAULT_CUSTOM_SCALE_X)
        self.scale_y_spin.setValue(scaling.DEFAULT_CUSTOM_SCALE_Y)
        self.scale_x_spin.blockSignals(False)
        self.scale_y_spin.blockSignals(False)
        for spin in (self.roi_div_x_spin, self.roi_div_y_spin):
            spin.blockSignals(True)
            spin.setValue(scaling.DEFAULT_ROI_DIV_X)
            spin.blockSignals(False)
        self._on_mode_changed()

    def get_diagnostics(self) -> dict[str, str]:
        mode_names = {
            scaling.MODE_CUSTOM: "Custom (Full Image)",
            scaling.MODE_ROI_ZOOM: "ROI Zoom (Top-Left Region)",
            scaling.MODE_ACADEMIC: "Academic (Crop + 2×)",
        }
        return {
            "Scaling Mode": mode_names[self.current_mode()],
            "Interpolation": "INTER_NEAREST (Nearest Neighbor)",
            "Dimension Telemetry": self._prediction_label.text(),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Read active mode and X/Y factors, update prediction text, and invoke PX:GEOMETRY:SCALING."""
        self._update_info()
        return scaling.apply(
            image,
            mode=self.current_mode(),
            scale_x=self.scale_x_spin.value(),
            scale_y=self.scale_y_spin.value(),
            roi_div_x=self.roi_div_x_spin.value(),
            roi_div_y=self.roi_div_y_spin.value(),
        )


# ============================================================
# PIXELLAB GUI TOOL: IMAGE SKEWING
# SEARCH TAG: PX:GUI:GEOMETRY:SKEWING
# CONNECTED OPERATION: PX:GEOMETRY:SKEWING
# PURPOSE: Adjust skew X offset, display 3-point correspondences & 2x3 matrix, and warp.
# ============================================================
class SkewingPage(BaseToolPage):
    """Skew image via 3-point affine solver with inspectable point pairs & matrix."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="skewing",
            title="Image Skewing (3-Point Affine)",
            subtitle="Solve two 3×3 linear systems from three point correspondences to shear the image.",
            source_file="main (3).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Solves a 2×3 affine matrix from three source/destination point pairs and warps the image.",
                "concept": "Three non-collinear point pairs uniquely determine the 6 parameters of an affine shear/skew transform.",
                "formula": "src: (0,0), (W-1,0), (offset, H-1)\ndst: (0,0), (W-1,0), (0, H-1)\nSolve A·px = bx, A·py = by",
                "parameters": f"Skew X Offset = {skewing.DEFAULT_SKEW_OFFSET:.1f} px",
                "output": "Sheared image where the bottom-left anchor shifts horizontally.",
            },
            has_parameters=True,
            default_save_name="skewed.png",
            processed_title="Skewed Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel("Source X Offset:"))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-500.0, 500.0)
        self.offset_spin.setSingleStep(5.0)
        self.offset_spin.setValue(skewing.DEFAULT_SKEW_OFFSET)
        self.offset_spin.valueChanged.connect(self._on_offset_changed)
        row.addWidget(self.offset_spin)
        row.addStretch(1)
        self.controls_layout.addLayout(row)

        self._points_label = QLabel("")
        self._points_label.setObjectName("MonoValue")
        self._points_label.setWordWrap(True)
        self.controls_layout.addWidget(self._points_label)

        default_src, default_dst = skewing.get_default_points(200, 200)
        self.matrix_view = KernelMatrixView(
            "Solved Affine Matrix (2×3)",
            skewing.build_affine_transform(default_src, default_dst),
            precision=3,
        )
        self.controls_layout.addWidget(self.matrix_view)
        self.controls_layout.addStretch(1)
        self._update_matrix()

    def has_valid_parameters(self) -> bool:
        img = self._image_state.get_image()
        if img is not None and (img.shape[0] < 2 or img.shape[1] < 2):
            return False
        return True

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (round(self.offset_spin.value(), 4),)

    def _update_matrix(self) -> None:
        offset = self.offset_spin.value()
        img = self._image_state.get_image()
        rows, cols = img.shape[:2] if img is not None else (200, 200)
        self.academic_panel.set_parameters(f"Skew X Offset = {offset:.1f} px")
        if rows < 2 or cols < 2:
            self._points_label.setText(
                f"Image must be at least 2×2 for 3-point affine skewing (loaded {cols}×{rows})."
            )
            return
        try:
            src_pts, dst_pts = skewing.get_default_points(rows, cols, skew_offset=offset)
            matrix = skewing.build_affine_transform(src_pts, dst_pts)
        except Exception as exc:  # noqa: BLE001
            self._points_label.setText(f"Affine matrix unavailable: {exc}")
            return
        self.matrix_view.set_matrix(matrix)
        self._points_label.setText(
            f"P0: (0, 0) → (0, 0)   |   P1: ({cols - 1}, 0) → ({cols - 1}, 0)   |   "
            f"P2: ({offset:.0f}, {rows - 1}) → (0, {rows - 1})"
        )

    def _on_offset_changed(self) -> None:
        self._update_matrix()
        self.schedule_auto_run()

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._update_matrix()

    def reset_parameters(self) -> None:
        self.offset_spin.blockSignals(True)
        try:
            self.offset_spin.setValue(skewing.DEFAULT_SKEW_OFFSET)
        finally:
            self.offset_spin.blockSignals(False)
        self._update_matrix()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        return {
            "Skew X Offset": f"{self.offset_spin.value():.1f} px",
            "Point Pairs": self._points_label.text(),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Update solved 3-point affine matrix display and invoke PX:GEOMETRY:SKEWING."""
        self._update_matrix()
        return skewing.apply(image, skew_offset=self.offset_spin.value())
