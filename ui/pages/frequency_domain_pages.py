# ============================================================
# PIXELLAB GUI TOOL: FREQUENCY DOMAIN (DFT IDEAL LOW-PASS FILTER)
# SEARCH TAG: PX:GUI:FREQUENCY_DOMAIN:IDEAL_LOWPASS
# CONNECTED OPERATION: PX:FREQUENCY_DOMAIN:IDEAL_LOWPASS
# PURPOSE: Prepare cached forward DFT once, preserve RGB color via YCrCb luminance, & tune D0.
# ============================================================
"""Dedicated GUI tool page for Frequency Domain Ideal Circular Low-Pass Filter (DFT)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.frequency_domain import ideal_low_pass
from operations.frequency_domain.ideal_low_pass import DFTContext, IdealLowPassResult
from ui.pages.base_tool_page import BaseToolPage
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon
from ui.widgets.image_viewer import ImageViewer


class IdealLowPassDFTPage(BaseToolPage):
    """Frequency-domain Ideal Circular Low-Pass Filter using a cached forward DFT."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._dft_context: DFTContext | None = None
        self._last_result: IdealLowPassResult | None = None
        self._prepare_count: int = 0

        super().__init__(
            tool_id="ideal_low_pass_dft",
            title="Ideal Low-Pass Filter (DFT)",
            subtitle="Filter frequency components inside cutoff radius D0 using cached 2D DFT (YCrCb color-preserving for RGB).",
            source_file="ideal_low_pass_dft.cpp",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Applies an Ideal Circular Low-Pass Filter in the frequency domain using a cached forward DFT and "
                    "scaled inverse DFT. On RGB inputs, filters Y luminance in YCrCb and preserves Cr/Cb chrominance by default."
                ),
                "concept": (
                    "The DFT decomposes luminance intensities into centered frequency components after quadrant shifting. "
                    "A circular low-pass mask preserves low frequencies inside radius D0 and zeros higher frequencies outside it. "
                    "For color images, transforming only Y in YCrCb keeps natural Cr/Cb hues while DFT magnitude spectra remain grayscale. "
                    "Uncheck Preserve Color to reproduce the strict grayscale academic pipeline."
                ),
                "formula": (
                    "Magnitude = sqrt(Re^2 + Im^2)\n"
                    "DFTSHOW   = normalize(log(Magnitude + 1), 0, 1)\n"
                    "D(u, v)   = sqrt((u - M/2)^2 + (v - N/2)^2)\n"
                    "H(u, v)   = 1  if D(u, v) < D0  else  0\n"
                    "Color RGB = BGR -> YCrCb -> IDFT(Y) + Cr/Cb -> BGR"
                ),
                "parameters": f"D0 = {ideal_low_pass.DEFAULT_CUTOFF_RADIUS}, Color = YCrCb Luminance",
                "output": (
                    "Smoothed image cropped to original size (color-preserving RGB by default, or Grayscale): "
                    "smaller D0 removes more high-frequency detail; sharp ideal cutoffs can introduce ringing near strong edges."
                ),
            },
            has_parameters=True,
            allow_save=True,
            default_save_name="ideal_low_pass_dft.png",
            processed_title="Filtered Output (IDFT)",
            parent=parent,
        )
        self.clear_no_params_notice()

        # Workflow CTA: explicit "Prepare & Run" in manual mode, "Recalculate" in Auto Run mode.
        self._auto_run_button_label = "Recalculate"
        self._manual_run_button_label = "Prepare & Run"
        self._update_run_button_appearance()
        self.run_btn.setToolTip(
            "Compute and cache forward DFT spectra once, then filter with D0 (F5)"
        )

        # ---- Right Inspector: Cutoff Radius (D0) Controls ----
        ctrl_card = QFrame()
        ctrl_card.setObjectName("MatrixCell")
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 10, 10, 10)
        ctrl_layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.addWidget(QLabel("Cutoff Radius (D0)"))
        header_row.addStretch(1)
        self.d0_spin = QSpinBox()
        self.d0_spin.setRange(0, 512)
        self.d0_spin.setValue(ideal_low_pass.DEFAULT_CUTOFF_RADIUS)
        self.d0_spin.setToolTip("Cutoff radius D0 in frequency pixels (0 .. max radius)")
        header_row.addWidget(self.d0_spin)
        ctrl_layout.addLayout(header_row)

        self.d0_slider = QSlider(Qt.Orientation.Horizontal)
        self.d0_slider.setRange(0, 512)
        self.d0_slider.setValue(ideal_low_pass.DEFAULT_CUTOFF_RADIUS)
        self.d0_slider.setToolTip("Drag to interactively filter cached DFT without recomputing forward DFT")
        ctrl_layout.addWidget(self.d0_slider)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.d0_preset_buttons: dict[int, QPushButton] = {}
        for d0_value in (30, 100):
            btn = QPushButton(f"D0={d0_value}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumWidth(0)
            btn.setToolTip(f"Set cutoff radius to {d0_value} (Lab 14 example)")
            btn.clicked.connect(lambda _c=False, v=d0_value: self.d0_spin.setValue(v))
            preset_row.addWidget(btn)
            self.d0_preset_buttons[d0_value] = btn
        ctrl_layout.addLayout(preset_row)

        self.max_radius_label = QLabel("Max Radius: Prepare spectrum to compute bounds")
        self.max_radius_label.setObjectName("MonoValue")
        self.max_radius_label.setWordWrap(True)
        ctrl_layout.addWidget(self.max_radius_label)

        hint = QLabel(
            "D0 sets the radius of low frequencies kept around the shifted center. "
            "Forward DFT runs once; slider changes reuse the cached spectrum."
        )
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        ctrl_layout.addWidget(hint)
        self.controls_layout.addWidget(ctrl_card)

        # ---- Color Handling Card ----
        color_card = QFrame()
        color_card.setObjectName("MatrixCell")
        color_layout = QVBoxLayout(color_card)
        color_layout.setContentsMargins(10, 8, 10, 8)
        color_layout.setSpacing(6)

        self.preserve_color_checkbox = QCheckBox("Preserve Color via YCrCb Luminance")
        self.preserve_color_checkbox.setChecked(True)
        self.preserve_color_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        color_layout.addWidget(self.preserve_color_checkbox)

        self._color_note_label = QLabel(
            "Filters only Y luminance while keeping Cr/Cb hues intact on RGB inputs; "
            "uncheck for Academic Grayscale output."
        )
        self._color_note_label.setObjectName("MutedText")
        self._color_note_label.setWordWrap(True)
        color_layout.addWidget(self._color_note_label)
        self.controls_layout.addWidget(color_card)

        self._padded_info_label = QLabel("Spectrum State: Not prepared")
        self._padded_info_label.setObjectName("MutedText")
        self._padded_info_label.setWordWrap(True)
        self.controls_layout.addWidget(self._padded_info_label)
        self.controls_layout.addStretch(1)

        # ---- Left Workspace Secondary Panel: Spectra & Low-Pass Mask Tabs ----
        self.spectrum_tabs = QTabWidget()
        self.spectrum_tabs.setObjectName("InspectorTabs")
        self.spectrum_tabs.setUsesScrollButtons(False)
        self.spectrum_tabs.setMinimumHeight(200)

        spec_pair_tab = QWidget()
        spec_pair_layout = QHBoxLayout(spec_pair_tab)
        spec_pair_layout.setContentsMargins(0, 8, 0, 0)
        spec_pair_layout.setSpacing(10)
        self.spectrum_before_viewer = ImageViewer(
            "Spectrum (Before Shift)",
            "Unshifted DFT magnitude spectrum",
            show_zoom_pill=False,
            compact_header=True,
        )
        self.spectrum_centered_viewer = ImageViewer(
            "Centered Spectrum",
            "Centered DFT magnitude spectrum",
            show_zoom_pill=False,
            compact_header=True,
        )
        spec_pair_layout.addWidget(self.spectrum_before_viewer, stretch=1)
        spec_pair_layout.addWidget(self.spectrum_centered_viewer, stretch=1)
        self.spectrum_tabs.addTab(
            spec_pair_tab,
            make_icon("activity", PALETTE["text_secondary"], 12),
            "DFT Spectra (Before vs. Centered)",
        )

        padded_tab = QWidget()
        padded_lay = QHBoxLayout(padded_tab)
        padded_lay.setContentsMargins(0, 8, 0, 0)
        self.padded_input_viewer = ImageViewer(
            "Optimal Zero-Padded Input",
            "Zero-padded spatial DFT input (M×N)",
            show_zoom_pill=False,
            compact_header=True,
        )
        padded_lay.addWidget(self.padded_input_viewer, stretch=1)
        self.spectrum_tabs.addTab(
            padded_tab,
            make_icon("image", PALETTE["text_secondary"], 12),
            "Padded Input",
        )

        mask_pair_tab = QWidget()
        mask_pair_layout = QHBoxLayout(mask_pair_tab)
        mask_pair_layout.setContentsMargins(0, 8, 0, 0)
        mask_pair_layout.setSpacing(10)
        self.mask_viewer = ImageViewer(
            "Ideal Low-Pass Mask (H)",
            "Circular passband mask",
            show_zoom_pill=False,
            compact_header=True,
        )
        self.filtered_spectrum_viewer = ImageViewer(
            "Filtered Spectrum",
            "Masked magnitude spectrum",
            show_zoom_pill=False,
            compact_header=True,
        )
        mask_pair_layout.addWidget(self.mask_viewer, stretch=1)
        mask_pair_layout.addWidget(self.filtered_spectrum_viewer, stretch=1)
        self.spectrum_tabs.addTab(
            mask_pair_tab,
            make_icon("frequency", PALETTE["text_secondary"], 12),
            "Filter Mask && Masked Spectrum",
        )

        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.spectrum_tabs, stretch=2)

        # Debounce rapid slider drags while ensuring immediate cached updates
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(25)
        self._debounce_timer.timeout.connect(self._apply_from_cache)

        self.d0_slider.valueChanged.connect(self._on_slider_changed)
        self.d0_spin.valueChanged.connect(self._on_spin_changed)
        self.preserve_color_checkbox.toggled.connect(self._on_preserve_color_toggled)
        self._set_radius_controls_enabled(False)

    def _set_radius_controls_enabled(self, enabled: bool) -> None:
        self.d0_slider.setEnabled(enabled)
        self.d0_spin.setEnabled(enabled)

    def _clear_frequency_views(self) -> None:
        self.spectrum_before_viewer.clear()
        self.spectrum_centered_viewer.clear()
        self.mask_viewer.clear()
        self.filtered_spectrum_viewer.clear()

    def _sync_radius_bounds(self, max_radius: int, value: int) -> None:
        self.d0_slider.blockSignals(True)
        self.d0_spin.blockSignals(True)
        self.d0_slider.setRange(0, max_radius)
        self.d0_spin.setRange(0, max_radius)
        clamped = max(0, min(value, max_radius))
        self.d0_slider.setValue(clamped)
        self.d0_spin.setValue(clamped)
        self.d0_slider.blockSignals(False)
        self.d0_spin.blockSignals(False)

    def _sync_color_handling_state(self, image: np.ndarray | None) -> None:
        if image is None:
            self.preserve_color_checkbox.setEnabled(True)
            self._color_note_label.setText(
                "Filters Y luminance in YCrCb (preserving Cr/Cb hues) on RGB inputs; "
                "uncheck for Academic Grayscale."
            )
            return
        if image.ndim == 2:
            self.preserve_color_checkbox.setEnabled(False)
            self._color_note_label.setText(
                "Grayscale input — single intensity channel transformed directly."
            )
        else:
            self.preserve_color_checkbox.setEnabled(True)
            self._color_note_label.setText(
                "Filters Y luminance while preserving Cr/Cb chrominance (uncheck for Academic Grayscale)."
            )

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.d0_spin.value(), self.preserve_color_checkbox.isChecked())

    def _on_preserve_color_toggled(self, _checked: bool) -> None:
        """Invalidate cached DFT whenever color mode changes."""
        self._debounce_timer.stop()
        self._dft_context = None
        self._last_result = None
        self._last_cache_key = None
        self._clear_frequency_views()
        self._set_radius_controls_enabled(False)
        self._padded_info_label.setText("Spectrum State: Re-preparation required (color mode changed)")
        self._update_academic_params()
        self.schedule_auto_run(10)

    def _update_academic_params(self) -> None:
        d0 = self.d0_spin.value()
        img = self._image_state.get_image()
        if img is not None and img.ndim == 2:
            color_str = "Grayscale (1 ch)"
        elif self.preserve_color_checkbox.isChecked():
            color_str = "YCrCb Luminance (Color Preserved)"
        else:
            color_str = "Academic Grayscale (RGB -> Gray)"

        if self._dft_context is None:
            self.academic_panel.set_parameters(f"D0 = {d0} px, Color = {color_str}")
        else:
            ctx = self._dft_context
            self.academic_panel.set_parameters(
                f"D0 = {d0} px (max {ctx.max_radius}), Padded = {ctx.padded_cols}×{ctx.padded_rows} "
                f"→ Output = {ctx.original_cols}×{ctx.original_rows}, Color = {color_str}"
            )

    def on_image_changed(self, image: np.ndarray | None) -> None:
        """Invalidate cached forward DFT context whenever a different image is loaded."""
        self._debounce_timer.stop()
        self._dft_context = None
        self._last_result = None
        self._clear_frequency_views()
        self._set_radius_controls_enabled(False)
        self._sync_color_handling_state(image)

        if image is None:
            self._sync_radius_bounds(512, ideal_low_pass.DEFAULT_CUTOFF_RADIUS)
            self.max_radius_label.setText("Max Radius: Prepare spectrum to compute bounds")
            self._padded_info_label.setText("Spectrum State: Not prepared")
            self._update_academic_params()
            return

        r, c = image.shape[:2]
        m, n = ideal_low_pass.compute_optimal_dft_shape(r, c)
        max_r = max(1, min(m, n) // 2)
        default_d0 = min(ideal_low_pass.DEFAULT_CUTOFF_RADIUS, max_r)
        self._sync_radius_bounds(max_r, default_d0)
        self.max_radius_label.setText(f"Dynamic Range: 0 – {max_r} px  (D0 default = {default_d0})")
        self._padded_info_label.setText(
            f"Spectrum State: Pending  ·  Padded DFT will use {n} × {m} px (cropped back to {c} × {r} px)"
        )
        self._update_academic_params()

    def _on_slider_changed(self, value: int) -> None:
        self.d0_spin.blockSignals(True)
        self.d0_spin.setValue(value)
        self.d0_spin.blockSignals(False)
        self._update_academic_params()
        if self._dft_context is not None:
            self._debounce_timer.start()
        elif self._image_state.auto_run_enabled and self._is_active_page and self._image_state.has_image():
            self.schedule_auto_run(25)

    def _on_spin_changed(self, value: int) -> None:
        self.d0_slider.blockSignals(True)
        self.d0_slider.setValue(value)
        self.d0_slider.blockSignals(False)
        self._update_academic_params()
        if self._dft_context is not None:
            self._debounce_timer.stop()
            self._apply_from_cache()
        elif self._image_state.auto_run_enabled and self._is_active_page and self._image_state.has_image():
            self.schedule_auto_run(25)

    def apply_cutoff(self, cutoff_radius: int) -> bool:
        """Apply ``cutoff_radius`` directly against cached DFT (for programmatic control/tests)."""
        if self._dft_context is None:
            return False
        clamped = max(0, min(int(cutoff_radius), self._dft_context.max_radius))
        self.d0_spin.setValue(clamped)
        return True

    def _apply_from_cache(self) -> None:
        """Update circular mask and inverse DFT from cached forward DFT without recomputing DFT."""
        if self._dft_context is None:
            return
        d0 = self.d0_spin.value()
        res = ideal_low_pass.apply_ideal_low_pass(self._dft_context, cutoff_radius=d0)
        self._last_result = res
        self._result_image = res.processed_image.copy()

        self.processed_viewer.set_image(self._result_image)
        self.mask_viewer.set_image(res.low_pass_mask)
        self.filtered_spectrum_viewer.set_image(res.filtered_spectrum)

        self._update_academic_params()
        self._last_cache_key = self._build_cache_key()
        self.comparison_canvas.set_status_text(f"Cached IDFT · D0 = {res.cutoff_radius}")
        self._refresh_diagnostics(f"Filtered from cache (D0={res.cutoff_radius})")
        self._sync_button_states()
        self.status_message.emit(
            f"Updated Ideal Low-Pass Filter with D0={res.cutoff_radius} (cached forward DFT)"
        )

    def reset_parameters(self) -> None:
        """Restore D0 to canonical default (30) and Preserve Color ON."""
        self._debounce_timer.stop()
        was_color = self.preserve_color_checkbox.isChecked()
        self.preserve_color_checkbox.blockSignals(True)
        self.preserve_color_checkbox.setChecked(True)
        self.preserve_color_checkbox.blockSignals(False)
        if not was_color:
            self._dft_context = None
            self._last_cache_key = None

        if self._dft_context is not None:
            target = min(ideal_low_pass.DEFAULT_CUTOFF_RADIUS, self._dft_context.max_radius)
            self._sync_radius_bounds(self._dft_context.max_radius, target)
            self._apply_from_cache()
        else:
            max_val = self.d0_spin.maximum()
            target = min(ideal_low_pass.DEFAULT_CUTOFF_RADIUS, max_val)
            self._sync_radius_bounds(max_val, target)
            self._update_academic_params()
            self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        ctx = self._dft_context
        if ctx is None:
            return {
                "DFT Cache": "Not prepared",
                "Forward DFT Runs": str(self._prepare_count),
            }
        color_desc = (
            "Grayscale (1 ch)"
            if ctx.color_mode == "grayscale"
            else (
                "YCrCb Luminance + Alpha (BGRA preserved)"
                if ctx.color_mode == "ycrcb_luminance_alpha"
                else "YCrCb Luminance (Cr/Cb preserved)"
            )
        )
        return {
            "DFT Cache": "Cached & Active (reused on D0 updates)",
            "Color Handling": color_desc,
            "Forward DFT Runs": str(self._prepare_count),
            "Padded DFT Dimensions": f"{ctx.padded_cols} × {ctx.padded_rows} px (even)",
            "Output Cropping": f"Cropped to {ctx.original_cols} × {ctx.original_rows} px",
            "Max Cutoff Radius": f"{ctx.max_radius} px",
            "Current Cutoff (D0)": f"{self.d0_spin.value()} px",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Compute forward DFT once, cache spectra, apply D0 mask, and run scaled IDFT."""
        preserve_color = self.preserve_color_checkbox.isChecked()

        # GUI STAGE 1: Prepare & cache forward DFT + before/after magnitude spectra.
        ctx = ideal_low_pass.prepare_dft(image, preserve_color=preserve_color)
        self._dft_context = ctx
        self._prepare_count += 1

        # GUI STAGE 2: Configure dynamic D0 slider/spinbox bounds from padded DFT dimensions.
        initial_d0 = min(self.d0_spin.value(), ctx.max_radius)
        self._sync_radius_bounds(ctx.max_radius, initial_d0)
        self._set_radius_controls_enabled(True)
        self.max_radius_label.setText(f"Dynamic Range: 0 – {ctx.max_radius} px")
        self._padded_info_label.setText(
            f"Spectrum State: Cached (#{self._prepare_count})  ·  DFT = {ctx.padded_cols} × {ctx.padded_rows} px"
        )

        # GUI STAGE 3: Render Padded Input, Before-Shift, and Centered DFT magnitude spectra.
        if ctx.padded_input_u8 is not None:
            self.padded_input_viewer.set_image(ctx.padded_input_u8)
        self.spectrum_before_viewer.set_image(ctx.spectrum_before_u8)
        self.spectrum_centered_viewer.set_image(ctx.spectrum_centered_u8)

        # GUI STAGE 4: Apply Ideal Circular Low-Pass Mask and run inverse DFT.
        res = ideal_low_pass.apply_ideal_low_pass(ctx, cutoff_radius=initial_d0)
        self._last_result = res
        self.mask_viewer.set_image(res.low_pass_mask)
        self.filtered_spectrum_viewer.set_image(res.filtered_spectrum)
        self._update_academic_params()
        return res.processed_image
