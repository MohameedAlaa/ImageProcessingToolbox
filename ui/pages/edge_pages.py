"""Dedicated GUI tool pages for Edge Detection (5 operations)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.edges import (
    combined_edges,
    diagonal_edge,
    laplacian,
    sobel_gradient_pipeline,
    sobel_horizontal,
    sobel_vertical,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.kernel_view import KernelMatrixView


class _SingleEdgeBasePage(BaseToolPage):
    """Shared base for Laplacian, Horizontal Sobel, Vertical Sobel, and Diagonal Edge."""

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
    ) -> None:
        self._module = module
        super().__init__(
            tool_id=tool_id,
            title=title,
            subtitle=subtitle,
            source_file="main (7).cpp",
            image_state=image_state,
            academic_info={
                "overview": f"Convolves grayscale intensities using the 3×3 {title} kernel in signed float32 (CV_32F).",
                "concept": concept,
                "formula": formula,
                "parameters": "Precision = CV_32F, Visualization = Magnitude |R|",
                "output": "Highlights intensity transitions without discarding negative gradient/derivative responses.",
            },
            has_parameters=True,
            default_save_name=f"{tool_id}.png",
            processed_title="Edge Response",
            parent=parent,
        )
        self.clear_no_params_notice()

        self.controls_layout.addWidget(QLabel("Visualization Mode:"))
        self.vis_combo = QComboBox()
        self.vis_combo.setMinimumWidth(0)
        self.vis_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.vis_combo.setMinimumContentsLength(12)
        self.vis_combo.addItem("Magnitude |Response| (Recommended)", "magnitude")
        self.vis_combo.addItem("Signed Normalized (Min–Max)", "signed")
        self.vis_combo.currentIndexChanged.connect(self._on_vis_changed)
        self.controls_layout.addWidget(self.vis_combo)

        self.kernel_view = KernelMatrixView(
            title=f"{title} Kernel (3×3)",
            matrix=module.KERNEL,
            divisor=None,
            precision=0,
        )
        self.controls_layout.addWidget(self.kernel_view)
        self.controls_layout.addStretch(1)

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (str(self.vis_combo.currentData()),)

    def _update_param_text(self) -> None:
        mode = self.vis_combo.currentData()
        label = "Magnitude |R|" if mode == "magnitude" else "Signed Min-Max"
        self.academic_panel.set_parameters(f"Precision = CV_32F, Visualization = {label}")

    def _on_vis_changed(self) -> None:
        self._update_param_text()
        self.schedule_auto_run(10)

    def reset_parameters(self) -> None:
        self.vis_combo.blockSignals(True)
        try:
            self.vis_combo.setCurrentIndex(0)
        finally:
            self.vis_combo.blockSignals(False)
        self._update_param_text()
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        return {
            "Convolution Depth": "CV_32F (Signed 32-bit Float)",
            "Visualization": str(self.vis_combo.currentText()),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Collect visualization mode ('magnitude' or 'signed') and invoke edge module."""
        mode = str(self.vis_combo.currentData())
        self._update_param_text()
        return self._module.apply(image, visualization=mode)


# ============================================================
# PIXELLAB GUI TOOL: LAPLACIAN EDGE DETECTION
# SEARCH TAG: PX:GUI:EDGES:LAPLACIAN
# CONNECTED OPERATION: PX:EDGES:LAPLACIAN
# PURPOSE: Display 3x3 Laplacian kernel, visualization mode selector, and edge map.
# ============================================================
class LaplacianPage(_SingleEdgeBasePage):
    """3x3 8-neighbor Laplacian edge detector."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="laplacian",
            title="Laplacian Edge Detection",
            subtitle="Isotropic second-order derivative operator using signed CV_32F convolution.",
            module=laplacian,
            concept="Responds strongly to rapid intensity changes in all directions around a center weight of -8.",
            formula="K_L = [[ 1,  1,  1],\n       [ 1, -8,  1],\n       [ 1,  1,  1]]  (CV_32F)",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: HORIZONTAL SOBEL (GY)
# SEARCH TAG: PX:GUI:EDGES:SOBEL_HORIZONTAL
# CONNECTED OPERATION: PX:EDGES:SOBEL_HORIZONTAL
# PURPOSE: Display 3x3 Gy kernel, visualization mode selector, and horizontal edges.
# ============================================================
class SobelHorizontalPage(_SingleEdgeBasePage):
    """Horizontal Sobel (Gy) edge detector."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="sobel_horizontal",
            title="Horizontal Sobel (Gy)",
            subtitle="Detect horizontal edges via vertical intensity differences (Gy) in CV_32F.",
            module=sobel_horizontal,
            concept="Computes the vertical gradient Gy across top and bottom rows, responding strongly to horizontal edges.",
            formula="Gy = [[-1, -2, -1],\n      [ 0,  0,  0],\n      [ 1,  2,  1]]  (CV_32F)",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: VERTICAL SOBEL (GX)
# SEARCH TAG: PX:GUI:EDGES:SOBEL_VERTICAL
# CONNECTED OPERATION: PX:EDGES:SOBEL_VERTICAL
# PURPOSE: Display 3x3 Gx kernel, visualization mode selector, and vertical edges.
# ============================================================
class SobelVerticalPage(_SingleEdgeBasePage):
    """Vertical Sobel (Gx) edge detector."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="sobel_vertical",
            title="Vertical Sobel (Gx)",
            subtitle="Detect vertical edges via horizontal intensity differences (Gx) in CV_32F.",
            module=sobel_vertical,
            concept="Computes the horizontal gradient Gx across left and right columns, responding strongly to vertical edges.",
            formula="Gx = [[-1, 0, 1],\n      [-2, 0, 2],\n      [-1, 0, 1]]  (CV_32F)",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: DIAGONAL EDGE DETECTION (GD)
# SEARCH TAG: PX:GUI:EDGES:DIAGONAL
# CONNECTED OPERATION: PX:EDGES:DIAGONAL
# PURPOSE: Display 3x3 GD kernel, visualization mode selector, and diagonal edges.
# ============================================================
class DiagonalEdgePage(_SingleEdgeBasePage):
    """Diagonal Edge (GD) detector."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="diagonal_edge",
            title="Diagonal Edge Detection (GD)",
            subtitle="Detect diagonal edges using the asymmetric GD kernel in signed CV_32F.",
            module=diagonal_edge,
            concept="Weights upper-left positive vs lower-right negative pixels to highlight diagonal transitions.",
            formula="GD = [[ 2,  1,  0],\n      [ 1,  0, -1],\n      [ 0, -1, -2]]  (CV_32F)",
            image_state=image_state,
            parent=parent,
        )


# ============================================================
# PIXELLAB GUI TOOL: COMBINED DIRECTIONAL EDGES
# SEARCH TAG: PX:GUI:EDGES:COMBINED
# CONNECTED OPERATION: PX:EDGES:COMBINED
# PURPOSE: Display Gy, Gx, GD kernels (w=1) and unified normalized edge response.
# ============================================================
class CombinedEdgesPage(BaseToolPage):
    """Equal-weight combination of Horizontal (Gy), Vertical (Gx), and Diagonal (GD) edges."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="combined_edges",
            title="Combined Directional Edges",
            subtitle="Combine Horizontal (Gy), Vertical (Gx), and Diagonal (GD) responses with equal weights.",
            source_file="main (7).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Sums |Gy|, |Gx|, and |GD| signed CV_32F responses with equal 1:1:1 weighting and normalizes to 0–255.",
                "concept": "Combining orthogonal and diagonal gradient magnitudes captures edge structures across all orientations.",
                "formula": "Combined = normalize(|Gy| + |Gx| + |GD|, 0, 255)\nEqual weights: 1.0 · Gy + 1.0 · Gx + 1.0 · GD",
                "parameters": "Weights: Gy=1.0, Gx=1.0, GD=1.0 (signed CV_32F)",
                "output": "Unified edge map showing horizontal, vertical, and diagonal edges simultaneously.",
            },
            has_parameters=False,
            default_save_name="combined_edges.png",
            processed_title="Combined Edges Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        kernels_col = QVBoxLayout()
        kernels_col.setSpacing(8)
        kernels_col.addWidget(KernelMatrixView("Gy — Horizontal (w=1)", sobel_horizontal.KERNEL, precision=0))
        kernels_col.addWidget(KernelMatrixView("Gx — Vertical (w=1)", sobel_vertical.KERNEL, precision=0))
        kernels_col.addWidget(KernelMatrixView("GD — Diagonal (w=1)", diagonal_edge.KERNEL, precision=0))
        self.controls_layout.addLayout(kernels_col)
        self.controls_layout.addStretch(1)

    def get_diagnostics(self) -> dict[str, str]:
        return {
            "Convolution Depth": "CV_32F (Signed 32-bit Float)",
            "Combination Formula": "|Gy| + |Gx| + |GD| (equal weights 1.0)",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:EDGES:COMBINED to merge |Gy| + |Gx| + |GD| with equal weights."""
        return combined_edges.apply(image)


# ============================================================
# PIXELLAB GUI TOOL: COMPLETE 6-STAGE SOBEL GRADIENT PIPELINE (W9)
# SEARCH TAG: PX:GUI:EDGES:SOBEL_GRADIENT_PIPELINE
# CONNECTED OPERATION: PX:EDGES:SOBEL_GRADIENT_PIPELINE
# PURPOSE: Expose Original, Gx, Gy, sqrt(Gx^2+Gy^2), Normalized, and Thresholded Binary.
# ============================================================
class SobelGradientPipelinePage(BaseToolPage):
    """Complete Lecture W9 6-stage Sobel Edge Detection Pipeline."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_details: dict[str, object] | None = None
        super().__init__(
            tool_id="sobel_gradient_pipeline",
            title="Sobel Gradient Pipeline (6-Stage)",
            subtitle="Inspect signed CV_32F Gx, Gy, Euclidean magnitude sqrt(Gx² + Gy²), normalized, and binary thresholded edges.",
            source_file="Lecture W9 (pp. 1–3)",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Executes the complete 6-stage Lecture W9 Sobel edge pipeline while preserving "
                    "signed float32 derivative values before any display normalization."
                ),
                "concept": (
                    "1. Original input -> 2. Gx (Vertical Sobel, CV_32F) -> 3. Gy (Horizontal Sobel, CV_32F) -> "
                    "4. Gradient magnitude M = sqrt(Gx² + Gy²) -> 5. Min-max normalized [0, 255] -> 6. Binary thresholded."
                ),
                "formula": (
                    "Gx = filter2D(I, CV_32F, [[-1,0,1],[-2,0,2],[-1,0,1]])\n"
                    "Gy = filter2D(I, CV_32F, [[-1,-2,-1],[0,0,0],[1,2,1]])\n"
                    "M  = sqrt(Gx² + Gy²)\n"
                    "Norm = (M - M_min) / (M_max - M_min) × 255\n"
                    "Binary = 255 if Norm >= T else 0"
                ),
                "parameters": f"Threshold = {sobel_gradient_pipeline.DEFAULT_THRESHOLD}, Stage = Thresholded Binary",
                "output": "All 6 genuine intermediate stages available simultaneously in the stage tabs.",
            },
            has_parameters=True,
            default_save_name="sobel_gradient_pipeline.png",
            processed_title="Sobel Pipeline Output",
            parent=parent,
        )
        self.clear_no_params_notice()

        ctrl_card = QFrame()
        ctrl_card.setObjectName("MatrixCell")
        ctrl_card.setMinimumWidth(0)
        ctrl_lay = QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(8, 8, 8, 8)
        ctrl_lay.setSpacing(6)

        stage_row = QHBoxLayout()
        stage_row.setSpacing(6)
        stage_lbl = QLabel("Primary Output:")
        stage_lbl.setMinimumWidth(0)
        stage_row.addWidget(stage_lbl)
        self.stage_combo = QComboBox()
        self.stage_combo.setMinimumWidth(0)
        self.stage_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.stage_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.stage_combo.setMinimumContentsLength(10)
        self.stage_combo.addItem("6. Thresholded Binary", "thresholded")
        self.stage_combo.addItem("5. Normalized Magnitude", "normalized")
        self.stage_combo.addItem("2. Gx (Vertical Sobel)", "gx")
        self.stage_combo.addItem("3. Gy (Horizontal Sobel)", "gy")
        stage_row.addWidget(self.stage_combo, stretch=1)
        ctrl_lay.addLayout(stage_row)

        t_row = QHBoxLayout()
        t_row.setSpacing(6)
        t_lbl = QLabel("Binary Threshold (T):")
        t_lbl.setMinimumWidth(0)
        t_row.addWidget(t_lbl)
        t_row.addStretch(1)
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setMinimumWidth(0)
        self.threshold_spin.setMaximumWidth(86)
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setValue(sobel_gradient_pipeline.DEFAULT_THRESHOLD)
        t_row.addWidget(self.threshold_spin)
        ctrl_lay.addLayout(t_row)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setMinimumWidth(0)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(sobel_gradient_pipeline.DEFAULT_THRESHOLD)
        ctrl_lay.addWidget(self.threshold_slider)

        self.controls_layout.addWidget(ctrl_card)

        self._stats_label = QLabel("Run operation to inspect signed CV_32F Gx/Gy ranges and all 6 stages.")
        self._stats_label.setObjectName("MonoValue")
        self._stats_label.setWordWrap(True)
        self._stats_label.setMinimumWidth(0)
        self._stats_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls_layout.addWidget(self._stats_label)
        self.controls_layout.addStretch(1)

        self.comparison_canvas.setMinimumHeight(235)
        self.stage_tabs = QTabWidget()
        self.stage_tabs.setObjectName("InspectorTabs")
        self.stage_tabs.setMinimumHeight(180)

        gx_gy_tab = QWidget()
        gx_gy_lay = QHBoxLayout(gx_gy_tab)
        gx_gy_lay.setContentsMargins(0, 8, 0, 0)
        gx_gy_lay.setSpacing(10)
        self.gx_viewer = ImageViewer("2. Gx (|Vertical Sobel|)", "Gx response", show_zoom_pill=False, compact_header=True)
        self.gy_viewer = ImageViewer("3. Gy (|Horizontal Sobel|)", "Gy response", show_zoom_pill=False, compact_header=True)
        gx_gy_lay.addWidget(self.gx_viewer, stretch=1)
        gx_gy_lay.addWidget(self.gy_viewer, stretch=1)
        self.stage_tabs.addTab(gx_gy_tab, "Gx && Gy Derivatives")

        mag_bin_tab = QWidget()
        mag_bin_lay = QHBoxLayout(mag_bin_tab)
        mag_bin_lay.setContentsMargins(0, 8, 0, 0)
        mag_bin_lay.setSpacing(10)
        self.norm_viewer = ImageViewer("4–5. Normalized sqrt(Gx²+Gy²)", "Normalized magnitude", show_zoom_pill=False, compact_header=True)
        self.bin_viewer = ImageViewer("6. Thresholded Binary", "Binary edges", show_zoom_pill=False, compact_header=True)
        mag_bin_lay.addWidget(self.norm_viewer, stretch=1)
        mag_bin_lay.addWidget(self.bin_viewer, stretch=1)
        self.stage_tabs.addTab(mag_bin_tab, "Magnitude && Thresholded")

        self.visual_layout.setStretchFactor(self.comparison_canvas, 3)
        self.visual_layout.addWidget(self.stage_tabs, stretch=2)

        self.stage_combo.currentIndexChanged.connect(lambda _i: self.schedule_auto_run(10))
        self.threshold_spin.valueChanged.connect(self._on_spin_changed)
        self.threshold_slider.valueChanged.connect(self._on_slider_changed)

    def _on_spin_changed(self, val: int) -> None:
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(val)
        self.threshold_slider.blockSignals(False)
        self.schedule_auto_run()

    def _on_slider_changed(self, val: int) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(val)
        self.threshold_spin.blockSignals(False)
        self.schedule_auto_run()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.threshold_spin.value(), self.stage_combo.currentData())

    def reset_parameters(self) -> None:
        self.stage_combo.setCurrentIndex(0)
        self.threshold_spin.setValue(sobel_gradient_pipeline.DEFAULT_THRESHOLD)
        self.schedule_auto_run(10)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_details = None
        for v in (self.gx_viewer, self.gy_viewer, self.norm_viewer, self.bin_viewer):
            v.clear()

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_details:
            return {}
        d = self._last_details
        return {
            "Gx Range (CV_32F)": f"[{d['gx_min']:.1f}, {d['gx_max']:.1f}]",
            "Gy Range (CV_32F)": f"[{d['gy_min']:.1f}, {d['gy_max']:.1f}]",
            "Max Magnitude": f"{d['magnitude_max']:.1f}",
            "Edge Pixels": f"{d['edge_pixels']:,} / {d['total_pixels']:,}",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        det = sobel_gradient_pipeline.apply_detailed(
            image,
            threshold=self.threshold_spin.value(),
            output_stage=str(self.stage_combo.currentData()),
        )
        self._last_details = det
        self.gx_viewer.set_image(det["gx_display"])
        self.gy_viewer.set_image(det["gy_display"])
        self.norm_viewer.set_image(det["normalized_output"])
        self.bin_viewer.set_image(det["thresholded_output"])
        self._stats_label.setText(
            f"Gx: [{det['gx_min']:.1f}, {det['gx_max']:.1f}] · Gy: [{det['gy_min']:.1f}, {det['gy_max']:.1f}]\n"
            f"Max |G|: {det['magnitude_max']:.1f} · Edge Pixels (T={det['threshold']}): {det['edge_pixels']:,}"
        )
        return det["output_image"]
