"""Dedicated GUI tool pages for Edge Detection (5 operations)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget

from core.image_state import ImageState
from operations.edges import (
    combined_edges,
    diagonal_edge,
    laplacian,
    sobel_horizontal,
    sobel_vertical,
)
from ui.pages.base_tool_page import BaseToolPage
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
