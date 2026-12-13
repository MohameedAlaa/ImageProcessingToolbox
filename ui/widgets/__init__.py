"""Reusable custom UI widgets for PixelLab."""

from ui.widgets.academic_panel import AcademicPanel
from ui.widgets.histogram_canvas import HistogramCanvas
from ui.widgets.icons import make_icon
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.kernel_view import KernelMatrixView

__all__ = [
    "AcademicPanel",
    "HistogramCanvas",
    "ImageViewer",
    "KernelMatrixView",
    "make_icon",
]
