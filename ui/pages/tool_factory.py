# ============================================================
# PIXELLAB GUI: SHARED 33-OPERATION TOOL PAGE FACTORY
# SEARCH TAG: PX:GUI:TOOL_FACTORY
# PURPOSE: Construct any of the 33 Dashboard BaseToolPage workspaces against an
#          caller-owned ImageState so Dashboard and Editor Studio share identical
#          Parameters, Academic, Diagnostics, and intermediate visualizations
#          with zero shared mutable runtime state.
# ============================================================
"""Shared factory instantiating any of the 33 PixelLab tool pages for an isolated ImageState."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QWidget

from core.image_state import ImageState
from ui.pages.base_tool_page import BaseToolPage
from ui.pages.basics_pages import (
    ConnectivityAnalysisPage,
    GrayscaleConversionPage,
    ImageInfoPage,
    MinMaxIntensityPage,
)
from ui.pages.edge_pages import (
    CombinedEdgesPage,
    DiagonalEdgePage,
    LaplacianPage,
    SobelGradientPipelinePage,
    SobelHorizontalPage,
    SobelVerticalPage,
)
from ui.pages.frequency_domain_pages import IdealLowPassDFTPage
from ui.pages.geometry_pages import (
    FlippingPage,
    RotationPage,
    ScalingPage,
    SkewingPage,
    TranslationPage,
)
from ui.pages.histogram_pages import (
    ContrastStretchingPage,
    HistogramCalculationPage,
    HistogramEqualizationPage,
)
from ui.pages.intensity_pages import (
    BitPlaneSlicingPage,
    GrayLevelSlicingPage,
    LogarithmicPage,
    NegativePage,
    PowerGammaPage,
)
from ui.pages.morphology_pages import (
    ClosingPage,
    DilationPage,
    ErosionPage,
    MorphologicalGradientPage,
    OpeningPage,
)
from ui.pages.segmentation_pages import (
    HuffmanCompressionPage,
    IterativeThresholdingPage,
    LoGSegmentationPage,
    RegionGrowingPage,
    ThresholdSegmentationPage,
)
from ui.pages.smoothing_pages import (
    CircularFilterPage,
    ConeFilterPage,
    GaussianFilterPage,
    MaxFilterPage,
    MedianFilterPage,
    MinFilterPage,
    PyramidalFilterPage,
    TraditionalFilterPage,
)

ToolPageFactory = Callable[[ImageState, QWidget | None], BaseToolPage]

TOOL_PAGE_CLASSES: dict[str, type[BaseToolPage]] = {
    # Image Basics (4)
    "image_info": ImageInfoPage,
    "grayscale_conversion": GrayscaleConversionPage,
    "min_max_intensity": MinMaxIntensityPage,
    "connectivity_analysis": ConnectivityAnalysisPage,
    # Geometric Transformations (5)
    "translation": TranslationPage,
    "rotation": RotationPage,
    "flipping": FlippingPage,
    "scaling": ScalingPage,
    "skewing": SkewingPage,
    # Histogram Processing (3)
    "histogram_calculation": HistogramCalculationPage,
    "histogram_equalization": HistogramEqualizationPage,
    "contrast_stretching": ContrastStretchingPage,
    # Intensity Transformations (5)
    "negative": NegativePage,
    "logarithmic": LogarithmicPage,
    "power_gamma": PowerGammaPage,
    "bit_plane_slicing": BitPlaneSlicingPage,
    "gray_level_slicing": GrayLevelSlicingPage,
    # Smoothing Filters (8)
    "traditional_filter": TraditionalFilterPage,
    "pyramidal_filter": PyramidalFilterPage,
    "circular_filter": CircularFilterPage,
    "cone_filter": ConeFilterPage,
    "gaussian_filter": GaussianFilterPage,
    "median_filter": MedianFilterPage,
    "min_filter": MinFilterPage,
    "max_filter": MaxFilterPage,
    # Edge Detection (6)
    "laplacian": LaplacianPage,
    "sobel_horizontal": SobelHorizontalPage,
    "sobel_vertical": SobelVerticalPage,
    "diagonal_edge": DiagonalEdgePage,
    "combined_edges": CombinedEdgesPage,
    "sobel_gradient_pipeline": SobelGradientPipelinePage,
    # Frequency Domain (1)
    "ideal_low_pass_dft": IdealLowPassDFTPage,
    # Morphological Operations (5)
    "dilation": DilationPage,
    "erosion": ErosionPage,
    "opening": OpeningPage,
    "closing": ClosingPage,
    "morphological_gradient": MorphologicalGradientPage,
    # Segmentation & Compression (5)
    "log_segmentation": LoGSegmentationPage,
    "threshold_segmentation": ThresholdSegmentationPage,
    "iterative_thresholding": IterativeThresholdingPage,
    "region_growing": RegionGrowingPage,
    "huffman_compression": HuffmanCompressionPage,
}


def create_tool_page(
    tool_id: str,
    image_state: ImageState,
    parent: QWidget | None = None,
) -> BaseToolPage:
    """Instantiate the authentic Dashboard ``BaseToolPage`` for ``tool_id`` bound to ``image_state``."""
    cls = TOOL_PAGE_CLASSES.get(tool_id)
    if cls is None:
        raise KeyError(f"Unknown PixelLab tool_id: {tool_id!r}")
    return cls(image_state, parent=parent)
