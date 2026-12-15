# ============================================================
# PIXELLAB EDITOR STUDIO: SHARED 25-OPERATION ADAPTER
# SEARCH TAG: PX:EDITOR:OPERATION_ADAPTER
# PURPOSE: Expose all 25 existing PixelLab algorithms cleanly to Editor Studio
#          without duplicating kernels, formulas, defaults, or validation logic.
# ============================================================
"""Unified adapter connecting Editor Studio directly to all 25 existing operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from core.capabilities import ToolCapability, get_tool_capability
from core.validation import validate_image
from editor.selection import SelectionState, build_selection_mask, composite_with_mask
from operations.basics import grayscale_conversion, image_info, min_max_intensity
from operations.edges import (
    combined_edges,
    diagonal_edge,
    laplacian,
    sobel_horizontal,
    sobel_vertical,
)
from operations.frequency_domain import ideal_low_pass
from operations.geometry import flipping, rotation, scaling, skewing, translation
from operations.histogram import histogram_calculation, histogram_equalization
from operations.intensity import (
    bit_plane_slicing,
    gray_level_slicing,
    logarithmic,
    negative,
    power_gamma,
)
from operations.morphology import dilation, erosion, structuring_element
from operations.segmentation import log_segmentation, threshold_segmentation
from operations.smoothing import (
    circular_filter,
    cone_filter,
    gaussian_filter,
    max_filter,
    median_filter,
    min_filter,
    pyramidal_filter,
    traditional_filter,
)


@dataclass(frozen=True)
class ParamSpec:
    """Metadata describing a configurable operation parameter for dynamic UI controls."""

    name: str
    label: str
    kind: Literal["int", "float", "bool", "choice"]
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float = 1.0
    decimals: int = 2
    choices: tuple[tuple[str, Any], ...] = ()
    tooltip: str = ""
    unit: str = ""


@dataclass(frozen=True)
class EditorOperationSpec:
    """Declarative specification for one reusable PixelLab operation inside Editor Studio."""

    tool_id: str
    title: str
    category: str
    source_file: str
    supports_full: bool
    supports_selection: bool
    selection_disabled_reason: str
    is_analysis_only: bool = False
    params: tuple[ParamSpec, ...] = ()
    summary: str = ""
    details: str = ""
    keywords: str = ""
    consolidated_into: str | None = None

    @property
    def capability(self) -> ToolCapability:
        """Return matching capability metadata from ``core.capabilities``."""
        return get_tool_capability(self.tool_id)


@dataclass
class DFTCacheSlot:
    """Cached forward DFT entry reused inside Editor Studio across D0 updates."""

    source_signature: tuple[int, tuple[int, ...], bool] | None = None
    context: ideal_low_pass.DFTContext | None = None


@dataclass(frozen=True)
class EditorOpExecutionResult:
    """Result returned by invoking an existing PixelLab operation through the Editor adapter."""

    tool_id: str
    output_image: np.ndarray
    raw_output_image: np.ndarray
    used_selection: bool
    is_analysis_only: bool
    diagnostics: dict[str, str] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EditorCategoryGroupSpec:
    """Static Dashboard category descriptor paired with its Editor Studio operation IDs."""

    key: str
    title: str
    icon: str
    description: str
    tool_ids: tuple[str, ...]


EDITOR_CATEGORY_ORDER: tuple[str, ...] = (
    "Image Basics",
    "Geometric Transformations",
    "Histogram Processing",
    "Intensity Transformations",
    "Smoothing Filters",
    "Edge Detection",
    "Frequency Domain",
    "Morphological Operations",
    "Segmentation",
)

EDITOR_DASHBOARD_CATEGORIES: tuple[EditorCategoryGroupSpec, ...] = (
    EditorCategoryGroupSpec(
        key="basics",
        title="Image Basics",
        icon="basics",
        description="Inspect dimensions, pixel telemetry, luminance conversion, and global bounds.",
        tool_ids=("image_info", "grayscale_conversion", "min_max_intensity"),
    ),
    EditorCategoryGroupSpec(
        key="geometry",
        title="Geometric Transformations",
        icon="geometry",
        description="Spatial affine mappings for translation, rotation, mirroring, scaling, and shear.",
        tool_ids=("translation", "rotation", "flipping", "scaling", "skewing"),
    ),
    EditorCategoryGroupSpec(
        key="histogram",
        title="Histogram Processing",
        icon="histogram",
        description="Intensity histograms and contrast equalization via Global CDF or YCrCb CLAHE.",
        tool_ids=("histogram_calculation", "histogram_equalization"),
    ),
    EditorCategoryGroupSpec(
        key="intensity",
        title="Intensity Transformations",
        icon="intensity",
        description="Point-wise gray-level mapping, gamma curves, bit planes, and band slicing.",
        tool_ids=("negative", "logarithmic", "power_gamma", "bit_plane_slicing", "gray_level_slicing"),
    ),
    EditorCategoryGroupSpec(
        key="smoothing",
        title="Smoothing Filters",
        icon="smoothing",
        description="Linear spatial kernels (Traditional, Pyramidal, Circular, Cone, Gaussian) and order-statistic filters (Median, Min, Max).",
        tool_ids=(
            "traditional_filter",
            "pyramidal_filter",
            "circular_filter",
            "cone_filter",
            "gaussian_filter",
            "median_filter",
            "min_filter",
            "max_filter",
        ),
    ),
    EditorCategoryGroupSpec(
        key="edges",
        title="Edge Detection",
        icon="edges",
        description="First and second derivative spatial operators for directional and combined edges.",
        tool_ids=("laplacian", "sobel_horizontal", "sobel_vertical", "diagonal_edge", "combined_edges"),
    ),
    EditorCategoryGroupSpec(
        key="frequency_domain",
        title="Frequency Domain",
        icon="frequency",
        description="Centered 2D DFT low-pass frequency filtering with luminance preservation.",
        tool_ids=("ideal_low_pass_dft",),
    ),
    EditorCategoryGroupSpec(
        key="morphology",
        title="Morphological Operations",
        icon="morphology",
        description="Threshold to binary (T=128) and expand or shrink structures via 9×9 structuring elements.",
        tool_ids=("dilation", "erosion"),
    ),
    EditorCategoryGroupSpec(
        key="segmentation",
        title="Segmentation",
        icon="segmentation",
        description="Isolate edge-based LoG boundaries (5×5 kernel) and global threshold masks (T=128).",
        tool_ids=("log_segmentation", "threshold_segmentation"),
    ),
)

_EDGE_VIS_PARAM = ParamSpec(
    name="visualization",
    label="Visualization Mode",
    kind="choice",
    default="magnitude",
    choices=(
        ("Magnitude |Response|", "magnitude"),
        ("Signed Normalized (Min–Max)", "signed"),
    ),
    tooltip="Display |R| gradient magnitude or min-max signed response.",
)

EDITOR_OPERATIONS: dict[str, EditorOperationSpec] = {
    # ---- A. Image Basics (3) ----
    "image_info": EditorOperationSpec(
        tool_id="image_info",
        title="Image Information",
        category="Image Basics",
        source_file="main (1).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Image Information inspects global dimensions and pixel coordinates without modifying pixels.",
        is_analysis_only=True,
        params=(
            ParamSpec(
                "row",
                "Inspect Row",
                "int",
                0,
                minimum=0,
                maximum=16383,
                step=1,
                unit=" px",
                tooltip="Zero-based row index (y coordinate) within [0, height - 1].",
            ),
            ParamSpec(
                "col",
                "Inspect Col",
                "int",
                0,
                minimum=0,
                maximum=16383,
                step=1,
                unit=" px",
                tooltip="Zero-based column index (x coordinate) within [0, width - 1].",
            ),
        ),
        summary="Inspect image dimensions, channels, bit depth, and pixel intensity at (row, col).",
        details="Reads array metadata and samples origin (0, 0) plus user-specified (row, col) without altering pixels.",
        keywords="metadata width height channels bgr rgb pixel coordinate origin depth inspect",
    ),
    "grayscale_conversion": EditorOperationSpec(
        tool_id="grayscale_conversion",
        title="Grayscale Conversion",
        category="Image Basics",
        source_file="main.cpp (BGR2GRAY)",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Convert color pixels into 8-bit single-channel luminance grayscale.",
        details="Formula: Y = 0.299 R + 0.587 G + 0.114 B (cv2.COLOR_BGR2GRAY). Supports partial region desaturation via selection mask.",
        keywords="luminance gray monochrome bgr2gray black white desaturate",
    ),
    "min_max_intensity": EditorOperationSpec(
        tool_id="min_max_intensity",
        title="Min & Max Intensity",
        category="Image Basics",
        source_file="main (2).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Min & Max Intensity scans global grayscale extrema across the full image.",
        summary="Find global darkest (min) and brightest (max) luminance intensities and their coordinates.",
        details="Converts color images to grayscale luminance and locates global min/max pixel values and coordinates.",
        keywords="min max extrema darkest brightest dynamic range scan",
    ),
    # ---- B. Geometric Transformations (5 — full-image coordinate warps) ----
    "translation": EditorOperationSpec(
        tool_id="translation",
        title="Translation",
        category="Geometric Transformations",
        source_file="main (3).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Translation warps the full canvas coordinate grid (Tx, Ty) across image boundaries.",
        params=(
            ParamSpec(
                "tx",
                "Shift X (Tx)",
                "float",
                translation.DEFAULT_TX,
                minimum=-2000.0,
                maximum=2000.0,
                step=5.0,
                decimals=1,
                unit=" px",
                tooltip="Horizontal pixel shift (+ right, - left). Academic default: 50.0 px.",
            ),
            ParamSpec(
                "ty",
                "Shift Y (Ty)",
                "float",
                translation.DEFAULT_TY,
                minimum=-2000.0,
                maximum=2000.0,
                step=5.0,
                decimals=1,
                unit=" px",
                tooltip="Vertical pixel shift (+ down, - up). Academic default: 50.0 px.",
            ),
        ),
        summary="Shift all image pixels horizontally (Tx) and vertically (Ty) using a 2×3 affine matrix.",
        details="Matrix: [[1, 0, Tx], [0, 1, Ty]] applied via cv2.warpAffine preserving full output frame size.",
        keywords="shift move offset tx ty warpAffine matrix",
    ),
    "rotation": EditorOperationSpec(
        tool_id="rotation",
        title="Rotation (Manual Matrix)",
        category="Geometric Transformations",
        source_file="main (3).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Rotation pivots global image coordinates around the full frame center.",
        params=(
            ParamSpec(
                "angle",
                "Rotation Angle",
                "float",
                rotation.DEFAULT_ANGLE,
                minimum=-360.0,
                maximum=360.0,
                step=5.0,
                decimals=1,
                unit="°",
                tooltip="Counterclockwise rotation angle around image center in degrees (default 45.0°).",
            ),
            ParamSpec(
                "scale",
                "Uniform Scale",
                "float",
                rotation.DEFAULT_SCALE,
                minimum=0.1,
                maximum=5.0,
                step=0.1,
                decimals=2,
                unit="×",
                tooltip="Isotropic zoom multiplier during rotation (default 1.00×).",
            ),
        ),
        summary="Rotate image around frame center using the manual trigonometric rotation matrix.",
        details="Manual matrix from main (3).cpp: alpha = scale*cos(theta), beta = scale*sin(theta) around (cols/2, rows/2).",
        keywords="rotate angle degree trig center manual matrix",
    ),
    "flipping": EditorOperationSpec(
        tool_id="flipping",
        title="Flipping",
        category="Geometric Transformations",
        source_file="main (3).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Flipping mirrors the entire image across global axes.",
        params=(
            ParamSpec(
                "flip_code",
                "Flip Axis",
                "choice",
                flipping.FLIP_X,
                choices=(
                    ("0 — Vertical Flip (X-axis)", flipping.FLIP_X),
                    ("1 — Horizontal Flip (Y-axis)", flipping.FLIP_Y),
                    ("-1 — Both Axes (180°)", flipping.FLIP_BOTH),
                ),
                tooltip="OpenCV cv2.flip axis code: 0 vertical, 1 horizontal, -1 both axes.",
            ),
        ),
        summary="Mirror the image vertically (code 0), horizontally (code 1), or across both axes (code -1).",
        details="Executes cv2.flip directly on all channels without modifying source pixels.",
        keywords="mirror flip vertical horizontal both axes",
    ),
    "scaling": EditorOperationSpec(
        tool_id="scaling",
        title="Scaling (2x Nearest)",
        category="Geometric Transformations",
        source_file="main (3).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Scaling resizes spatial output dimensions and cannot composite inside a sub-region mask.",
        params=(
            ParamSpec(
                "mode",
                "Scaling Mode",
                "choice",
                scaling.MODE_ACADEMIC,
                choices=(
                    ("Academic (Top-Left Crop + 2×)", scaling.MODE_ACADEMIC),
                    ("Custom (Full Image X/Y)", scaling.MODE_CUSTOM),
                    ("ROI Zoom (Top-Left Region, Lab 04)", scaling.MODE_ROI_ZOOM),
                ),
                tooltip="Academic: top-left quarter crop + 2× INTER_NEAREST. Custom: full-image X/Y scaling. ROI Zoom: top-left region zoom.",
            ),
            ParamSpec(
                "scale_x",
                "Custom Scale X",
                "float",
                scaling.DEFAULT_CUSTOM_SCALE_X,
                minimum=scaling.MIN_CUSTOM_SCALE,
                maximum=scaling.MAX_CUSTOM_SCALE,
                step=0.25,
                decimals=2,
                unit="×",
                tooltip="Horizontal factor [0.25..4.00] used in Custom / ROI Zoom mode.",
            ),
            ParamSpec(
                "scale_y",
                "Custom Scale Y",
                "float",
                scaling.DEFAULT_CUSTOM_SCALE_Y,
                minimum=scaling.MIN_CUSTOM_SCALE,
                maximum=scaling.MAX_CUSTOM_SCALE,
                step=0.25,
                decimals=2,
                unit="×",
                tooltip="Vertical factor [0.25..4.00] used in Custom / ROI Zoom mode.",
            ),
            ParamSpec(
                "roi_div_x",
                "ROI Div X",
                "float",
                scaling.DEFAULT_ROI_DIV_X,
                minimum=scaling.MIN_ROI_DIVISOR,
                maximum=scaling.MAX_ROI_DIVISOR,
                step=0.5,
                decimals=2,
                tooltip="ROI horizontal divisor [1.0..8.0] used in ROI Zoom mode.",
            ),
            ParamSpec(
                "roi_div_y",
                "ROI Div Y",
                "float",
                scaling.DEFAULT_ROI_DIV_Y,
                minimum=scaling.MIN_ROI_DIVISOR,
                maximum=scaling.MAX_ROI_DIVISOR,
                step=0.5,
                decimals=2,
                tooltip="ROI vertical divisor [1.0..8.0] used in ROI Zoom mode.",
            ),
        ),
        summary="Zoom top-left quadrant 2× via nearest-neighbor (Academic) or resize full image (Custom).",
        details="Academic: Rect(0, 0, cols//2, rows//2) resized 2× with INTER_NEAREST. Custom: full-image resize [0.25×..4.00×].",
        keywords="resize zoom crop nearest academic custom aspect ratio",
    ),
    "skewing": EditorOperationSpec(
        tool_id="skewing",
        title="Skewing (3-Point Affine)",
        category="Geometric Transformations",
        source_file="main (3).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Skewing solves a global 3-point affine warp across the full canvas.",
        params=(
            ParamSpec(
                "skew_offset",
                "Source X Offset",
                "float",
                skewing.DEFAULT_SKEW_OFFSET,
                minimum=-500.0,
                maximum=500.0,
                step=5.0,
                decimals=1,
                unit=" px",
                tooltip="Bottom-left source control point x-offset solved via 3-point LU system (default 30.0 px).",
            ),
        ),
        summary="Apply horizontal shear using a 3-point affine linear system solver.",
        details="Maps (0,0), (cols-1,0), (skew_offset,rows-1) -> bottom-left (0,rows-1) via linear 3×3 solver + warpAffine.",
        keywords="shear skew affine 3-point solver linear matrix",
    ),
    # ---- C. Histogram Processing (2) ----
    "histogram_calculation": EditorOperationSpec(
        tool_id="histogram_calculation",
        title="Histogram Calculation",
        category="Histogram Processing",
        source_file="main (4).cpp",
        supports_full=True,
        supports_selection=False,
        selection_disabled_reason="Histogram Calculation summarizes global 0–255 intensity bin statistics across the full image.",
        summary="Compute 256-bin grayscale intensity distribution and active level count.",
        details="Counts pixel frequencies per gray level [0..255] via vectorized np.bincount matching main (4).cpp.",
        keywords="bins frequencies distribution count 0-255 histogram chart",
    ),
    "histogram_equalization": EditorOperationSpec(
        tool_id="histogram_equalization",
        title="Histogram Equalization",
        category="Histogram Processing",
        source_file="main (4).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "mode",
                "Algorithm Mode",
                "choice",
                histogram_equalization.MODE_CLAHE,
                choices=(
                    ("CLAHE (Adaptive Contrast Limited)", histogram_equalization.MODE_CLAHE),
                    ("Classic Global HE (cv2.equalizeHist)", histogram_equalization.MODE_CLASSIC),
                ),
                tooltip="CLAHE limits local noise amplification; Classic applies global CDF equalization.",
            ),
            ParamSpec(
                "clip_limit",
                "CLAHE Clip Limit",
                "float",
                histogram_equalization.DEFAULT_CLIP_LIMIT,
                minimum=histogram_equalization.MIN_CLIP_LIMIT,
                maximum=histogram_equalization.MAX_CLIP_LIMIT,
                step=0.5,
                decimals=1,
                tooltip="Contrast amplification ceiling per tile [0.5..40.0] in CLAHE mode (default 2.0).",
            ),
            ParamSpec(
                "tile_grid_size",
                "CLAHE Tile Grid (N×N)",
                "int",
                histogram_equalization.DEFAULT_TILE_GRID_SIZE,
                minimum=histogram_equalization.MIN_TILE_GRID_SIZE,
                maximum=histogram_equalization.MAX_TILE_GRID_SIZE,
                step=2,
                unit="×N",
                tooltip="Number of local N×N grid tiles for adaptive CLAHE histogram computation [2..32].",
            ),
            ParamSpec(
                "preserve_color",
                "Preserve Color via YCrCb Luminance",
                "bool",
                True,
                tooltip="Equalize Y luminance in YCrCb and keep Cr/Cb chroma unchanged (avoids RGB color shifts).",
            ),
        ),
        summary="Enhance local (CLAHE) or global (Classic) contrast while preserving color via YCrCb luminance.",
        details="CLAHE (cv2.createCLAHE) or Classic global CDF (cv2.equalizeHist) on Y luminance (BGR) or 2D gray.",
        keywords="contrast stretch cdf equalizeHist clahe adaptive luminance ycrcb clip limit tile grid",
    ),
    # ---- D. Intensity Transformations (5) ----
    "negative": EditorOperationSpec(
        tool_id="negative",
        title="Image Negative",
        category="Intensity Transformations",
        source_file="main (5).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Invert grayscale luminance using s = 255 - r.",
        details="Converts color images to grayscale luminance and subtracts every intensity from 255.",
        keywords="invert reverse negative 255-r",
    ),
    "logarithmic": EditorOperationSpec(
        tool_id="logarithmic",
        title="Logarithmic",
        category="Intensity Transformations",
        source_file="main (5).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Expand dark shadow detail and compress highlights using log(r + 1).",
        details="Computes log(r + 1) in float32 and min-max normalizes output back to [0..255] uint8 grayscale.",
        keywords="log dynamic range compress dark shadow expand",
    ),
    "power_gamma": EditorOperationSpec(
        tool_id="power_gamma",
        title="Power (Gamma)",
        category="Intensity Transformations",
        source_file="main (5).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "exponent",
                "Gamma Exponent",
                "float",
                power_gamma.DEFAULT_EXPONENT,
                minimum=0.1,
                maximum=5.0,
                step=0.1,
                decimals=2,
                tooltip="Power-law exponent applied to intensity r^exponent (academic default 1.50).",
            ),
        ),
        summary="Apply normalized power-law curve s = normalize(r^gamma) to reshape midtone contrast.",
        details="Evaluates r^exponent in float32 and normalizes min-max to [0..255] uint8 grayscale.",
        keywords="gamma exponent power law curve",
    ),
    "bit_plane_slicing": EditorOperationSpec(
        tool_id="bit_plane_slicing",
        title="Bit Plane Slicing",
        category="Intensity Transformations",
        source_file="main (5).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "mask",
                "Bit Plane Mask",
                "choice",
                bit_plane_slicing.DEFAULT_MASK,
                choices=tuple(
                    (f"Mask {val} (Bit {idx}, 2^{idx})", val)
                    for idx, val in enumerate(bit_plane_slicing.VALID_MASKS)
                ),
                tooltip="Single-bit power-of-two mask (1..128) extracted via bitwise AND; academic default 64 (Bit 6).",
            ),
        ),
        summary="Isolate one binary bit plane (1..128) into a high-contrast 0 / 255 image.",
        details="Outputs 255 where (r & mask) != 0, otherwise 0 on 8-bit grayscale luminance.",
        keywords="binary mask bit bitwise and 64 plane",
    ),
    "gray_level_slicing": EditorOperationSpec(
        tool_id="gray_level_slicing",
        title="Gray Level Slicing",
        category="Intensity Transformations",
        source_file="main (5).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "lower",
                "Lower Bound (>)",
                "int",
                gray_level_slicing.DEFAULT_LOWER,
                minimum=0,
                maximum=254,
                step=1,
                tooltip="Strict lower threshold; pixels strictly above lower and below upper turn 255 (default 130).",
            ),
            ParamSpec(
                "upper",
                "Upper Bound (<)",
                "int",
                gray_level_slicing.DEFAULT_UPPER,
                minimum=1,
                maximum=255,
                step=1,
                tooltip="Strict upper threshold; pixels inside (lower, upper) turn white 255 (default 200).",
            ),
        ),
        summary="Highlight intensities inside strict band (lower < r < upper) while preserving background.",
        details="Formula: s = 255 if (lower < r < upper) else r on 8-bit grayscale luminance.",
        keywords="band threshold range slice lower upper",
    ),
    # ---- E. Smoothing Filters (4) ----
    "traditional_filter": EditorOperationSpec(
        tool_id="traditional_filter",
        title="Traditional Filter (3×3 / 9)",
        category="Smoothing Filters",
        source_file="main (6).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Uniform 3×3 box averaging blur preserving color channels natively.",
        details="Kernel: 3×3 ones divided by 9 (float64) convolved via cv2.filter2D.",
        keywords="blur box average 3x3 smoothing noise filter",
    ),
    "pyramidal_filter": EditorOperationSpec(
        tool_id="pyramidal_filter",
        title="Pyramidal Filter (5×5 / 81)",
        category="Smoothing Filters",
        source_file="main (6).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Center-weighted 5×5 pyramidal smoothing reducing harsh box artifacts.",
        details="Kernel: 5×5 separable pyramid weights [1,2,3,2,1]^T * [1,2,3,2,1], sum/divisor = 81.",
        keywords="blur pyramid 5x5 divisor 81 weighted smoothing",
    ),
    "circular_filter": EditorOperationSpec(
        tool_id="circular_filter",
        title="Circular Filter (5×5 / 21)",
        category="Smoothing Filters",
        source_file="main (6).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Uniform 5×5 circular disk blur excluding the 4 outer corners.",
        details="Kernel: 5×5 binary disk mask with 21 unit weights (corners = 0), divisor = 21.",
        keywords="blur disk circle 5x5 divisor 21 smoothing",
    ),
    "cone_filter": EditorOperationSpec(
        tool_id="cone_filter",
        title="Cone Filter (5×5 / 25)",
        category="Smoothing Filters",
        source_file="main (6).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Radially symmetric 5×5 cone smoothing peaking at center weight 5.",
        details="Kernel: 5×5 radial cone matrix (center 5, ring 2, cardinal tips 1), divisor = 25.",
        keywords="blur radial cone 5x5 divisor 25 smoothing",
    ),
    "gaussian_filter": EditorOperationSpec(
        tool_id="gaussian_filter",
        title="Gaussian (3×3 / 16)",
        category="Smoothing Filters",
        source_file="Image_Processing_Labs_Results.pdf (Lab 12)",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Weighted 3×3 Gaussian smoothing filter preserving color channels (divisor 16).",
        details="Kernel: [[1,2,1],[2,4,2],[1,2,1]] / 16 convolved via cv2.filter2D.",
        keywords="gaussian blur 3x3 divisor 16 weighted smoothing lab 12",
    ),
    "median_filter": EditorOperationSpec(
        tool_id="median_filter",
        title="Median Filter (3×3)",
        category="Smoothing Filters",
        source_file="Image_Processing_Labs_Results.pdf (Lab 15)",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "ksize",
                "Kernel Size",
                "choice",
                median_filter.DEFAULT_KSIZE,
                choices=tuple((f"{k}×{k}", k) for k in median_filter.SUPPORTED_KSIZES),
                tooltip="Odd neighborhood window size (Academic Lab 15 default: 3×3).",
            ),
            ParamSpec(
                "mode",
                "Implementation Mode",
                "choice",
                median_filter.DEFAULT_MODE,
                choices=(
                    ("Academic Manual (Lab 15)", median_filter.MODE_ACADEMIC_MANUAL),
                    ("OpenCV cv2.medianBlur", median_filter.MODE_OPENCV),
                ),
                tooltip="Academic Manual sorted window vs OpenCV cv2.medianBlur.",
            ),
            ParamSpec(
                "preserve_color",
                "Extended Color Mode",
                "bool",
                False,
                tooltip="Filter BGR channels independently when checked; grayscale academic default when unchecked.",
            ),
        ),
        summary="Non-linear neighborhood median filter removing salt-and-pepper impulse noise.",
        details="Replaces interior pixels with local sorted-window median (Academic Manual 3×3 or OpenCV medianBlur).",
        keywords="median blur salt pepper impulse noise sorted window 3x3 lab 15 smoothing",
    ),
    "min_filter": EditorOperationSpec(
        tool_id="min_filter",
        title="Min Filter (3×3)",
        category="Smoothing Filters",
        source_file="Image_Processing_Labs_Results.pdf (Lab 15)",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "ksize",
                "Kernel Size",
                "choice",
                min_filter.DEFAULT_KSIZE,
                choices=tuple((f"{k}×{k}", k) for k in min_filter.SUPPORTED_KSIZES),
                tooltip="Odd neighborhood window size (default 3×3).",
            ),
            ParamSpec(
                "preserve_color",
                "Extended Color Mode",
                "bool",
                False,
                tooltip="Filter BGR channels independently when checked; grayscale default when unchecked.",
            ),
        ),
        summary="Order-statistic minimum filter suppressing bright salt noise specks.",
        details="Selects sorted_window(img, r, c)[0] across interior pixels while preserving borders.",
        keywords="min minimum order statistic salt noise sorted window 3x3 lab 15 smoothing",
    ),
    "max_filter": EditorOperationSpec(
        tool_id="max_filter",
        title="Max Filter (3×3)",
        category="Smoothing Filters",
        source_file="Image_Processing_Labs_Results.pdf (Lab 15)",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "ksize",
                "Kernel Size",
                "choice",
                max_filter.DEFAULT_KSIZE,
                choices=tuple((f"{k}×{k}", k) for k in max_filter.SUPPORTED_KSIZES),
                tooltip="Odd neighborhood window size (default 3×3).",
            ),
            ParamSpec(
                "preserve_color",
                "Extended Color Mode",
                "bool",
                False,
                tooltip="Filter BGR channels independently when checked; grayscale default when unchecked.",
            ),
        ),
        summary="Order-statistic maximum filter suppressing dark pepper noise specks.",
        details="Selects sorted_window(img, r, c)[-1] across interior pixels while preserving borders.",
        keywords="max maximum order statistic pepper noise sorted window 3x3 lab 15 smoothing",
    ),
    # ---- F. Edge Detection (5) ----
    "laplacian": EditorOperationSpec(
        tool_id="laplacian",
        title="Laplacian",
        category="Edge Detection",
        source_file="main (7).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(_EDGE_VIS_PARAM,),
        summary="Omnidirectional 3×3 second-derivative edge detector (center weight -8).",
        details="Kernel: [[1,1,1],[1,-8,1],[1,1,1]] convolved in CV_32F, displayed as |R| magnitude or min-max signed.",
        keywords="second derivative sharpen isotropic cv_32f edges laplacian",
    ),
    "sobel_horizontal": EditorOperationSpec(
        tool_id="sobel_horizontal",
        title="Horizontal Sobel (Gy)",
        category="Edge Detection",
        source_file="main (7).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(_EDGE_VIS_PARAM,),
        summary="Detect horizontal edge transitions via 3×3 vertical gradient kernel Gy.",
        details="Kernel Gy: [[-1,-2,-1],[0,0,0],[1,2,1]] in CV_32F.",
        keywords="gy horizontal gradient derivative sobel edges",
    ),
    "sobel_vertical": EditorOperationSpec(
        tool_id="sobel_vertical",
        title="Vertical Sobel (Gx)",
        category="Edge Detection",
        source_file="main (7).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(_EDGE_VIS_PARAM,),
        summary="Detect vertical edge transitions via 3×3 horizontal gradient kernel Gx.",
        details="Kernel Gx: [[-1,0,1],[-2,0,2],[-1,0,1]] in CV_32F.",
        keywords="gx vertical gradient derivative sobel edges",
    ),
    "diagonal_edge": EditorOperationSpec(
        tool_id="diagonal_edge",
        title="Diagonal Edge (GD)",
        category="Edge Detection",
        source_file="main (7).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(_EDGE_VIS_PARAM,),
        summary="Detect diagonal edge transitions via 3×3 directional kernel GD.",
        details="Kernel GD: [[2,1,0],[1,0,-1],[0,-1,-2]] in CV_32F.",
        keywords="gd diagonal gradient derivative sobel edges",
    ),
    "combined_edges": EditorOperationSpec(
        tool_id="combined_edges",
        title="Combined Directional Edges",
        category="Edge Detection",
        source_file="main (7).cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        summary="Combine horizontal, vertical, and diagonal Sobel magnitudes (|Gy| + |Gx| + |GD|).",
        details="Sums |Gy| + |Gx| + |GD| in CV_32F and normalizes to [0..255] uint8 edges.",
        keywords="gx gy gd gradient magnitude combined all directions edges",
    ),
    # ---- G. Frequency Domain (1) ----
    "ideal_low_pass_dft": EditorOperationSpec(
        tool_id="ideal_low_pass_dft",
        title="Ideal Low-Pass Filter (DFT)",
        category="Frequency Domain",
        source_file="ideal_low_pass_dft.cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "cutoff_radius",
                "Cutoff Radius (D0)",
                "int",
                ideal_low_pass.DEFAULT_CUTOFF_RADIUS,
                minimum=0,
                maximum=512,
                step=1,
                unit=" px",
                tooltip="Frequency passband radius D0 (strict H(u,v) = 1 if D < D0 else 0). Smaller D0 = stronger blur.",
            ),
            ParamSpec(
                "preserve_color",
                "Preserve Color via YCrCb Luminance",
                "bool",
                True,
                tooltip="Filter Y luminance in YCrCb to keep RGB/BGRA color; uncheck for pure grayscale IDFT.",
            ),
        ),
        summary="Suppress high-frequency detail cleanly in the DFT spectrum inside circular radius D0.",
        details="Even-padded optimal DFT -> quadrant swap -> mask H(u,v)=1 if D(u,v)<D0 else 0 -> IDFT + crop. Cached forward DFT speeds D0 changes.",
        keywords="dft frequency domain ideal circular low pass filter spectrum quadrant shift idft d0 cutoff ycrcb luminance",
    ),
    # ---- H. Morphological Operations (2) ----
    "dilation": EditorOperationSpec(
        tool_id="dilation",
        title="Dilation (9×9 SE)",
        category="Morphological Operations",
        source_file="02_median_dilation_erosion.cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec("threshold", "Binary Threshold", "int", structuring_element.DEFAULT_THRESHOLD, minimum=0, maximum=255, step=1),
            ParamSpec("kernel_width", "SE Width", "int", structuring_element.DEFAULT_SE_WIDTH, minimum=1, maximum=31, step=2),
            ParamSpec("kernel_height", "SE Height", "int", structuring_element.DEFAULT_SE_HEIGHT, minimum=1, maximum=31, step=2),
            ParamSpec(
                "shape",
                "SE Shape",
                "choice",
                structuring_element.DEFAULT_SE_SHAPE,
                choices=(("Rectangular", "rect"), ("Elliptical", "ellipse"), ("Cross", "cross")),
            ),
            ParamSpec(
                "mode",
                "Pipeline Mode",
                "choice",
                structuring_element.MODE_BINARY,
                choices=(("Academic Binary (THRESH_BINARY)", structuring_element.MODE_BINARY), ("Grayscale Morphology", "grayscale")),
            ),
        ),
        summary="Threshold to binary (T=128) and expand foreground structures using a 9×9 structuring element.",
        details="Grayscale -> cv2.threshold(T=128) -> SE = ones(9, 9, CV_8U) -> cv2.dilate.",
        keywords="morphology dilate dilation structuring element 9x9 binary threshold expand gap lab 17",
    ),
    "erosion": EditorOperationSpec(
        tool_id="erosion",
        title="Erosion (9×9 SE)",
        category="Morphological Operations",
        source_file="02_median_dilation_erosion.cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec("threshold", "Binary Threshold", "int", structuring_element.DEFAULT_THRESHOLD, minimum=0, maximum=255, step=1),
            ParamSpec("kernel_width", "SE Width", "int", structuring_element.DEFAULT_SE_WIDTH, minimum=1, maximum=31, step=2),
            ParamSpec("kernel_height", "SE Height", "int", structuring_element.DEFAULT_SE_HEIGHT, minimum=1, maximum=31, step=2),
            ParamSpec(
                "shape",
                "SE Shape",
                "choice",
                structuring_element.DEFAULT_SE_SHAPE,
                choices=(("Rectangular", "rect"), ("Elliptical", "ellipse"), ("Cross", "cross")),
            ),
            ParamSpec(
                "mode",
                "Pipeline Mode",
                "choice",
                structuring_element.MODE_BINARY,
                choices=(("Academic Binary (THRESH_BINARY)", structuring_element.MODE_BINARY), ("Grayscale Morphology", "grayscale")),
            ),
        ),
        summary="Threshold to binary (T=128) and shrink foreground structures using a 9×9 structuring element.",
        details="Grayscale -> cv2.threshold(T=128) -> SE = ones(9, 9, CV_8U) -> cv2.erode.",
        keywords="morphology erode erosion structuring element 9x9 binary threshold shrink speck lab 16",
    ),
    # ---- I. Segmentation (2) ----
    "log_segmentation": EditorOperationSpec(
        tool_id="log_segmentation",
        title="LoG Edge-Based Segmentation",
        category="Segmentation",
        source_file="01_edge_threshold_segmentation.cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "mode",
                "Response Mode",
                "choice",
                log_segmentation.MODE_ACADEMIC,
                choices=(
                    ("Academic Reference (CV_8UC1)", log_segmentation.MODE_ACADEMIC),
                    ("Signed Polarity View (CV_32F)", log_segmentation.MODE_SIGNED),
                ),
            ),
        ),
        summary="Convolve grayscale with the 5×5 Laplacian-of-Gaussian kernel (center +16, sum = 0).",
        details="5×5 LoG kernel convolved in CV_8UC1 + NORM_MINMAX (Academic) or CV_32F centered at 128 (Signed).",
        keywords="segmentation log laplacian gaussian 5x5 kernel edge response norm_minmax lab 18",
    ),
    "threshold_segmentation": EditorOperationSpec(
        tool_id="threshold_segmentation",
        title="Threshold-Based Segmentation",
        category="Segmentation",
        source_file="01_edge_threshold_segmentation.cpp",
        supports_full=True,
        supports_selection=True,
        selection_disabled_reason="",
        params=(
            ParamSpec(
                "threshold",
                "Threshold (T)",
                "int",
                threshold_segmentation.DEFAULT_THRESHOLD,
                minimum=0,
                maximum=255,
                step=1,
            ),
        ),
        summary="Global binary segmentation using strict gray > T -> 255 else 0 (Lab 18 default T=128).",
        details="cv2.threshold(gray, T, 255, cv2.THRESH_BINARY) with foreground/background coverage stats.",
        keywords="segmentation threshold binary mask strict greater 128 100 foreground background lab 18",
    ),
}


def get_editor_operation(tool_id: str) -> EditorOperationSpec:
    """Return ``EditorOperationSpec`` for ``tool_id`` or raise ``KeyError``."""
    if tool_id not in EDITOR_OPERATIONS:
        raise KeyError(f"Unknown Editor operation: {tool_id!r}")
    return EDITOR_OPERATIONS[tool_id]


def list_operations_by_category() -> dict[str, list[EditorOperationSpec]]:
    """Return all 25 operations ordered by the 7 active Editor categories."""
    grouped: dict[str, list[EditorOperationSpec]] = {cat: [] for cat in EDITOR_CATEGORY_ORDER}
    for spec in EDITOR_OPERATIONS.values():
        grouped[spec.category].append(spec)
    return grouped


def list_operations_by_dashboard_category(
    query: str = "",
    *,
    include_consolidated: bool = False,
) -> list[tuple[EditorCategoryGroupSpec, list[EditorOperationSpec]]]:
    """Return all 9 Dashboard categories in canonical order paired with matching Editor ops.

    By default (``include_consolidated=False``), operations consolidated into an existing
    primary Editor tool (such as ``flipping`` -> Geometry ``Flip``) are omitted from the
    visible sidebar catalog while keeping ``EDITOR_OPERATIONS`` (25) and direct execution intact.
    """
    q = query.strip()
    if not q:
        results: list[tuple[EditorCategoryGroupSpec, list[EditorOperationSpec]]] = []
        for group in EDITOR_DASHBOARD_CATEGORIES:
            ops = [
                EDITOR_OPERATIONS[tid]
                for tid in group.tool_ids
                if include_consolidated or EDITOR_OPERATIONS[tid].consolidated_into is None
            ]
            results.append((group, ops))
        return results

    matched_specs = search_editor_operations(q, include_consolidated=include_consolidated)
    matched_by_id = {spec.tool_id: spec for spec in matched_specs}
    results = []
    for group in EDITOR_DASHBOARD_CATEGORIES:
        ops = [
            EDITOR_OPERATIONS[tid]
            for tid in group.tool_ids
            if tid in matched_by_id
            and (include_consolidated or EDITOR_OPERATIONS[tid].consolidated_into is None)
        ]
        results.append((group, ops))
    return results


def search_editor_operations(
    query: str,
    category: str | None = None,
    *,
    include_consolidated: bool = False,
) -> list[EditorOperationSpec]:
    """Filter Editor operations by phrase, multi-word tokens, and aliases."""
    q = query.strip().lower()
    tokens = [tok for tok in q.split() if tok]
    scored: list[tuple[int, int, EditorOperationSpec]] = []
    order_idx = 0
    for cat in EDITOR_CATEGORY_ORDER:
        if category and category != "ALL" and cat != category:
            continue
        for spec in EDITOR_OPERATIONS.values():
            if spec.category != cat:
                continue
            if not include_consolidated and spec.consolidated_into is not None:
                continue
            if not q:
                scored.append((0, order_idx, spec))
                order_idx += 1
                continue
            title_l = spec.title.lower()
            cat_l = spec.category.lower()
            sum_l = spec.summary.lower()
            kw_l = spec.keywords.lower()
            haystack = " ".join(
                (title_l, cat_l, sum_l, spec.source_file.lower(), kw_l, spec.tool_id.lower())
            )
            if q in title_l:
                score = 0 if title_l.startswith(q) else 1
                scored.append((score, order_idx, spec))
            elif q in haystack:
                scored.append((2, order_idx, spec))
            elif len(tokens) > 1 and all(tok in haystack for tok in tokens):
                score = 1 if all(tok in title_l for tok in tokens) else 3
                scored.append((score, order_idx, spec))
            order_idx += 1
    scored.sort(key=lambda item: (item[0], item[1]))
    return [spec for _, _, spec in scored]


def _resolve_params(spec: EditorOperationSpec, overrides: dict[str, Any] | None) -> dict[str, Any]:
    resolved = {p.name: p.default for p in spec.params}
    if overrides:
        for k, v in overrides.items():
            if k in resolved:
                resolved[k] = v
    return resolved


def execute_editor_operation(
    tool_id: str,
    image: np.ndarray,
    params: dict[str, Any] | None = None,
    *,
    selection: SelectionState | None = None,
    dft_cache: DFTCacheSlot | None = None,
    dft_source_token: int | None = None,
) -> EditorOpExecutionResult:
    """Invoke the authentic underlying PixelLab module directly and optionally composite by selection."""
    validate_image(image)
    spec = get_editor_operation(tool_id)
    p = _resolve_params(spec, params)
    has_sel = selection is not None and selection.is_active

    if has_sel and not spec.supports_selection:
        raise ValueError(
            spec.selection_disabled_reason
            or f"Operation '{spec.title}' supports Full Image mode only."
        )

    src_copy = image.copy()
    diagnostics: dict[str, str] = {}
    extra: dict[str, Any] = {}

    # STEP 1: Dispatch directly to the existing Python operation module (zero algorithm duplication).
    if tool_id == "image_info":
        info = image_info.apply(src_copy, row=int(p["row"]), col=int(p["col"]))
        raw_out = src_copy
        diagnostics = {
            "Dimensions": f"{info['width']} × {info['height']} px",
            "Channels": f"{info['channels']} ({info['color_space']})",
            "Data Type": f"{info['dtype']} ({info['bit_depth']}-bit)",
            "Pixel at (0, 0)": str(info["pixel_at_origin"]),
            f"Pixel at ({info['pixel_coords'][0]}, {info['pixel_coords'][1]})": str(info["pixel_value"]),
        }
        extra = dict(info)
    elif tool_id == "grayscale_conversion":
        raw_out = grayscale_conversion.apply(src_copy)
        diagnostics = {"Output Format": f"Grayscale ({raw_out.shape[1]}×{raw_out.shape[0]})"}
    elif tool_id == "min_max_intensity":
        stats = min_max_intensity.apply(src_copy)
        raw_out = stats["gray_image"]
        diagnostics = {
            "Min Intensity": f"{stats['min_intensity']} at {stats['min_coords']}",
            "Max Intensity": f"{stats['max_intensity']} at {stats['max_coords']}",
            "Origin Gray (0, 0)": str(stats["pixel_at_origin_gray"]),
        }
        extra = {k: v for k, v in stats.items() if k != "gray_image"}
    elif tool_id == "translation":
        raw_out = translation.apply(src_copy, tx=float(p["tx"]), ty=float(p["ty"]))
        diagnostics = {"Translation": f"Tx={float(p['tx']):.1f} px, Ty={float(p['ty']):.1f} px"}
    elif tool_id == "rotation":
        raw_out = rotation.apply(src_copy, angle=float(p["angle"]), scale=float(p["scale"]))
        diagnostics = {"Angle": f"{float(p['angle']):.1f}°", "Scale": f"{float(p['scale']):.2f}×"}
    elif tool_id == "flipping":
        raw_out = flipping.apply(src_copy, flip_code=int(p["flip_code"]))
        diagnostics = {"Flip Code": str(p["flip_code"])}
    elif tool_id == "scaling":
        raw_out = scaling.apply(
            src_copy,
            mode=str(p["mode"]),
            scale_x=float(p["scale_x"]),
            scale_y=float(p["scale_y"]),
            roi_div_x=float(p["roi_div_x"]),
            roi_div_y=float(p["roi_div_y"]),
        )
        diagnostics = {
            "Mode": str(p["mode"]).upper(),
            "Output Size": f"{raw_out.shape[1]} × {raw_out.shape[0]} px",
        }
    elif tool_id == "skewing":
        raw_out = skewing.apply(src_copy, skew_offset=float(p["skew_offset"]))
        diagnostics = {"Skew X Offset": f"{float(p['skew_offset']):.1f} px"}
    elif tool_id == "histogram_calculation":
        res = histogram_calculation.apply(src_copy)
        raw_out = res["gray_image"]
        active_bins = int(np.count_nonzero(res["histogram"]))
        diagnostics = {
            "Total Pixels": f"{res['total_pixels']:,}",
            "Active Gray Levels": f"{active_bins} / 256",
        }
        extra = {"histogram": res["histogram"]}
    elif tool_id == "histogram_equalization":
        res = histogram_equalization.apply(
            src_copy,
            mode=str(p["mode"]),
            clip_limit=float(p["clip_limit"]),
            tile_grid_size=int(p["tile_grid_size"]),
            preserve_color=bool(p["preserve_color"]),
        )
        raw_out = res["equalized_image"]
        m = res["metrics"]
        diagnostics = {
            "Mode": str(res["mode"]).upper(),
            "Color Handling": str(res["color_handling"]),
            "Luminance Mean": f"{m['mean_before']:.1f} -> {m['mean_after']:.1f}",
            "Contrast Std Dev": f"{m['std_before']:.1f} -> {m['std_after']:.1f}",
        }
        extra = {"metrics": m}
    elif tool_id == "negative":
        raw_out = negative.apply(src_copy)
    elif tool_id == "logarithmic":
        raw_out = logarithmic.apply(src_copy)
    elif tool_id == "power_gamma":
        exp = float(p["exponent"])
        raw_out = power_gamma.apply(src_copy, exponent=exp)
        diagnostics = {"Exponent": f"{exp:.2f}"}
    elif tool_id == "bit_plane_slicing":
        mask_val = int(p["mask"])
        raw_out = bit_plane_slicing.apply(src_copy, mask=mask_val)
        diagnostics = {"Bit Mask": str(mask_val)}
    elif tool_id == "gray_level_slicing":
        low = int(p["lower"])
        high = int(p["upper"])
        raw_out = gray_level_slicing.apply(src_copy, lower=low, upper=high)
        diagnostics = {"Band": f"({low} < I < {high})"}
    elif tool_id == "traditional_filter":
        raw_out = traditional_filter.apply(src_copy)
        diagnostics = {"Kernel": "3×3 / 9 (float64)"}
    elif tool_id == "pyramidal_filter":
        raw_out = pyramidal_filter.apply(src_copy)
        diagnostics = {"Kernel": "5×5 / 81 (float64)"}
    elif tool_id == "circular_filter":
        raw_out = circular_filter.apply(src_copy)
        diagnostics = {"Kernel": "5×5 / 21 (float64)"}
    elif tool_id == "cone_filter":
        raw_out = cone_filter.apply(src_copy)
        diagnostics = {"Kernel": "5×5 / 25 (float64)"}
    elif tool_id == "gaussian_filter":
        raw_out = gaussian_filter.apply(src_copy)
        diagnostics = {"Kernel": "3×3 / 16 (Gaussian)"}
    elif tool_id == "median_filter":
        raw_out = median_filter.apply(
            src_copy,
            ksize=int(p["ksize"]),
            preserve_color=bool(p["preserve_color"]),
            mode=str(p["mode"]),
        )
        diagnostics = {"Kernel": f"{int(p['ksize'])}×{int(p['ksize'])} Median", "Mode": str(p["mode"])}
    elif tool_id == "min_filter":
        raw_out = min_filter.apply(
            src_copy,
            ksize=int(p["ksize"]),
            preserve_color=bool(p["preserve_color"]),
        )
        diagnostics = {"Kernel": f"{int(p['ksize'])}×{int(p['ksize'])} Min"}
    elif tool_id == "max_filter":
        raw_out = max_filter.apply(
            src_copy,
            ksize=int(p["ksize"]),
            preserve_color=bool(p["preserve_color"]),
        )
        diagnostics = {"Kernel": f"{int(p['ksize'])}×{int(p['ksize'])} Max"}
    elif tool_id == "laplacian":
        raw_out = laplacian.apply(src_copy, visualization=str(p["visualization"]))
        diagnostics = {"Kernel": "3×3 Laplacian (CV_32F)", "Mode": str(p["visualization"])}
    elif tool_id == "sobel_horizontal":
        raw_out = sobel_horizontal.apply(src_copy, visualization=str(p["visualization"]))
        diagnostics = {"Kernel": "3×3 Gy (CV_32F)", "Mode": str(p["visualization"])}
    elif tool_id == "sobel_vertical":
        raw_out = sobel_vertical.apply(src_copy, visualization=str(p["visualization"]))
        diagnostics = {"Kernel": "3×3 Gx (CV_32F)", "Mode": str(p["visualization"])}
    elif tool_id == "diagonal_edge":
        raw_out = diagonal_edge.apply(src_copy, visualization=str(p["visualization"]))
        diagnostics = {"Kernel": "3×3 GD (CV_32F)", "Mode": str(p["visualization"])}
    elif tool_id == "combined_edges":
        raw_out = combined_edges.apply(src_copy)
        diagnostics = {"Formula": "|Gy| + |Gx| + |GD| (CV_32F)"}
    elif tool_id == "ideal_low_pass_dft":
        d0 = int(p["cutoff_radius"])
        preserve_color = bool(p["preserve_color"])
        cache_sig = (
            int(dft_source_token if dft_source_token is not None else id(image)),
            tuple(image.shape),
            preserve_color,
        )
        if (
            dft_cache is not None
            and dft_cache.context is not None
            and dft_cache.source_signature == cache_sig
        ):
            ctx = dft_cache.context
        else:
            ctx = ideal_low_pass.prepare_dft(src_copy, preserve_color=preserve_color)
            if dft_cache is not None:
                dft_cache.source_signature = cache_sig
                dft_cache.context = ctx
        clamped_d0 = max(0, min(d0, ctx.max_radius))
        res = ideal_low_pass.apply_ideal_low_pass(ctx, cutoff_radius=clamped_d0)
        raw_out = res.processed_image
        diagnostics = {
            "Cutoff (D0)": f"{res.cutoff_radius} / {res.max_radius} px",
            "Padded DFT": f"{ctx.padded_cols} × {ctx.padded_rows} px",
            "Color Mode": res.color_mode,
        }
        extra = {
            "max_radius": res.max_radius,
            "cutoff_radius": res.cutoff_radius,
            "dft_context": ctx,
        }
    elif tool_id == "dilation":
        det = dilation.apply_detailed(
            src_copy,
            threshold=int(p["threshold"]),
            kernel_width=int(p["kernel_width"]),
            kernel_height=int(p["kernel_height"]),
            shape=str(p["shape"]),
            mode=str(p["mode"]),
        )
        raw_out = det["output_image"]  # type: ignore[assignment]
        diagnostics = {
            "Mode": str(det["mode"]),
            "SE": f"{int(p['kernel_width'])}×{int(p['kernel_height'])} ({p['shape']})",
            "Threshold": str(int(p["threshold"])),
        }
        extra = dict(det)
    elif tool_id == "erosion":
        det = erosion.apply_detailed(
            src_copy,
            threshold=int(p["threshold"]),
            kernel_width=int(p["kernel_width"]),
            kernel_height=int(p["kernel_height"]),
            shape=str(p["shape"]),
            mode=str(p["mode"]),
        )
        raw_out = det["output_image"]  # type: ignore[assignment]
        diagnostics = {
            "Mode": str(det["mode"]),
            "SE": f"{int(p['kernel_width'])}×{int(p['kernel_height'])} ({p['shape']})",
            "Threshold": str(int(p["threshold"])),
        }
        extra = dict(det)
    elif tool_id == "log_segmentation":
        det = log_segmentation.apply_detailed(src_copy, mode=str(p["mode"]))
        raw_out = det["output_image"]  # type: ignore[assignment]
        diagnostics = {"Mode": str(p["mode"]), "Kernel": "5×5 LoG (center +16, sum 0)"}
        extra = dict(det)
    elif tool_id == "threshold_segmentation":
        det = threshold_segmentation.apply_detailed(src_copy, threshold=int(p["threshold"]))
        raw_out = det["output_image"]  # type: ignore[assignment]
        diagnostics = {
            "Threshold": str(int(p["threshold"])),
            "Foreground": f"{det['foreground_ratio']:.1%}",
        }
        extra = dict(det)
    else:
        raise KeyError(f"Unhandled Editor operation: {tool_id!r}")

    # STEP 2: Apply selected-region compositing cleanly when selection is active.
    if has_sel and selection is not None:
        mask = build_selection_mask(selection, src_copy.shape[0], src_copy.shape[1])
        final_out = composite_with_mask(src_copy, raw_out, mask)
    else:
        final_out = raw_out

    return EditorOpExecutionResult(
        tool_id=tool_id,
        output_image=final_out,
        raw_output_image=raw_out,
        used_selection=bool(has_sel),
        is_analysis_only=spec.is_analysis_only,
        diagnostics=diagnostics,
        extra=extra,
    )

