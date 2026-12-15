# ============================================================
# PIXELLAB GUI: STUDIO DASHBOARD OVERVIEW
# SEARCH TAG: PX:GUI:DASHBOARD
# PURPOSE: Display Studio Start Workspace, official logo, workflow bar, preview, & 9 categories.
# ============================================================
"""Dashboard Studio landing page for PixelLab | Image Processing Toolbox."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from ui.styles.theme import PALETTE
from ui.widgets.branding import load_logo_pixmap
from ui.widgets.icons import make_icon
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.input_mode_bar import InputModeBar


@dataclass(frozen=True)
class CategorySpec:
    """Metadata for one of the nine academic category cards on the dashboard."""

    key: str
    title: str
    icon: str
    description: str
    tools: tuple[tuple[str, str], ...]


CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        key="basics",
        title="Image Basics",
        icon="basics",
        description="Inspect dimensions, pixel values, grayscale conversion, min/max bounds, and W4 connectivity/CCL.",
        tools=(
            ("image_info", "Image Information"),
            ("grayscale_conversion", "Grayscale Conversion"),
            ("min_max_intensity", "Min && Max Intensity"),
            ("connectivity_analysis", "Connectivity && Labeling"),
        ),
    ),
    CategorySpec(
        key="geometry",
        title="Geometric Transformations",
        icon="geometry",
        description="Apply spatial affine shifts, manual rotation, mirroring, scaling, and skewing.",
        tools=(
            ("translation", "Translation"),
            ("rotation", "Rotation"),
            ("flipping", "Flipping"),
            ("scaling", "Scaling (2x Nearest)"),
            ("skewing", "Skewing (3-Point Affine)"),
        ),
    ),
    CategorySpec(
        key="histogram",
        title="Histogram Processing",
        icon="histogram",
        description="Compute 0–255 gray-level distributions, equalize contrast, and apply piecewise contrast stretching.",
        tools=(
            ("histogram_calculation", "Histogram Calculation"),
            ("histogram_equalization", "Histogram Equalization"),
            ("contrast_stretching", "Contrast Stretching"),
        ),
    ),
    CategorySpec(
        key="intensity",
        title="Intensity Transformations",
        icon="intensity",
        description="Enhance or isolate pixel intensities using point-wise mappings and bit masks.",
        tools=(
            ("negative", "Image Negative"),
            ("logarithmic", "Logarithmic"),
            ("power_gamma", "Power (x^1.5)"),
            ("bit_plane_slicing", "Bit Plane Slicing"),
            ("gray_level_slicing", "Gray Level Slicing"),
        ),
    ),
    CategorySpec(
        key="smoothing",
        title="Smoothing Filters",
        icon="smoothing",
        description="Convolve images with exact spatial low-pass kernels or non-linear median filtering.",
        tools=(
            ("traditional_filter", "Traditional (3x3 / 9)"),
            ("pyramidal_filter", "Pyramidal (5x5 / 81)"),
            ("circular_filter", "Circular (5x5 / 21)"),
            ("cone_filter", "Cone (5x5 / 25)"),
            ("gaussian_filter", "Gaussian (3x3 / 16)"),
            ("median_filter", "Median Filter (3x3)"),
            ("min_filter", "Min Filter (3x3)"),
            ("max_filter", "Max Filter (3x3)"),
        ),
    ),
    CategorySpec(
        key="edges",
        title="Edge Detection",
        icon="edges",
        description="Extract signed float32 gradient/Laplacian responses and the 6-stage Sobel pipeline.",
        tools=(
            ("laplacian", "Laplacian"),
            ("sobel_horizontal", "Horizontal Sobel (Gy)"),
            ("sobel_vertical", "Vertical Sobel (Gx)"),
            ("diagonal_edge", "Diagonal Edge (GD)"),
            ("combined_edges", "Combined Edges"),
            ("sobel_gradient_pipeline", "Sobel Gradient Pipeline"),
        ),
    ),
    CategorySpec(
        key="frequency_domain",
        title="Frequency Domain",
        icon="frequency",
        description="Analyze 2D DFT magnitude spectra and filter centered frequencies by cutoff radius D0.",
        tools=(
            ("ideal_low_pass_dft", "Ideal Low-Pass Filter (DFT)"),
        ),
    ),
    CategorySpec(
        key="morphology",
        title="Morphological Operations",
        icon="morphology",
        description="Dilation, Erosion, Opening, Closing, and Morphological Gradient with configurable SE and anchor.",
        tools=(
            ("dilation", "Dilation (9x9 SE)"),
            ("erosion", "Erosion (9x9 SE)"),
            ("opening", "Opening"),
            ("closing", "Closing"),
            ("morphological_gradient", "Morphological Gradient"),
        ),
    ),
    CategorySpec(
        key="segmentation",
        title="Segmentation",
        icon="segmentation",
        description="LoG edge, global/iterative thresholding, region growing, and Huffman compression workbench.",
        tools=(
            ("log_segmentation", "LoG Edge-Based Segmentation"),
            ("threshold_segmentation", "Threshold-Based Segmentation"),
            ("iterative_thresholding", "Iterative Thresholding"),
            ("region_growing", "Region Growing"),
            ("huffman_compression", "Huffman Compression"),
        ),
    ),
)

TOTAL_MODULES: int = sum(len(cat.tools) for cat in CATEGORIES)
TOTAL_CATEGORIES: int = len(CATEGORIES)


class DashboardPage(QWidget):
    """Studio Start page with official logo, active image canvas, workflow bar & 9 categories."""

    navigate_requested = Signal(str)
    load_requested = Signal()
    search_requested = Signal()
    open_editor_requested = Signal()

    def __init__(
        self,
        image_state: ImageState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._image_state = image_state

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        self.scroll_area = scroll

        container = QWidget()
        container.setMinimumWidth(0)
        scroll.setWidget(container)
        root = QVBoxLayout(container)
        root.setContentsMargins(20, 18, 20, 22)
        root.setSpacing(16)

        # ---- Hero Workspace Card ----
        hero = QFrame()
        hero.setObjectName("HeroCard")
        hero.setMinimumWidth(0)
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(18, 16, 18, 16)
        hero_layout.setSpacing(16)

        brand_frame = QFrame()
        brand_frame.setObjectName("BrandLogoCard")
        brand_frame.setFixedSize(116, 116)
        brand_frame_layout = QVBoxLayout(brand_frame)
        brand_frame_layout.setContentsMargins(4, 4, 4, 4)
        brand_frame_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.brand_logo_label = QLabel()
        self.brand_logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.brand_logo_label.setPixmap(load_logo_pixmap(108, 108))
        brand_frame_layout.addWidget(self.brand_logo_label)
        hero_layout.addWidget(brand_frame, alignment=Qt.AlignmentFlag.AlignVCenter)

        hero_left = QVBoxLayout()
        hero_left.setSpacing(8)

        eyebrow = QLabel(
            f"IMAGE PROCESSING STUDIO  ·  {TOTAL_MODULES} MODULES · {TOTAL_CATEGORIES} CATEGORIES"
        )
        eyebrow.setWordWrap(True)
        eyebrow.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        eyebrow.setStyleSheet(
            f"color: #8FB3FF; font-size: 11px; font-weight: 700; letter-spacing: 1.0px;"
        )
        hero_left.addWidget(eyebrow)

        hero_title = QLabel("PixelLab Studio")
        hero_title.setObjectName("HeroTitle")
        hero_title.setWordWrap(True)
        hero_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        hero_left.addWidget(hero_title)

        intro = QLabel(
            "Professional desktop workstation for classical image processing, non-destructive editing, "
            "and offline bilingual Plate OCR across 9 academic categories."
        )
        intro.setObjectName("MutedText")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        hero_left.addWidget(intro)

        # Compact workflow strip
        wf_bar = QFrame()
        wf_bar.setObjectName("WorkflowBar")
        wf_bar.setMinimumWidth(0)
        wf_layout = QHBoxLayout(wf_bar)
        wf_layout.setContentsMargins(10, 6, 10, 6)
        wf_layout.setSpacing(6)
        wf_text = QLabel("Workflow:  Open Image  →  Select Tool  →  Tune Parameters  →  Run  →  Compare  →  Export")
        wf_text.setObjectName("MutedText")
        wf_text.setWordWrap(True)
        wf_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        wf_layout.addWidget(wf_text)
        hero_left.addWidget(wf_bar)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        load_btn = QPushButton("Open Image")
        load_btn.setProperty("variant", "primary")
        load_btn.setIcon(make_icon("upload", PALETTE["accent_primary_text"], 14))
        load_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        load_btn.clicked.connect(self.load_requested.emit)
        cta_row.addWidget(load_btn)

        search_btn = QPushButton("Find Tool (Ctrl+K)")
        search_btn.setIcon(make_icon("search", PALETTE["text_primary"], 14))
        search_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        search_btn.clicked.connect(self.search_requested.emit)
        cta_row.addWidget(search_btn)

        self.open_editor_btn = QPushButton("Editor Studio")
        self.open_editor_btn.setIcon(make_icon("editor", PALETTE["text_primary"], 14))
        self.open_editor_btn.setToolTip("Open interactive Editor Studio workspace (Crop, Selection, 25 Ops)")
        self.open_editor_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_editor_btn.clicked.connect(self.open_editor_requested.emit)
        cta_row.addWidget(self.open_editor_btn)
        cta_row.addStretch(1)
        hero_left.addLayout(cta_row)
        hero_left.addStretch(1)

        hero_layout.addLayout(hero_left, stretch=3)

        self._preview_card = ImageViewer(
            "Active Workspace Image",
            "Drop an image anywhere or click Open Image (Ctrl+O)",
            show_zoom_pill=False,
            compact_header=True,
        )
        self._preview_card.setMaximumHeight(220)
        self._preview_card.setMinimumWidth(250)
        hero_layout.addWidget(self._preview_card, stretch=2)

        root.addWidget(hero)

        # ---- Unified RGB / Grayscale Input Testing Bar ----
        self.input_mode_bar = InputModeBar(image_state, capability=None)
        self.input_mode_bar.upload_requested.connect(self.load_requested.emit)
        root.addWidget(self.input_mode_bar)

        # ---- Active Session Metadata Strip ----
        self._doc_meta_label = QLabel(
            f"No active image loaded yet — open a PNG, JPG, BMP, or TIFF file to enable all {TOTAL_MODULES} Studio operations."
        )
        self._doc_meta_label.setObjectName("MutedText")
        self._doc_meta_label.setWordWrap(True)
        root.addWidget(self._doc_meta_label)

        # ---- Section Heading ----
        section_lbl = QLabel("Processing Categories")
        section_lbl.setObjectName("SectionTitle")
        root.addWidget(section_lbl)

        # ---- 9 Category Cards Grid (3x3) ----
        grid = QGridLayout()
        grid.setSpacing(12)
        for idx, cat in enumerate(CATEGORIES):
            card = self._build_category_card(cat, self.navigate_requested.emit)
            grid.addWidget(card, idx // 3, idx % 3)

        root.addLayout(grid)
        root.addStretch(1)

        self._image_state.image_changed.connect(self._on_image_changed)

    @staticmethod
    def _build_category_card(
        cat: CategorySpec,
        on_select: Callable[[str], None],
    ) -> QFrame:
        card = QFrame()
        card.setObjectName("CategoryCard")
        card.setMinimumWidth(0)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(make_icon(cat.icon, PALETTE["accent_primary"], 18).pixmap(18, 18))
        title = QLabel(cat.title)
        title.setObjectName("SectionTitle")
        title.setWordWrap(True)
        title.setMinimumWidth(0)
        tool_word = "tool" if len(cat.tools) == 1 else "tools"
        count_pill = QLabel(f"{len(cat.tools)} {tool_word}")
        count_pill.setObjectName("StatusPill")
        count_pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        head.addWidget(icon_lbl)
        head.addWidget(title, stretch=1)
        head.addWidget(count_pill)
        layout.addLayout(head)

        desc = QLabel(cat.description)
        desc.setObjectName("MutedText")
        desc.setWordWrap(True)
        desc.setMinimumWidth(0)
        layout.addWidget(desc)

        pills_layout = QVBoxLayout()
        pills_layout.setSpacing(4)
        for tool_id, tool_name in cat.tools:
            clean_name = tool_name.replace("&&", "&")
            btn = QPushButton(f"{tool_name}")
            btn.setProperty("variant", "pill")
            btn.setIcon(make_icon("chevron_right", PALETTE["text_muted"], 12))
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Open {clean_name}")
            btn.clicked.connect(lambda _checked=False, tid=tool_id: on_select(tid))
            pills_layout.addWidget(btn)
        layout.addLayout(pills_layout)
        layout.addStretch(1)
        return card

    def _on_image_changed(self, image: np.ndarray | None, path: str) -> None:
        self._preview_card.set_image(image)
        if image is None:
            self._doc_meta_label.setText(
                f"No active image loaded yet — open a PNG, JPG, BMP, or TIFF file to enable all {TOTAL_MODULES} Studio operations."
            )
            return
        rows, cols = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        mode = "Grayscale (1 ch)" if channels == 1 else f"BGR Color ({channels} ch)"
        self._doc_meta_label.setText(
            f"Active Image: {path or 'In-Memory Buffer'}  ·  {cols} × {rows} px  ·  {mode}"
        )
