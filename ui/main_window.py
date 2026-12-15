# ============================================================
# PIXELLAB APPLICATION: MAIN WORKSTATION WINDOW
# SEARCH TAG: PX:APP:MAIN_WINDOW
# PURPOSE: Construct 4-region Studio shell, collapsible searchable sidebar, drag-drop & shortcuts.
# ============================================================
"""Main PixelLab Studio workstation window hosting Header, Sidebar, Canvas, and Inspector."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sys

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QFontMetrics, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.image_io import SUPPORTED_EXTENSIONS, load_image
from core.image_state import ImageState
from editor.operation_adapter import (
    get_editor_operation,
    list_operations_by_dashboard_category,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.pages.basics_pages import (
    ConnectivityAnalysisPage,
    GrayscaleConversionPage,
    ImageInfoPage,
    MinMaxIntensityPage,
)
from ui.pages.dashboard_page import CATEGORIES, DashboardPage
from ui.pages.edge_pages import (
    CombinedEdgesPage,
    DiagonalEdgePage,
    LaplacianPage,
    SobelGradientPipelinePage,
    SobelHorizontalPage,
    SobelVerticalPage,
)
from ui.pages.editor_page import EditorStudioPage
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
from ui.pages.plate_recognition_page import PlateRecognitionPage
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
from ui.styles.theme import PALETTE
from ui.widgets.branding import load_app_icon, load_icon_pixmap, load_logo_pixmap
from ui.widgets.icons import make_icon
from ui.widgets.tool_search import ToolSearchDialog, ToolSearchEntry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppliedAIWorkspaceSpec:
    """Single source of truth for Applied AI workspaces across sidebar, search, and routing."""

    key: str
    title: str
    subtitle: str
    section_key: str
    section_title: str
    icon: str
    aliases: tuple[str, ...]


APPLIED_AI_WORKSPACES: tuple[AppliedAIWorkspaceSpec, ...] = (
    AppliedAIWorkspaceSpec(
        key="plate_recognition",
        title="Plate OCR",
        subtitle="Bilingual Arabic & English Vehicle License Plate Recognition",
        section_key="applied_ai",
        section_title="Applied AI",
        icon="plate_ocr",
        aliases=(
            "Plate OCR",
            "Arabic Plate OCR",
            "Arabic Plate Recognition",
            "Bilingual Plate OCR",
            "English Plate OCR",
            "English Plate",
            "Latin Plate",
            "Plate Recognition",
            "License Plate",
            "OCR",
            "ANPR",
            "Plate",
            "Egyptian Plate",
            "Applied AI",
            "Vehicle",
        ),
    ),
)

_APPLIED_AI_BY_KEY: dict[str, AppliedAIWorkspaceSpec] = {
    spec.key: spec for spec in APPLIED_AI_WORKSPACES
}


_TOOL_KEYWORDS: dict[str, str] = {
    "image_info": "metadata width height channels bgr rgb pixel coordinate origin depth",
    "grayscale_conversion": "luminance gray monochrome bgr2gray save gray_image.jpg",
    "min_max_intensity": "min max range darkest brightest dynamic range",
    "connectivity_analysis": "connectivity adjacency 4 8 m-path distance euclidean city block chessboard ccl labeling w4 w5",
    "translation": "shift move offset tx ty warpAffine matrix",
    "rotation": "rotate angle degree trig center manual matrix",
    "flipping": "mirror flip vertical horizontal both axes",
    "scaling": "resize zoom crop nearest academic custom aspect ratio",
    "skewing": "shear affine 3-point solver linear matrix",
    "histogram_calculation": "bins frequencies distribution count 0-255 chart",
    "histogram_equalization": "contrast stretch cdf equalizeHist clahe adaptive luminance ycrcb clip limit tile grid compare",
    "contrast_stretching": "contrast stretching piecewise linear r1 r2 s1 s2 slopes transfer function histogram w6",
    "negative": "invert reverse 255-r",
    "logarithmic": "log dynamic range compress dark expand",
    "power_gamma": "gamma exponent power law curve 1.5",
    "bit_plane_slicing": "binary mask bit bitwise and 64",
    "gray_level_slicing": "band threshold range lower 100 upper 200 preserve suppress lab 11",
    "traditional_filter": "blur box average 3x3 smoothing noise",
    "pyramidal_filter": "blur pyramid 5x5 divisor 81 weighted smoothing",
    "circular_filter": "blur disk circle 5x5 divisor 21 smoothing",
    "cone_filter": "blur radial cone 5x5 divisor 25 smoothing",
    "median_filter": "median blur salt pepper impulse noise sorted window 3x3 lab 15 smoothing",
    "gaussian_filter": "gaussian blur 3x3 divisor 16 weighted smoothing lab 12",
    "min_filter": "min minimum order statistic erosion salt noise sorted window lab 15",
    "max_filter": "max maximum order statistic dilation pepper noise sorted window lab 15",
    "laplacian": "second derivative sharpen isotropic cv_32f edges",
    "sobel_horizontal": "gy horizontal gradient derivative cv_32f edges",
    "sobel_vertical": "gx vertical gradient derivative cv_32f edges",
    "diagonal_edge": "gd diagonal gradient derivative cv_32f edges",
    "combined_edges": "gx gy gd gradient magnitude combined all directions",
    "sobel_gradient_pipeline": "sobel gradient pipeline gx gy magnitude sqrt normalized threshold binary w9 edges",
    "ideal_low_pass_dft": "dft frequency domain ideal circular low pass filter spectrum quadrant shift idft d0 cutoff ycrcb luminance color padded",
    "dilation": "morphology dilate structuring element 9x9 binary threshold expand gap anchor fit hit miss",
    "erosion": "morphology erode structuring element 9x9 binary threshold shrink speck anchor fit hit miss",
    "opening": "morphology opening erode dilate noise removal structuring element anchor w11",
    "closing": "morphology closing dilate erode fill holes structuring element anchor w11",
    "morphological_gradient": "morphology gradient boundary edges dilation minus erosion structuring element anchor w11",
    "log_segmentation": "segmentation log laplacian gaussian 5x5 kernel edge response norm_minmax",
    "threshold_segmentation": "segmentation threshold binary mask strict greater 128 100 foreground background",
    "iterative_thresholding": "segmentation iterative global thresholding convergence group means g1 g2 w12",
    "region_growing": "segmentation region growing seed tolerance 4-way connectivity mask w12",
    "huffman_compression": "compression huffman lossless bitstream codebook lavg cr rmse psnr quantization w12",
}


class MainWindow(QMainWindow):
    """Primary desktop workstation hosting the Header, Sidebar, Dashboard, and 33 tool pages."""

    EXPANDED_SIDEBAR_WIDTH = 268
    COLLAPSED_SIDEBAR_WIDTH = 58

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PixelLab | Image Processing Toolbox")
        self.setMinimumSize(1180, 740)
        self.resize(1400, 880)
        self.setWindowIcon(self._resolve_app_icon())
        self.setAcceptDrops(True)

        # STAGE 1: Initialize shared immutable ImageState and Studio navigation registries.
        self.image_state = ImageState(self)
        self._pages: dict[str, QWidget] = {}
        self._tool_pages: dict[str, BaseToolPage] = {}
        self._nav_buttons: dict[str, QPushButton] = {}
        self._nav_labels: dict[str, str] = {}
        self._workspace_buttons: dict[str, QPushButton] = {}
        self._workspace_labels: dict[str, str] = {}
        self._editor_nav_buttons: dict[str, QPushButton] = {}
        self._editor_nav_labels: dict[str, str] = {}
        self._editor_nav_headers: dict[str, QLabel] = {}
        self._editor_nav_group_keys: dict[str, list[str]] = {}
        self._editor_op_buttons: dict[str, QPushButton] = {}
        self._editor_op_labels: dict[str, str] = {}
        self._editor_cat_headers: dict[str, QPushButton] = {}
        self._editor_cat_expanded: dict[str, bool] = {}
        self._editor_cat_defaults: dict[str, bool] = {}
        self._editor_cat_presearch_expanded: dict[str, bool] | None = None
        self._editor_cat_tool_ids: dict[str, list[str]] = {}
        self._editor_cat_empty_labels: dict[str, QLabel] = {}
        self._ocr_nav_actions: dict[str, tuple[QPushButton, str]] = {}
        self._category_headers: dict[str, QPushButton | QLabel] = {}
        self._category_expanded: dict[str, bool] = {}
        self._category_tool_ids: dict[str, list[str]] = {}
        self._active_key: str = "dashboard"
        self._active_workspace: str = "dashboard"
        self._sidebar_collapsed: bool = False

        # STAGE 2: Assemble top HeaderBar, collapsible Left Sidebar, and central QStackedWidget.
        central = QWidget()
        self.setCentralWidget(central)
        shell = QVBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        shell.addWidget(self._build_header_bar())

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        body_row.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        body_row.addWidget(self.stack, stretch=1)
        shell.addLayout(body_row, stretch=1)

        # STAGE 3: Instantiate Dashboard + all 33 tool pages, search palette, and global shortcuts.
        self._register_pages()
        self._search_dialog = self._build_search_dialog()
        self._register_shortcuts()

        # STAGE 4: Subscribe to image state updates and open the Dashboard by default.
        self.image_state.image_changed.connect(self._on_image_changed)
        self.navigate_to("dashboard")
        self.statusBar().showMessage("Ready — Open an image (Ctrl+O), drop a file, or press Ctrl+K to search tools.")

    @staticmethod
    def _resolve_app_icon() -> QIcon:
        return load_app_icon()

    def _build_header_bar(self) -> QFrame:
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(52)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(12, 8, 14, 8)
        layout.setSpacing(10)

        self.sidebar_toggle_btn = QPushButton()
        self.sidebar_toggle_btn.setProperty("variant", "ghost")
        self.sidebar_toggle_btn.setIcon(make_icon("panel_left", PALETTE["text_secondary"], 16))
        self.sidebar_toggle_btn.setToolTip("Collapse or expand navigation sidebar")
        self.sidebar_toggle_btn.setAccessibleName("Toggle Navigation Sidebar")
        self.sidebar_toggle_btn.setFixedSize(32, 32)
        self.sidebar_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_toggle_btn.clicked.connect(self.toggle_sidebar)
        layout.addWidget(self.sidebar_toggle_btn)

        self.header_brand_icon = QLabel()
        self.header_brand_icon.setObjectName("HeaderBrandIcon")
        self.header_brand_icon.setFixedSize(30, 30)
        self.header_brand_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header_brand_icon.setPixmap(load_icon_pixmap(24))
        layout.addWidget(self.header_brand_icon)

        brand = QLabel("PixelLab")
        brand.setObjectName("BrandTitle")
        studio_badge = QLabel("STUDIO")
        studio_badge.setObjectName("StudioBadge")
        layout.addWidget(brand)
        layout.addWidget(studio_badge)

        sep = QLabel("/")
        sep.setObjectName("MutedText")
        layout.addWidget(sep)

        self._breadcrumb_label = QLabel("Dashboard")
        self._breadcrumb_label.setObjectName("SectionTitle")
        self._breadcrumb_label.setMinimumWidth(0)
        self._breadcrumb_label.setMaximumWidth(250)
        layout.addWidget(self._breadcrumb_label)
        layout.addStretch(1)

        self.search_trigger_btn = QPushButton(" Search  Ctrl+K")
        self.search_trigger_btn.setProperty("variant", "search_trigger")
        self.search_trigger_btn.setIcon(make_icon("search", PALETTE["text_secondary"], 14))
        self.search_trigger_btn.setMinimumWidth(130)
        self.search_trigger_btn.setToolTip("Quickly search all tools across Dashboard, Editor Studio, and Plate OCR (Ctrl+K)")
        self.search_trigger_btn.setAccessibleName("Search Tools")
        self.search_trigger_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.search_trigger_btn.clicked.connect(self.open_tool_search)
        layout.addWidget(self.search_trigger_btn)

        self._image_status_pill = QLabel("No Image Loaded")
        self._image_status_pill.setObjectName("StatusPill")
        self._image_status_pill.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        layout.addWidget(self._image_status_pill)

        dash_btn = QPushButton("Home")
        dash_btn.setProperty("variant", "ghost")
        dash_btn.setIcon(make_icon("dashboard", PALETTE["text_secondary"], 15))
        dash_btn.setToolTip("Return to Dashboard Overview")
        dash_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        dash_btn.clicked.connect(lambda: self.navigate_to("dashboard"))
        layout.addWidget(dash_btn)

        self.header_open_btn = QPushButton("Open Image")
        self.header_open_btn.setProperty("variant", "primary")
        self.header_open_btn.setIcon(make_icon("upload", PALETTE["accent_primary_text"], 14))
        self.header_open_btn.setToolTip("Open a local image file (Ctrl+O)")
        self.header_open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_open_btn.clicked.connect(self.open_image_dialog)
        layout.addWidget(self.header_open_btn)

        self.header_save_btn = QPushButton("Export")
        self.header_save_btn.setIcon(make_icon("save", PALETTE["text_primary"], 14))
        self.header_save_btn.setToolTip("Save the active processed image (Ctrl+S)")
        self.header_save_btn.setEnabled(False)
        self.header_save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_save_btn.clicked.connect(self._save_active_tool)
        layout.addWidget(self.header_save_btn)

        self.about_btn = QPushButton()
        self.about_btn.setProperty("variant", "ghost")
        self.about_btn.setIcon(make_icon("info", PALETTE["text_secondary"], 15))
        self.about_btn.setToolTip("About PixelLab Studio & Keyboard Shortcuts")
        self.about_btn.setFixedSize(32, 32)
        self.about_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.about_btn.clicked.connect(self.open_about_dialog)
        layout.addWidget(self.about_btn)

        return header

    _EDITOR_SIDEBAR_GROUPS: tuple[tuple[str, str, tuple[tuple[str, str, str, str, str], ...]], ...] = (
        (
            "canvas",
            "CANVAS",
            (
                ("pan", "hand", "  Pan", "Move / Pan Canvas (V)", "pan move canvas drag hand"),
                ("select", "select_rect", "  Selection", "Selection Mask — Rectangle / Ellipse (M)", "selection mask marquee rect ellipse feather invert"),
            ),
        ),
        (
            "geometry",
            "GEOMETRY",
            (
                ("crop", "crop", "  Crop", "Crop Frame (C)", "crop trim aspect ratio"),
                ("rotate", "rotate_cw", "  Rotate", "Rotate Image — 90° Turns & Expanded Free Angle (R)", "rotate angle cw ccw 180 free"),
                ("flip", "flip_h", "  Flip", "Flip Horizontal / Vertical / Both Axes 180° (F)", "flip flipping mirror horizontal vertical both axes 180"),
                ("resize", "resize", "  Resize", "Resize Dimensions — W×H & Aspect Lock (S)", "resize scale dimensions interpolation"),
            ),
        ),
        (
            "adjustments",
            "ADJUSTMENTS",
            (
                ("adjust", "sliders", "  Light && Color", "Light & Color Adjustments (A)", "adjustments brightness contrast exposure gamma saturation vibrance hue temp tint"),
            ),
        ),
        (
            "effects",
            "EFFECTS",
            (
                ("noise", "noise", "  Noise", "Noise Synthesis — Gaussian, Salt & Pepper, Uniform, Speckle (N)", "noise gaussian salt pepper uniform speckle random grain effects"),
            ),
        ),
    )

    _EDITOR_TOOL_CRUMBS: dict[str, str] = {
        "pan": "Pan",
        "select": "Selection",
        "crop": "Crop",
        "rotate": "Rotate",
        "flip": "Flip",
        "resize": "Resize",
        "adjust": "Light & Color",
        "noise": "Noise",
        "history": "History",
    }

    @property
    def active_workspace(self) -> str:
        """Return active top-level workspace key ('dashboard', 'editor_studio', 'plate_recognition')."""
        return self._active_workspace

    def _build_sidebar(self) -> QFrame:
        self.sidebar_frame = QFrame()
        self.sidebar_frame.setObjectName("Sidebar")
        self.sidebar_frame.setFixedWidth(self.EXPANDED_SIDEBAR_WIDTH)

        outer = QVBoxLayout(self.sidebar_frame)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Permanent 3-Workspace Switcher ----
        self.workspace_switcher_frame = QFrame()
        self.workspace_switcher_frame.setObjectName("WorkspaceSwitcher")
        ws_lay = QVBoxLayout(self.workspace_switcher_frame)
        ws_lay.setContentsMargins(8, 8, 8, 8)
        ws_lay.setSpacing(3)

        ws_hdr = QLabel("WORKSPACES")
        ws_hdr.setObjectName("CategoryHeader")
        ws_hdr.setStyleSheet("padding: 2px 8px 3px 8px;")
        ws_lay.addWidget(ws_hdr)
        self._category_headers["workspaces"] = ws_hdr

        ws_specs = (
            ("dashboard", "dashboard", "  Dashboard", "Dashboard — 42 Academic Operations & 9 Categories"),
            ("editor_studio", "editor", "  Editor Studio", "Editor Studio — Interactive Canvas, Geometry, Noise & Classic Processing"),
            ("plate_recognition", "plate_ocr", "  Plate OCR", "Plate OCR — Bilingual Arabic & English Vehicle License Plate Recognition"),
        )
        for key, icon_name, label, tip in ws_specs:
            btn = QPushButton(label)
            btn.setProperty("variant", "workspace_nav")
            btn.setProperty("collapsed", "false")
            btn.setIcon(make_icon(icon_name, PALETTE["accent_primary"], 15))
            btn.setIconSize(QSize(15, 15))
            btn.setToolTip(tip)
            btn.setAccessibleName(label.strip())
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.navigate_to(k))
            ws_lay.addWidget(btn)
            self._workspace_buttons[key] = btn
            self._workspace_labels[key] = label
            if key != "dashboard":
                self._nav_buttons[key] = btn
                self._nav_labels[key] = label
        outer.addWidget(self.workspace_switcher_frame)

        # ---- Contextual Filter Box (Dashboard & Editor Studio) ----
        self._sidebar_search_wrap = QWidget()
        search_wrap_layout = QVBoxLayout(self._sidebar_search_wrap)
        search_wrap_layout.setContentsMargins(10, 8, 10, 6)
        search_wrap_layout.setSpacing(0)

        self.sidebar_search_input = QLineEdit()
        self.sidebar_search_input.setObjectName("SidebarSearch")
        self.sidebar_search_input.setPlaceholderText("Filter workspace tools…")
        self.sidebar_search_input.setClearButtonEnabled(True)
        self.sidebar_search_input.textChanged.connect(self._filter_sidebar)
        search_wrap_layout.addWidget(self.sidebar_search_input)
        outer.addWidget(self._sidebar_search_wrap)

        # ---- Contextual Sidebar Stack (0=Dashboard, 1=Editor Studio, 2=Plate OCR) ----
        self.sidebar_context_stack = QStackedWidget()
        outer.addWidget(self.sidebar_context_stack, stretch=1)

        # Context 0: Dashboard Academic Toolbox (Dashboard Overview + 9 Categories / 33 Ops)
        dash_scroll = QScrollArea()
        dash_scroll.setWidgetResizable(True)
        dash_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._dashboard_nav_scroll = dash_scroll
        self.sidebar_scroll_area = dash_scroll

        dash_container = QWidget()
        dash_scroll.setWidget(dash_container)
        dash_layout = QVBoxLayout(dash_container)
        dash_layout.setContentsMargins(8, 4, 8, 12)
        dash_layout.setSpacing(2)

        dash_btn = QPushButton("  Dashboard Overview")
        dash_btn.setProperty("variant", "nav")
        dash_btn.setIcon(make_icon("dashboard", PALETTE["accent_primary"], 15))
        dash_btn.setToolTip("Dashboard Overview")
        dash_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        dash_btn.clicked.connect(lambda: self.navigate_to("dashboard"))
        dash_layout.addWidget(dash_btn)
        self._nav_buttons["dashboard"] = dash_btn
        self._nav_labels["dashboard"] = "  Dashboard Overview"

        for cat in CATEGORIES:
            cat_btn = QPushButton(f"▾ {cat.title.upper()}")
            cat_btn.setProperty("variant", "cat_header")
            cat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            cat_btn.setToolTip(f"Expand or collapse {cat.title}")
            cat_btn.clicked.connect(lambda _c=False, ckey=cat.key: self.toggle_category(ckey))
            dash_layout.addWidget(cat_btn)
            self._category_headers[cat.key] = cat_btn
            self._category_expanded[cat.key] = True
            self._category_tool_ids[cat.key] = []

            for tool_id, tool_name in cat.tools:
                clean_name = tool_name.replace("&&", "&")
                btn_text = f"  {tool_name}"
                btn = QPushButton(btn_text)
                btn.setProperty("variant", "nav")
                btn.setIcon(make_icon(cat.icon, PALETTE["text_secondary"], 14))
                btn.setToolTip(f"{cat.title}: {clean_name}")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _checked=False, tid=tool_id: self.navigate_to(tid))
                dash_layout.addWidget(btn)
                self._nav_buttons[tool_id] = btn
                self._nav_labels[tool_id] = btn_text
                self._category_tool_ids[cat.key].append(tool_id)

        dash_layout.addStretch(1)
        self.sidebar_context_stack.addWidget(dash_scroll)

        # Context 1: Editor Studio Contextual Tool Navigation (Canvas, Geometry, Adjustments, Effects + 9 Classic Categories)
        ed_scroll = QScrollArea()
        ed_scroll.setWidgetResizable(True)
        ed_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._editor_nav_scroll = ed_scroll

        ed_container = QWidget()
        ed_scroll.setWidget(ed_container)
        ed_layout = QVBoxLayout(ed_container)
        ed_layout.setContentsMargins(8, 4, 8, 12)
        ed_layout.setSpacing(2)

        for grp_key, grp_title, items in self._EDITOR_SIDEBAR_GROUPS:
            grp_hdr = QLabel(grp_title)
            grp_hdr.setObjectName("CategoryHeader")
            ed_layout.addWidget(grp_hdr)
            self._editor_nav_headers[grp_key] = grp_hdr
            self._editor_nav_group_keys[grp_key] = []

            for tkey, icon_name, label, tip, _kw in items:
                btn = QPushButton(label)
                btn.setProperty("variant", "nav")
                btn.setProperty("collapsed", "false")
                btn.setCheckable(True)
                btn.setChecked(tkey == "pan")
                btn.setIcon(make_icon(icon_name, PALETTE["text_secondary"], 14))
                btn.setToolTip(tip)
                btn.setAccessibleName(label.strip())
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _c=False, k=tkey: self._on_editor_sidebar_tool_clicked(k))
                ed_layout.addWidget(btn)
                self._editor_nav_buttons[tkey] = btn
                self._editor_nav_labels[tkey] = label
                self._editor_nav_group_keys[grp_key].append(tkey)

        # CLASSIC PROCESSING — Exact 9 Dashboard categories in canonical order (mirrors Dashboard navigation)
        classic_hdr = QLabel("CLASSIC PROCESSING")
        classic_hdr.setObjectName("CategoryHeader")
        ed_layout.addWidget(classic_hdr)
        self._editor_nav_headers["classic"] = classic_hdr

        for group, ops in list_operations_by_dashboard_category(include_consolidated=False):
            total_in_cat = len(ops)
            expanded_default = total_in_cat > 0
            self._editor_cat_expanded[group.key] = expanded_default
            self._editor_cat_defaults[group.key] = expanded_default
            self._editor_cat_tool_ids[group.key] = [spec.tool_id for spec in ops]

            arrow = "▾" if expanded_default else "▸"
            cat_btn = QPushButton(f"{arrow} {group.title.upper()} ({total_in_cat})")
            cat_btn.setProperty("variant", "editor_cat_header")
            cat_btn.setIcon(make_icon(group.icon, PALETTE["text_secondary"], 12))
            cat_btn.setIconSize(QSize(12, 12))
            cat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            cat_btn.setToolTip(f"{group.title} ({total_in_cat}): {group.description}")
            cat_btn.setAccessibleName(f"{group.title} ({total_in_cat})")
            cat_btn.clicked.connect(lambda _c=False, ckey=group.key: self.toggle_editor_category(ckey))
            ed_layout.addWidget(cat_btn)
            self._editor_cat_headers[group.key] = cat_btn

            if total_in_cat > 0:
                for spec in ops:
                    clean_title = spec.title.replace("&", "&&")
                    btn_text = f"  {clean_title}"
                    op_btn = QPushButton(btn_text)
                    op_btn.setProperty("variant", "nav")
                    op_btn.setProperty("collapsed", "false")
                    op_btn.setCheckable(True)
                    op_btn.setChecked(False)
                    op_btn.setIcon(make_icon(group.icon, PALETTE["text_secondary"], 14))
                    op_btn.setToolTip(f"{group.title}: {spec.title} [{spec.capability.badge_label}] — {spec.summary}")
                    op_btn.setAccessibleName(f"{spec.title} ({group.title})")
                    op_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    op_btn.clicked.connect(
                        lambda _c=False, tid=spec.tool_id: self._on_editor_sidebar_op_clicked(tid)
                    )
                    ed_layout.addWidget(op_btn)
                    self._editor_op_buttons[spec.tool_id] = op_btn
                    self._editor_op_labels[spec.tool_id] = btn_text
            else:
                empty_lbl = QLabel("Available in Dashboard workspace (0 Editor ops)")
                empty_lbl.setObjectName("MutedText")
                empty_lbl.setWordWrap(True)
                empty_lbl.setStyleSheet(
                    f"font-size: 11px; color: {PALETTE['text_muted']}; padding: 3px 8px 6px 22px;"
                )
                empty_lbl.setVisible(expanded_default)
                ed_layout.addWidget(empty_lbl)
                self._editor_cat_empty_labels[group.key] = empty_lbl

        self._editor_empty_search_card = QFrame()
        self._editor_empty_search_card.setObjectName("InspectorSubCard")
        es_lay = QVBoxLayout(self._editor_empty_search_card)
        es_lay.setContentsMargins(10, 10, 10, 10)
        es_lay.setSpacing(6)
        es_lbl = QLabel("No matching Editor tools or operations.")
        es_lbl.setObjectName("MutedText")
        es_lbl.setWordWrap(True)
        es_lay.addWidget(es_lbl)
        self.btn_editor_clear_search = QPushButton("Clear Filter")
        self.btn_editor_clear_search.setProperty("variant", "compact")
        self.btn_editor_clear_search.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_editor_clear_search.clicked.connect(self.sidebar_search_input.clear)
        es_lay.addWidget(self.btn_editor_clear_search)
        self._editor_empty_search_card.hide()
        ed_layout.addWidget(self._editor_empty_search_card)

        ed_layout.addStretch(1)
        self.sidebar_context_stack.addWidget(ed_scroll)

        # Context 2: Plate OCR Contextual Sidebar
        ocr_scroll = QScrollArea()
        ocr_scroll.setWidgetResizable(True)
        ocr_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._ocr_nav_scroll = ocr_scroll

        ocr_container = QWidget()
        ocr_scroll.setWidget(ocr_container)
        ocr_layout = QVBoxLayout(ocr_container)
        ocr_layout.setContentsMargins(8, 6, 8, 12)
        ocr_layout.setSpacing(6)

        applied_hdr = QLabel("APPLIED AI")
        applied_hdr.setObjectName("CategoryHeader")
        ocr_layout.addWidget(applied_hdr)
        self._category_headers["applied_ai"] = applied_hdr

        ocr_card = QFrame()
        ocr_card.setObjectName("MatrixCell")
        self._ocr_info_card = ocr_card
        oc_lay = QVBoxLayout(ocr_card)
        oc_lay.setContentsMargins(10, 10, 10, 10)
        oc_lay.setSpacing(6)
        oc_title = QLabel("Bilingual License Plate Recognition")
        oc_title.setObjectName("SectionTitle")
        oc_title.setWordWrap(True)
        oc_lay.addWidget(oc_title)
        oc_desc = QLabel(
            "Dedicated Applied AI workspace:\n"
            "• YOLOv9 Plate Detection\n"
            "• Perspective Rectification\n"
            "• PP-OCRv5 Arabic & Latin OCR\n"
            "• Script-Aware RTL/LTR & Validation\n"
            "• Manual ROI & Editable Results"
        )
        oc_desc.setObjectName("MutedText")
        oc_desc.setWordWrap(True)
        oc_lay.addWidget(oc_desc)
        ocr_layout.addWidget(ocr_card)

        for act_key, icon_name, label, tip, cb in (
            ("ocr_open", "upload", "  Open Vehicle Image", "Load a vehicle photo for Plate OCR (Ctrl+O)", self.open_image_dialog),
            ("ocr_run", "play", "  Run Recognition", "Run plate detection & bilingual Arabic/English OCR (F5)", self._run_active_tool),
            ("ocr_export", "save", "  Export Results", "Export recognized plate data & annotated output (Ctrl+S)", self._save_active_tool),
        ):
            btn = QPushButton(label)
            btn.setProperty("variant", "nav")
            btn.setProperty("collapsed", "false")
            btn.setIcon(make_icon(icon_name, PALETTE["accent_primary"], 14))
            btn.setToolTip(tip)
            btn.setAccessibleName(label.strip())
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(cb)
            ocr_layout.addWidget(btn)
            self._ocr_nav_actions[act_key] = (btn, label)

        ocr_layout.addStretch(1)
        self.sidebar_context_stack.addWidget(ocr_scroll)

        return self.sidebar_frame

    def toggle_category(self, category_key: str) -> None:
        """Expand or collapse a Dashboard academic category in the sidebar."""
        if category_key not in self._category_expanded:
            return
        expanded = not self._category_expanded[category_key]
        self._category_expanded[category_key] = expanded
        hdr_btn = self._category_headers.get(category_key)
        cat = next((c for c in CATEGORIES if c.key == category_key), None)
        if isinstance(hdr_btn, QPushButton) and cat is not None:
            arrow = "▾" if expanded else "▸"
            hdr_btn.setText(f"{arrow} {cat.title.upper()}")
        self._filter_sidebar(self.sidebar_search_input.text())

    def toggle_editor_category(self, category_key: str) -> None:
        """Expand or collapse a Classic Processing category inside the Editor LEFT sidebar."""
        if category_key not in self._editor_cat_expanded:
            return
        self._editor_cat_expanded[category_key] = not self._editor_cat_expanded[category_key]
        self._filter_sidebar(self.sidebar_search_input.text())

    def is_editor_category_expanded(self, category_key: str) -> bool:
        """Return whether an Editor Classic Processing sidebar category is currently expanded."""
        return bool(self._editor_cat_expanded.get(category_key, False))

    def toggle_sidebar(self) -> None:
        """Toggle the left navigation sidebar between expanded list and compact icon rail."""
        self.set_sidebar_collapsed(not self._sidebar_collapsed)

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        """Set collapsed state for the left navigation sidebar."""
        self._sidebar_collapsed = collapsed
        self.sidebar_frame.setFixedWidth(
            self.COLLAPSED_SIDEBAR_WIDTH if collapsed else self.EXPANDED_SIDEBAR_WIDTH
        )
        show_search = (not collapsed) and (self._active_workspace != "plate_recognition")
        self._sidebar_search_wrap.setVisible(show_search)
        if hasattr(self, "_ocr_info_card") and self._ocr_info_card is not None:
            self._ocr_info_card.setVisible(not collapsed)

        for hdr in self._category_headers.values():
            hdr.setVisible(not collapsed)
        for hdr in self._editor_nav_headers.values():
            hdr.setVisible(not collapsed)
        for cat_btn in self._editor_cat_headers.values():
            cat_btn.setVisible(not collapsed)
        for empty_lbl in self._editor_cat_empty_labels.values():
            empty_lbl.setVisible(False)
        if hasattr(self, "_editor_empty_search_card"):
            self._editor_empty_search_card.setVisible(False)

        collapsed_flag = "true" if collapsed else "false"
        ws_icon_sz = QSize(18, 18) if collapsed else QSize(15, 15)
        nav_icon_sz = QSize(17, 17) if collapsed else QSize(14, 14)

        def _sync_btn(btn: QPushButton, label: str, icon_sz: QSize) -> None:
            btn.setText("" if collapsed else label)
            btn.setIconSize(icon_sz)
            btn.setProperty("collapsed", collapsed_flag)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        for key, btn in self._workspace_buttons.items():
            _sync_btn(btn, self._workspace_labels[key], ws_icon_sz)
        for key, btn in self._nav_buttons.items():
            if key not in self._workspace_buttons:
                _sync_btn(btn, self._nav_labels[key], nav_icon_sz)
        for key, btn in self._editor_nav_buttons.items():
            _sync_btn(btn, self._editor_nav_labels[key], nav_icon_sz)
        for tid, btn in self._editor_op_buttons.items():
            _sync_btn(btn, self._editor_op_labels[tid], nav_icon_sz)
        for btn, label in self._ocr_nav_actions.values():
            _sync_btn(btn, label, nav_icon_sz)

        if not collapsed:
            self._filter_sidebar(self.sidebar_search_input.text())
        else:
            for btn in self._nav_buttons.values():
                btn.setVisible(True)
            for btn in self._editor_nav_buttons.values():
                btn.setVisible(True)
            for btn in self._editor_op_buttons.values():
                btn.setVisible(True)

    @property
    def sidebar_collapsed(self) -> bool:
        """Return ``True`` when the left navigation sidebar is in icon-rail mode."""
        return self._sidebar_collapsed

    def _filter_sidebar(self, query: str) -> None:
        if self._sidebar_collapsed:
            return
        q = query.strip().lower()
        q_tokens = [tok for tok in q.split() if tok]

        # Contextual Filter: Dashboard
        if "dashboard" in self._nav_buttons:
            self._nav_buttons["dashboard"].setVisible(True)
        for cat in CATEGORIES:
            any_visible = False
            cat_match = q in cat.title.lower() if q else False
            is_expanded = self._category_expanded.get(cat.key, True)
            for tool_id in self._category_tool_ids[cat.key]:
                label_text = self._nav_labels[tool_id].lower()
                keywords = _TOOL_KEYWORDS.get(tool_id, "")
                page = self._tool_pages.get(tool_id)
                subtitle = page._subtitle_label.text().lower() if page is not None else ""
                if not q:
                    visible = is_expanded
                else:
                    hay = f"{label_text} {keywords} {subtitle}"
                    visible = cat_match or (q in hay) or (len(q_tokens) > 1 and all(t in hay for t in q_tokens))
                self._nav_buttons[tool_id].setVisible(visible)
                if visible:
                    any_visible = True
            hdr = self._category_headers[cat.key]
            hdr.setVisible((not q) or any_visible)

        # Contextual Filter: Editor Studio (Tools + 9 Classic Processing Categories)
        any_editor_tool_visible = False
        for grp_key, _grp_title, items in self._EDITOR_SIDEBAR_GROUPS:
            grp_match = q in _grp_title.lower() if q else False
            any_ed = False
            for tkey, _ic, label, tip, kw in items:
                hay = f"{label} {tip} {kw}".lower()
                visible = (
                    (not q)
                    or grp_match
                    or (q in hay)
                    or (len(q_tokens) > 1 and all(t in hay for t in q_tokens))
                )
                self._editor_nav_buttons[tkey].setVisible(visible)
                if visible:
                    any_ed = True
                    any_editor_tool_visible = True
            self._editor_nav_headers[grp_key].setVisible(any_ed)

        if q and self._editor_cat_presearch_expanded is None:
            self._editor_cat_presearch_expanded = dict(self._editor_cat_expanded)
        elif not q and self._editor_cat_presearch_expanded is not None:
            self._editor_cat_expanded = dict(self._editor_cat_presearch_expanded)
            self._editor_cat_presearch_expanded = None

        grouped_ops = list_operations_by_dashboard_category(query, include_consolidated=False)
        any_classic_visible = False
        for group, matched_ops in grouped_ops:
            cat_btn = self._editor_cat_headers[group.key]
            all_ids = self._editor_cat_tool_ids[group.key]
            empty_lbl = self._editor_cat_empty_labels.get(group.key)
            if not q:
                expanded = self._editor_cat_expanded.get(group.key, len(all_ids) > 0)
                arrow = "▾" if expanded else "▸"
                cat_btn.setText(f"{arrow} {group.title.upper()} ({len(all_ids)})")
                cat_btn.setVisible(True)
                for tid in all_ids:
                    self._editor_op_buttons[tid].setVisible(expanded)
                if empty_lbl is not None:
                    empty_lbl.setVisible(expanded)
                any_classic_visible = True
            else:
                matched_ids = {spec.tool_id for spec in matched_ops}
                has_match = len(matched_ids) > 0
                if has_match:
                    self._editor_cat_expanded[group.key] = True
                cat_btn.setVisible(has_match)
                if has_match:
                    cat_btn.setText(f"▾ {group.title.upper()} ({len(matched_ids)})")
                    any_classic_visible = True
                for tid in all_ids:
                    self._editor_op_buttons[tid].setVisible(tid in matched_ids)
                if empty_lbl is not None:
                    empty_lbl.setVisible(False)

        if "classic" in self._editor_nav_headers:
            self._editor_nav_headers["classic"].setVisible((not q) or any_classic_visible)
        if hasattr(self, "_editor_empty_search_card"):
            self._editor_empty_search_card.setVisible(
                bool(q) and not any_editor_tool_visible and not any_classic_visible
            )

    def _on_editor_sidebar_tool_clicked(self, tool_key: str) -> None:
        if self._active_workspace != "editor_studio":
            self.navigate_to("editor_studio")
        self.editor_page.select_tool(tool_key, switch_tab=True)

    def _on_editor_sidebar_op_clicked(self, tool_id: str) -> None:
        if self._active_workspace != "editor_studio":
            self.navigate_to("editor_studio")
        self.editor_page.select_operation(tool_id, switch_tab=True)

    def _on_editor_active_tool_changed(self, tool_key: str) -> None:
        if self._active_workspace == "editor_studio":
            self._update_breadcrumb_for_key("editor_studio", editor_tool=tool_key)

    def _register_pages(self) -> None:
        self.dashboard_page = DashboardPage(self.image_state)
        self.dashboard_page.navigate_requested.connect(self.navigate_to)
        self.dashboard_page.load_requested.connect(self.open_image_dialog)
        self.dashboard_page.search_requested.connect(self.open_tool_search)
        self.dashboard_page.open_editor_requested.connect(lambda: self.navigate_to("editor_studio"))
        self._add_page("dashboard", self.dashboard_page)

        self.editor_page = EditorStudioPage()
        self.editor_page.status_message.connect(self.statusBar().showMessage)
        self.editor_page.send_to_toolbox_requested.connect(self._receive_image_from_editor)
        self.editor_page.document_changed.connect(self._on_editor_document_changed)
        self.editor_page.active_tool_changed.connect(self._on_editor_active_tool_changed)
        self.editor_page.bind_external_nav_buttons(self._editor_nav_buttons)
        self.editor_page.bind_external_op_buttons(self._editor_op_buttons)
        self._add_page("editor_studio", self.editor_page)

        try:
            self.plate_recognition_page = PlateRecognitionPage()
            self.plate_recognition_page.status_message.connect(self.statusBar().showMessage)
            self.plate_recognition_page.document_changed.connect(self._on_plate_document_changed)
            self._add_page("plate_recognition", self.plate_recognition_page)
        except Exception:
            logger.exception("Failed to initialize PlateRecognitionPage workspace.")
            raise

        tool_instances: list[BaseToolPage] = [
            # Basics (4)
            ImageInfoPage(self.image_state),
            GrayscaleConversionPage(self.image_state),
            MinMaxIntensityPage(self.image_state),
            ConnectivityAnalysisPage(self.image_state),
            # Geometry (5)
            TranslationPage(self.image_state),
            RotationPage(self.image_state),
            FlippingPage(self.image_state),
            ScalingPage(self.image_state),
            SkewingPage(self.image_state),
            # Histogram (3)
            HistogramCalculationPage(self.image_state),
            HistogramEqualizationPage(self.image_state),
            ContrastStretchingPage(self.image_state),
            # Intensity (5)
            NegativePage(self.image_state),
            LogarithmicPage(self.image_state),
            PowerGammaPage(self.image_state),
            BitPlaneSlicingPage(self.image_state),
            GrayLevelSlicingPage(self.image_state),
            # Smoothing (8)
            TraditionalFilterPage(self.image_state),
            PyramidalFilterPage(self.image_state),
            CircularFilterPage(self.image_state),
            ConeFilterPage(self.image_state),
            MedianFilterPage(self.image_state),
            GaussianFilterPage(self.image_state),
            MinFilterPage(self.image_state),
            MaxFilterPage(self.image_state),
            # Edges (6)
            LaplacianPage(self.image_state),
            SobelHorizontalPage(self.image_state),
            SobelVerticalPage(self.image_state),
            DiagonalEdgePage(self.image_state),
            CombinedEdgesPage(self.image_state),
            SobelGradientPipelinePage(self.image_state),
            # Frequency Domain (1)
            IdealLowPassDFTPage(self.image_state),
            # Morphological Operations (5)
            DilationPage(self.image_state),
            ErosionPage(self.image_state),
            OpeningPage(self.image_state),
            ClosingPage(self.image_state),
            MorphologicalGradientPage(self.image_state),
            # Segmentation & Compression (5)
            LoGSegmentationPage(self.image_state),
            ThresholdSegmentationPage(self.image_state),
            IterativeThresholdingPage(self.image_state),
            RegionGrowingPage(self.image_state),
            HuffmanCompressionPage(self.image_state),
        ]

        for page in tool_instances:
            page.status_message.connect(self.statusBar().showMessage)
            page.result_changed.connect(lambda _has_res: self._sync_header_actions())
            page.upload_requested.connect(self.open_image_dialog)
            page.open_in_editor_requested.connect(self.open_in_editor)
            self._tool_pages[page.tool_id] = page
            self._add_page(page.tool_id, page)

    def _build_search_dialog(self) -> ToolSearchDialog:
        entries: list[ToolSearchEntry] = [
            ToolSearchEntry(
                tool_id="dashboard",
                title="Dashboard Overview",
                category="Dashboard",
                subtitle="Academic Image Processing Toolbox — 42 operations across 9 categories",
                keywords="dashboard home overview academic toolbox 42",
            ),
            ToolSearchEntry(
                tool_id="editor_studio",
                title="Editor Studio",
                category="Editor Studio",
                subtitle="Independent interactive editor with Geometry, Adjustments, Noise, and all 42 Classic Processing ops",
                keywords="editor studio interactive crop rotate flip resize selection adjustments noise undo redo classic processing 42",
            ),
            *[
                ToolSearchEntry(
                    tool_id=spec.key,
                    title=spec.title,
                    category=spec.section_title,
                    subtitle=spec.subtitle,
                    keywords=" | ".join(spec.aliases),
                )
                for spec in APPLIED_AI_WORKSPACES
            ],
        ]
        # Dashboard 33 academic operations grouped by the 9 categories
        for cat in CATEGORIES:
            for tool_id, tool_name in cat.tools:
                page = self._tool_pages.get(tool_id)
                subtitle = page._subtitle_label.text() if page is not None else cat.description
                clean_name = tool_name.replace("&&", "&")
                entries.append(
                    ToolSearchEntry(
                        tool_id=tool_id,
                        title=clean_name,
                        category=cat.title,
                        subtitle=subtitle,
                        keywords=_TOOL_KEYWORDS.get(tool_id, ""),
                    )
                )

        # Editor Studio contextual tools (including Noise)
        editor_entries: tuple[tuple[str, str, str, str, str], ...] = (
            ("editor:noise", "Noise", "Editor Studio · Effects", "Synthesize Gaussian, Salt & Pepper, Uniform, or Speckle grain", "noise gaussian salt pepper uniform speckle random grain effects"),
            ("editor:adjust", "Light & Color Adjustments", "Editor Studio · Adjustments", "Live Brightness, Contrast, Exposure, Gamma, Saturation, Vibrance, Hue, Temp, Tint", "adjustments brightness contrast exposure gamma saturation vibrance hue temp tint"),
            ("editor:pan", "Pan Canvas", "Editor Studio · Canvas", "Drag and zoom around the Editor Studio canvas", "pan move hand zoom canvas"),
            ("editor:select", "Selection Mask", "Editor Studio · Canvas", "Rectangular or elliptical selection mask with feather and invert", "selection mask marquee rect ellipse feather invert"),
            ("editor:crop", "Crop Frame", "Editor Studio · Geometry", "Interactive aspect-ratio and numeric canvas crop", "crop frame trim aspect"),
            ("editor:rotate", "Rotate Tool", "Editor Studio · Geometry", "Quick 90°/180° turns or free-angle rotation with optional canvas expansion", "rotate angle 90 180 free"),
            ("editor:flip", "Flip Tool", "Editor Studio · Geometry", "Mirror horizontally, vertically, or across both axes (180°)", "flip flipping mirror horizontal vertical both axes 180"),
            ("editor:resize", "Resize Image", "Editor Studio · Geometry", "Scale dimensions with aspect lock and interpolation modes", "resize dimensions scale bilinear bicubic nearest area"),
            ("editor:history", "Edit History", "Editor Studio · History", "Jump across Undo/Redo snapshots inside Editor Studio", "history undo redo timeline snapshots"),
        )
        for tid, title, cat_name, sub, kw in editor_entries:
            entries.append(
                ToolSearchEntry(tool_id=tid, title=title, category=cat_name, subtitle=sub, keywords=kw)
            )

        # Classic Processing quick launchers (excluding consolidated Flipping -> Geometry Flip)
        for _group, ops in list_operations_by_dashboard_category(include_consolidated=False):
            for spec in ops:
                entries.append(
                    ToolSearchEntry(
                        tool_id=f"editor_op:{spec.tool_id}",
                        title=f"Classic: {spec.title}",
                        category=f"Editor Studio · {spec.category}",
                        subtitle=spec.summary,
                        keywords=f"classic processing pixellab ops editor {spec.keywords} {spec.category.lower()}",
                    )
                )

        dlg = ToolSearchDialog(entries, parent=self)
        dlg.tool_selected.connect(self.navigate_to)
        return dlg

    def open_tool_search(self) -> None:
        """Open the Ctrl+K command palette across Dashboard, Editor Studio, and Plate OCR."""
        self._search_dialog.open_and_focus()

    def open_about_dialog(self) -> None:
        """Show the clean PixelLab Studio About dialog with official branding & shortcuts."""
        dlg = QDialog(self)
        dlg.setWindowTitle("About PixelLab Studio")
        dlg.setModal(True)
        dlg.setMinimumWidth(420)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(14)
        logo_card = QFrame()
        logo_card.setObjectName("BrandLogoCard")
        logo_card.setFixedSize(96, 96)
        lc_layout = QVBoxLayout(logo_card)
        lc_layout.setContentsMargins(4, 4, 4, 4)
        lc_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel()
        lbl.setPixmap(load_logo_pixmap(88, 88))
        lc_layout.addWidget(lbl)
        top.addWidget(logo_card)

        info_col = QVBoxLayout()
        info_col.setSpacing(4)
        title = QLabel("PixelLab Studio")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "42 Academic Modules across 9 Categories\n"
            "Non-Destructive Editor Studio · Offline Bilingual Plate OCR"
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        info_col.addWidget(title)
        info_col.addWidget(sub)
        info_col.addStretch(1)
        top.addLayout(info_col, stretch=1)
        layout.addLayout(top)

        shortcuts_box = QFrame()
        shortcuts_box.setObjectName("DiagRow")
        sc_layout = QVBoxLayout(shortcuts_box)
        sc_layout.setContentsMargins(12, 10, 12, 10)
        sc_layout.setSpacing(4)
        sc_head = QLabel("Keyboard Shortcuts")
        sc_head.setObjectName("SectionTitle")
        sc_body = QLabel(
            "Ctrl + O       Open Image\n"
            "Ctrl + K       Quick Tool Search\n"
            "F5             Run Active Toolbox Operation\n"
            "Ctrl + S       Export Processed Output\n"
            "Ctrl + Z / Y   Undo / Redo in Editor Studio\n"
            "Escape         Cancel Preview / Crop / Selection\n"
            "V M C R F S A N P / B   Editor Tools & Before/After"
        )
        sc_body.setObjectName("MonoValue")
        sc_layout.addWidget(sc_head)
        sc_layout.addWidget(sc_body)
        layout.addWidget(shortcuts_box)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        ok_btn = QPushButton("Close")
        ok_btn.setProperty("variant", "primary")
        ok_btn.clicked.connect(dlg.accept)
        close_row.addWidget(ok_btn)
        layout.addLayout(close_row)
        dlg.exec()

    def _add_page(self, key: str, widget: QWidget) -> None:
        self._pages[key] = widget
        self.stack.addWidget(widget)

    def _register_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.open_image_dialog)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_active_tool)
        QShortcut(QKeySequence("Ctrl+K"), self, activated=self.open_tool_search)
        QShortcut(QKeySequence("F5"), self, activated=self._run_active_tool)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        urls = event.mimeData().urls()
        if any(Path(u.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS for u in urls if u.isLocalFile()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                local = Path(url.toLocalFile())
                if local.suffix.lower() in SUPPORTED_EXTENSIONS:
                    if self._active_key == "editor_studio":
                        self.editor_page.load_image_from_path(local)
                    elif self._active_key == "plate_recognition":
                        self.plate_recognition_page.load_image_from_path(local)
                    else:
                        self.load_image_from_path(local)
                    event.acceptProposedAction()
                    return
        QMessageBox.information(
            self,
            "Unsupported File",
            f"Drop an image with one of the supported formats: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

# ============================================================
# PIXELLAB GUI: SIDEBAR & STACK NAVIGATION
# SEARCH TAG: PX:GUI:NAVIGATION
# PURPOSE: Switch stacked pages and synchronize active sidebar highlights & breadcrumb.
# ============================================================
    def _update_breadcrumb_for_key(self, key: str, *, editor_tool: str | None = None) -> None:
        if key == "dashboard":
            full_crumb = "Dashboard"
        elif key == "editor_studio":
            tkey = editor_tool if editor_tool is not None else self.editor_page._active_rail_tool
            if tkey == "ops":
                tool_label = get_editor_operation(self.editor_page.current_operation_id).title
            else:
                tool_label = self._EDITOR_TOOL_CRUMBS.get(tkey)
            full_crumb = f"Editor Studio / {tool_label}" if tool_label else "Editor Studio"
        elif key in _APPLIED_AI_BY_KEY:
            full_crumb = _APPLIED_AI_BY_KEY[key].title
        else:
            full_crumb = f"Dashboard / {self._tool_pages[key].title}"
        elided_crumb = QFontMetrics(self._breadcrumb_label.font()).elidedText(
            full_crumb, Qt.TextElideMode.ElideRight, 240
        )
        self._breadcrumb_label.setText(elided_crumb)
        self._breadcrumb_label.setToolTip(full_crumb)

    def navigate_to(self, key: str) -> None:
        """Switch the active workspace or tool cleanly while isolating state."""
        editor_tool_target: str | None = None
        editor_op_target: str | None = None
        page_key = key

        if key.startswith("editor:"):
            editor_tool_target = key.split(":", 1)[1]
            page_key = "editor_studio"
        elif key.startswith("editor_op:"):
            editor_op_target = key.split(":", 1)[1]
            page_key = "editor_studio"

        if page_key not in self._pages:
            raise KeyError(f"Unknown page key: {key}")

        prev_key = self._active_key
        if prev_key != page_key and prev_key in self._tool_pages:
            self._tool_pages[prev_key].on_page_deactivated()

        # STEP 1: Determine target top-level workspace and switch QStackedWidget + contextual sidebar.
        if page_key == "editor_studio":
            workspace = "editor_studio"
            ctx_index = 1
        elif page_key in _APPLIED_AI_BY_KEY:
            workspace = "plate_recognition"
            ctx_index = 2
        else:
            workspace = "dashboard"
            ctx_index = 0

        self._active_key = page_key
        self._active_workspace = workspace
        self.stack.setCurrentWidget(self._pages[page_key])
        self.sidebar_context_stack.setCurrentIndex(ctx_index)
        self._sidebar_search_wrap.setVisible(
            (not self._sidebar_collapsed) and (workspace != "plate_recognition")
        )

        # Ensure academic category containing target tool is expanded cleanly.
        if page_key in self._tool_pages:
            for ckey, tids in self._category_tool_ids.items():
                if page_key in tids and not self._category_expanded.get(ckey, True):
                    self.toggle_category(ckey)

        # STEP 2: Refresh top-level Workspace Switcher & contextual sidebar active highlights.
        for ws_key, btn in self._workspace_buttons.items():
            is_ws_active = ws_key == workspace
            btn.setProperty("active", "true" if is_ws_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        for btn_key, btn in self._nav_buttons.items():
            if btn_key in self._workspace_buttons:
                continue
            is_active = btn_key == page_key
            btn.setProperty("active", "true" if is_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if workspace == "dashboard" and page_key in self._nav_buttons:
            self.sidebar_scroll_area.ensureWidgetVisible(self._nav_buttons[page_key])

        if editor_op_target is not None:
            for ckey, tids in self._editor_cat_tool_ids.items():
                if editor_op_target in tids and not self._editor_cat_expanded.get(ckey, True):
                    self.toggle_editor_category(ckey)
            self.editor_page.select_operation(editor_op_target, switch_tab=True)
            op_btn = self._editor_op_buttons.get(editor_op_target)
            if op_btn is not None:
                self._editor_nav_scroll.ensureWidgetVisible(op_btn)
        elif editor_tool_target is not None:
            self.editor_page.select_tool(editor_tool_target, switch_tab=True)
        elif page_key == "editor_studio":
            self.editor_page._sync_external_nav_highlight()

        # STEP 3: Update header breadcrumb, contextual Export button, StatusBar, and Auto Run lifecycle.
        self._update_breadcrumb_for_key(page_key)

        if page_key in self._tool_pages:
            self._tool_pages[page_key].on_page_activated()
        elif page_key == "dashboard":
            self.statusBar().showMessage("Dashboard — Overview")
        elif page_key == "editor_studio":
            if editor_op_target is None and editor_tool_target is None:
                self.editor_page.emit_current_status()
        elif page_key in _APPLIED_AI_BY_KEY:
            self.statusBar().showMessage(f"{_APPLIED_AI_BY_KEY[page_key].title} — Ready")
        self._sync_header_actions()
        self._refresh_header_status_pill()

    def _sync_header_actions(self) -> None:
        if self._active_key == "editor_studio":
            self.header_save_btn.setEnabled(self.editor_page.document.has_image())
            return
        if self._active_key == "plate_recognition":
            self.header_save_btn.setEnabled(self.plate_recognition_page.has_result())
            return
        page = self._tool_pages.get(self._active_key)
        can_export = (
            page is not None
            and not page.save_btn.isHidden()
            and page.save_btn.isEnabled()
        )
        self.header_save_btn.setEnabled(can_export)

    def get_tool_page(self, tool_id: str) -> BaseToolPage:
        """Return a registered tool page instance by ``tool_id``."""
        return self._tool_pages[tool_id]

    @property
    def tool_ids(self) -> tuple[str, ...]:
        """All 33 registered tool identifiers."""
        return tuple(self._tool_pages.keys())

    def _run_active_tool(self) -> None:
        if self._active_key == "plate_recognition":
            self.plate_recognition_page.run_recognition()
            return
        page = self._tool_pages.get(self._active_key)
        if page is not None and page.run_btn.isEnabled():
            page.run_operation()

    def _save_active_tool(self) -> None:
        if self._active_key == "editor_studio":
            self.editor_page.export_dialog()
            return
        if self._active_key == "plate_recognition":
            self.plate_recognition_page.export_results_dialog()
            return
        page = self._tool_pages.get(self._active_key)
        if page is not None and page.save_btn.isVisible() and page.save_btn.isEnabled():
            page.save_result()

    def open_in_editor(
        self,
        image: np.ndarray | None = None,
        source_label: str = "",
    ) -> bool:
        """Explicitly copy a Toolbox image/result into Editor Studio without altering Toolbox state."""
        target = image
        label = source_label
        if target is None:
            target = self.image_state.get_image()
            label = self.image_state.file_path or "toolbox_image.png"
        if target is None:
            self.navigate_to("editor_studio")
            return False
        self.editor_page.load_image_array(target.copy(), label or "toolbox_image.png")
        self.navigate_to("editor_studio")
        return True

    def _receive_image_from_editor(self, image: np.ndarray, label: str) -> None:
        """Explicitly transfer an edited Editor image into the Toolbox global ImageState."""
        img = image.copy()
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        self.image_state.set_image(img, label)
        self.statusBar().showMessage(
            f"Toolbox updated from Editor Studio ({img.shape[1]}×{img.shape[0]} px)."
        )

    def _on_editor_document_changed(self) -> None:
        if self._active_key == "editor_studio":
            self._sync_header_actions()
            self._refresh_header_status_pill()

    def _on_plate_document_changed(self) -> None:
        if self._active_key == "plate_recognition":
            self._sync_header_actions()
            self._refresh_header_status_pill()

    def load_image_from_path(self, path: str | Path) -> bool:
        """Load an image file into ``image_state`` with friendly error handling."""
        try:
            image = load_image(path)
            self.image_state.set_image(image, str(path))
            return True
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Image Load Error", str(exc))
            self.statusBar().showMessage(f"Failed to load image: {exc}")
            return False

    def open_image_dialog(self) -> None:
        """Open a native file picker for loading a local image into the active workspace."""
        if self._active_key == "editor_studio":
            self.editor_page.open_image_dialog()
            return
        if self._active_key == "plate_recognition":
            self.plate_recognition_page.open_image_dialog()
            return
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            f"Image Files ({patterns});;All Files (*)",
        )
        if file_path:
            self.load_image_from_path(file_path)

    def _refresh_header_status_pill(self) -> None:
        if self._active_key == "editor_studio":
            doc = self.editor_page.document
            img = doc.get_display_image()
            path = doc.source_path
            prefix = "Editor"
        elif self._active_key == "plate_recognition":
            img = self.plate_recognition_page.current_image
            path = self.plate_recognition_page.current_image_path
            prefix = "Plate OCR"
        else:
            img = self.image_state.get_image()
            path = self.image_state.file_path
            prefix = "Active Image"

        if img is None:
            self._image_status_pill.setText(
                "No Editor Image"
                if prefix == "Editor"
                else ("No Plate Image" if prefix == "Plate OCR" else "No Image Loaded")
            )
            self._image_status_pill.setToolTip("")
            return
        rows, cols = img.shape[:2]
        channels = 1 if img.ndim == 2 else img.shape[2]
        mode = "GRAY" if channels == 1 else ("RGBA" if channels == 4 else "RGB")
        full_name = Path(path).name if path else "In-Memory"
        short_name = full_name if len(full_name) <= 12 else f"{full_name[:10]}…"
        self._image_status_pill.setText(f"{short_name} · {cols}×{rows} · {mode}")
        self._image_status_pill.setToolTip(
            f"{prefix}: {path or 'In-Memory Buffer'}\nDimensions: {cols} × {rows} px\nMode: {mode} ({channels} ch)"
        )

    def _on_image_changed(self, image: object, path: str) -> None:
        if self._active_key != "editor_studio":
            self._refresh_header_status_pill()
        if image is None:
            if self._active_key not in ("editor_studio", "plate_recognition"):
                self.statusBar().showMessage("Workspace cleared.")
            self._sync_header_actions()
            return

        rows, cols = image.shape[:2]  # type: ignore[union-attr]
        channels = 1 if image.ndim == 2 else image.shape[2]  # type: ignore[union-attr]
        mode = "GRAY" if channels == 1 else ("RGBA" if channels == 4 else "RGB")
        full_name = Path(path).name if path else "In-Memory"
        if self._active_key not in ("editor_studio", "plate_recognition"):
            self.statusBar().showMessage(f"Loaded {full_name} ({cols}×{rows}, {mode}, {channels} ch)")
        self._sync_header_actions()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Gracefully stop background timers and worker pools before window destruction."""
        for page in self._tool_pages.values():
            if hasattr(page, "_auto_run_timer"):
                page._auto_run_timer.stop()
            if hasattr(page, "_debounce_timer"):
                page._debounce_timer.stop()
        self.editor_page.shutdown()
        self.plate_recognition_page.shutdown()
        super().closeEvent(event)
