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
from PySide6.QtCore import Qt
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
from ui.pages.base_tool_page import BaseToolPage
from ui.pages.basics_pages import (
    GrayscaleConversionPage,
    ImageInfoPage,
    MinMaxIntensityPage,
)
from ui.pages.dashboard_page import CATEGORIES, DashboardPage
from ui.pages.edge_pages import (
    CombinedEdgesPage,
    DiagonalEdgePage,
    LaplacianPage,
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
from ui.pages.morphology_pages import DilationPage, ErosionPage
from ui.pages.plate_recognition_page import PlateRecognitionPage
from ui.pages.segmentation_pages import LoGSegmentationPage, ThresholdSegmentationPage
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
        title="Arabic Plate OCR",
        subtitle="Egyptian Vehicle License Plate Recognition",
        section_key="applied_ai",
        section_title="Applied AI",
        icon="plate_ocr",
        aliases=(
            "Arabic Plate OCR",
            "Arabic Plate Recognition",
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
    "translation": "shift move offset tx ty warpAffine matrix",
    "rotation": "rotate angle degree trig center manual matrix",
    "flipping": "mirror flip vertical horizontal both axes",
    "scaling": "resize zoom crop nearest academic custom aspect ratio",
    "skewing": "shear affine 3-point solver linear matrix",
    "histogram_calculation": "bins frequencies distribution count 0-255 chart",
    "histogram_equalization": "contrast stretch cdf equalizeHist clahe adaptive luminance ycrcb clip limit tile grid compare",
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
    "ideal_low_pass_dft": "dft frequency domain ideal circular low pass filter spectrum quadrant shift idft d0 cutoff ycrcb luminance color",
    "dilation": "morphology dilate structuring element 9x9 binary threshold expand gap",
    "erosion": "morphology erode structuring element 9x9 binary threshold shrink speck",
    "log_segmentation": "segmentation log laplacian gaussian 5x5 kernel edge response norm_minmax",
    "threshold_segmentation": "segmentation threshold binary mask strict greater 128 100 foreground background",
}


class MainWindow(QMainWindow):
    """Primary desktop workstation hosting the Header, Sidebar, Dashboard, and 33 tool pages."""

    EXPANDED_SIDEBAR_WIDTH = 248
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
        self._category_headers: dict[str, QLabel] = {}
        self._category_tool_ids: dict[str, list[str]] = {}
        self._active_key: str = "dashboard"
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
        self.search_trigger_btn.setToolTip("Quickly search all 33 image processing tools (Ctrl+K)")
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

    def _build_sidebar(self) -> QFrame:
        self.sidebar_frame = QFrame()
        self.sidebar_frame.setObjectName("Sidebar")
        self.sidebar_frame.setFixedWidth(self.EXPANDED_SIDEBAR_WIDTH)

        outer = QVBoxLayout(self.sidebar_frame)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._sidebar_search_wrap = QWidget()
        search_wrap_layout = QVBoxLayout(self._sidebar_search_wrap)
        search_wrap_layout.setContentsMargins(10, 10, 10, 6)
        search_wrap_layout.setSpacing(0)

        self.sidebar_search_input = QLineEdit()
        self.sidebar_search_input.setObjectName("SidebarSearch")
        self.sidebar_search_input.setPlaceholderText("Filter tools…")
        self.sidebar_search_input.setClearButtonEnabled(True)
        self.sidebar_search_input.textChanged.connect(self._filter_sidebar)
        search_wrap_layout.addWidget(self.sidebar_search_input)
        outer.addWidget(self._sidebar_search_wrap)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, stretch=1)
        self.sidebar_scroll_area = scroll

        nav_container = QWidget()
        scroll.setWidget(nav_container)
        nav_layout = QVBoxLayout(nav_container)
        nav_layout.setContentsMargins(8, 6, 8, 12)
        nav_layout.setSpacing(2)

        dash_btn = QPushButton("  Dashboard Overview")
        dash_btn.setProperty("variant", "nav")
        dash_btn.setIcon(make_icon("dashboard", PALETTE["accent_primary"], 15))
        dash_btn.setToolTip("Dashboard Overview")
        dash_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        dash_btn.clicked.connect(lambda: self.navigate_to("dashboard"))
        nav_layout.addWidget(dash_btn)
        self._nav_buttons["dashboard"] = dash_btn
        self._nav_labels["dashboard"] = "  Dashboard Overview"

        editor_btn = QPushButton("  Editor Studio")
        editor_btn.setProperty("variant", "nav")
        editor_btn.setIcon(make_icon("editor", PALETTE["accent_primary"], 15))
        editor_btn.setToolTip("Editor Studio — Independent Interactive Image Editor")
        editor_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        editor_btn.clicked.connect(lambda: self.navigate_to("editor_studio"))
        nav_layout.addWidget(editor_btn)
        self._nav_buttons["editor_studio"] = editor_btn
        self._nav_labels["editor_studio"] = "  Editor Studio"

        for cat in CATEGORIES:
            cat_label = QLabel(cat.title.upper())
            cat_label.setObjectName("CategoryHeader")
            nav_layout.addWidget(cat_label)
            self._category_headers[cat.key] = cat_label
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
                nav_layout.addWidget(btn)
                self._nav_buttons[tool_id] = btn
                self._nav_labels[tool_id] = btn_text
                self._category_tool_ids[cat.key].append(tool_id)

        # Dedicated Applied AI section placed clearly after the 9 academic categories
        applied_hdr = QLabel("APPLIED AI")
        applied_hdr.setObjectName("CategoryHeader")
        nav_layout.addWidget(applied_hdr)
        self._category_headers["applied_ai"] = applied_hdr

        for spec in APPLIED_AI_WORKSPACES:
            btn_text = f"  {spec.title}"
            btn = QPushButton(btn_text)
            btn.setProperty("variant", "nav")
            btn.setIcon(make_icon(spec.icon, PALETTE["accent_primary"], 15))
            btn.setToolTip(f"{spec.section_title}: {spec.title} — {spec.subtitle}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, key=spec.key: self.navigate_to(key))
            nav_layout.addWidget(btn)
            self._nav_buttons[spec.key] = btn
            self._nav_labels[spec.key] = btn_text

        nav_layout.addStretch(1)
        return self.sidebar_frame

    def toggle_sidebar(self) -> None:
        """Toggle the left navigation sidebar between expanded list and compact icon rail."""
        self.set_sidebar_collapsed(not self._sidebar_collapsed)

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        """Set collapsed state for the left navigation sidebar."""
        self._sidebar_collapsed = collapsed
        self.sidebar_frame.setFixedWidth(
            self.COLLAPSED_SIDEBAR_WIDTH if collapsed else self.EXPANDED_SIDEBAR_WIDTH
        )
        self._sidebar_search_wrap.setVisible(not collapsed)

        for hdr in self._category_headers.values():
            hdr.setVisible(not collapsed)

        for key, btn in self._nav_buttons.items():
            btn.setText("" if collapsed else self._nav_labels[key])

        if not collapsed:
            self._filter_sidebar(self.sidebar_search_input.text())
        else:
            for btn in self._nav_buttons.values():
                btn.setVisible(True)

    @property
    def sidebar_collapsed(self) -> bool:
        """Return ``True`` when the left navigation sidebar is in icon-rail mode."""
        return self._sidebar_collapsed

    def _filter_sidebar(self, query: str) -> None:
        if self._sidebar_collapsed:
            return
        q = query.strip().lower()
        self._nav_buttons["dashboard"].setVisible(True)
        q_tokens = [tok for tok in q.split() if tok]
        editor_haystack = "editor studio interactive crop rotate flip resize selection adjustments undo redo"
        self._nav_buttons["editor_studio"].setVisible(
            not q
            or q in editor_haystack
            or (bool(q_tokens) and all(tok in editor_haystack for tok in q_tokens))
        )
        for cat in CATEGORIES:
            any_visible = False
            cat_match = q in cat.title.lower() if q else False
            for tool_id in self._category_tool_ids[cat.key]:
                label_text = self._nav_labels[tool_id].lower()
                keywords = _TOOL_KEYWORDS.get(tool_id, "")
                page = self._tool_pages.get(tool_id)
                subtitle = page._subtitle_label.text().lower() if page is not None else ""
                visible = (
                    not q
                    or cat_match
                    or q in label_text
                    or q in keywords
                    or q in subtitle
                )
                self._nav_buttons[tool_id].setVisible(visible)
                if visible:
                    any_visible = True
            self._category_headers[cat.key].setVisible(any_visible)

        any_applied_visible = False
        q_tokens = [tok for tok in q.split() if tok]
        for spec in APPLIED_AI_WORKSPACES:
            haystack = " ".join(
                (spec.section_title, spec.title, spec.subtitle, *spec.aliases)
            ).lower()
            visible = not q or q in haystack or (
                bool(q_tokens) and all(tok in haystack for tok in q_tokens)
            )
            self._nav_buttons[spec.key].setVisible(visible)
            if visible:
                any_applied_visible = True
        self._category_headers["applied_ai"].setVisible(any_applied_visible)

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
            # Basics
            ImageInfoPage(self.image_state),
            GrayscaleConversionPage(self.image_state),
            MinMaxIntensityPage(self.image_state),
            # Geometry
            TranslationPage(self.image_state),
            RotationPage(self.image_state),
            FlippingPage(self.image_state),
            ScalingPage(self.image_state),
            SkewingPage(self.image_state),
            # Histogram
            HistogramCalculationPage(self.image_state),
            HistogramEqualizationPage(self.image_state),
            # Intensity
            NegativePage(self.image_state),
            LogarithmicPage(self.image_state),
            PowerGammaPage(self.image_state),
            BitPlaneSlicingPage(self.image_state),
            GrayLevelSlicingPage(self.image_state),
            # Smoothing
            TraditionalFilterPage(self.image_state),
            PyramidalFilterPage(self.image_state),
            CircularFilterPage(self.image_state),
            ConeFilterPage(self.image_state),
            MedianFilterPage(self.image_state),
            GaussianFilterPage(self.image_state),
            MinFilterPage(self.image_state),
            MaxFilterPage(self.image_state),
            # Edges
            LaplacianPage(self.image_state),
            SobelHorizontalPage(self.image_state),
            SobelVerticalPage(self.image_state),
            DiagonalEdgePage(self.image_state),
            CombinedEdgesPage(self.image_state),
            # Frequency Domain
            IdealLowPassDFTPage(self.image_state),
            # Morphological Operations
            DilationPage(self.image_state),
            ErosionPage(self.image_state),
            # Segmentation
            LoGSegmentationPage(self.image_state),
            ThresholdSegmentationPage(self.image_state),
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
                tool_id="editor_studio",
                title="Editor Studio",
                category="Workspaces",
                subtitle="Independent interactive editor with Crop, Selection, Adjustments & 25 PixelLab ops",
                keywords="editor studio interactive crop rotate flip resize selection adjustments undo redo",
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
        dlg = ToolSearchDialog(entries, parent=self)
        dlg.tool_selected.connect(self.navigate_to)
        return dlg

    def open_tool_search(self) -> None:
        """Open the Ctrl+K command palette to jump to any of the 33 operations."""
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
            "Academic Image Processing Workstation\n"
            "33 Classical OpenCV & NumPy Modules across 9 Categories"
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
            "V M C R F S A P / B   Editor Tools & Before/After"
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
    def navigate_to(self, key: str) -> None:
        """Switch the central workspace to ``key`` ('dashboard' or any tool_id)."""
        if key not in self._pages:
            raise KeyError(f"Unknown page key: {key}")

        prev_key = self._active_key
        if prev_key != key and prev_key in self._tool_pages:
            self._tool_pages[prev_key].on_page_deactivated()

        # STEP 1: Switch the QStackedWidget to the requested tool or dashboard page.
        self._active_key = key
        self.stack.setCurrentWidget(self._pages[key])

        # STEP 2: Refresh sidebar QSS active property and ensure selected item is visible.
        for btn_key, btn in self._nav_buttons.items():
            is_active = btn_key == key
            btn.setProperty("active", "true" if is_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if key in self._nav_buttons:
            self.sidebar_scroll_area.ensureWidgetVisible(self._nav_buttons[key])

        # STEP 3: Update the header breadcrumb label, contextual Export button, and Auto Run lifecycle.
        if key == "dashboard":
            full_crumb = "Dashboard"
        elif key == "editor_studio":
            full_crumb = "Editor Studio"
        elif key in _APPLIED_AI_BY_KEY:
            full_crumb = _APPLIED_AI_BY_KEY[key].title
        else:
            full_crumb = self._tool_pages[key].title
        elided_crumb = QFontMetrics(self._breadcrumb_label.font()).elidedText(
            full_crumb, Qt.TextElideMode.ElideRight, 240
        )
        self._breadcrumb_label.setText(elided_crumb)
        self._breadcrumb_label.setToolTip(full_crumb)

        if key in self._tool_pages:
            self._tool_pages[key].on_page_activated()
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
