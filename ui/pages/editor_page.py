# ============================================================
# PIXELLAB GUI WORKSPACE: EDITOR STUDIO
# SEARCH TAG: PX:GUI:EDITOR_STUDIO
# PURPOSE: Independent interactive image-editing studio with Zoom/Pan/Crop/Selection,
#          contextual Inspector, grouped Light/Color Adjustments, interactive History,
#          async heavy preview worker, clear Export dialog, and direct reuse of
#          all 25 existing PixelLab algorithms via editor.operation_adapter.
# ============================================================
"""Independent Editor Studio workspace integrated with PixelLab Studio."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.image_io import SUPPORTED_EXTENSIONS, load_image
from core.image_state import ImageState
from editor import basic_edits
from editor.document import EditorDocument
from editor.noise import (
    NOISE_MODEL_SPECS,
    NOISE_TYPES,
    NoiseParams,
    NoiseType,
    apply_noise as run_noise_engine,
    generate_random_seed,
)
from editor.operation_adapter import (
    DFTCacheSlot,
    EditorOpExecutionResult,
    ParamSpec,
    execute_editor_operation,
    get_editor_operation,
)
from editor.selection import (
    SelectionShape,
    SelectionState,
    build_selection_mask,
    composite_with_mask,
)
from operations.frequency_domain import ideal_low_pass
from ui.editor.editor_canvas import CanvasTool, EditorCanvas
from ui.pages.base_tool_page import BaseToolPage
from ui.pages.tool_factory import create_tool_page
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon

_TOOL_LABELS: dict[str, str] = {
    "pan": "Move / Pan (V)",
    "select": "Selection (M)",
    "crop": "Crop (C)",
    "rotate": "Rotate (R)",
    "flip": "Flip (F)",
    "resize": "Resize (S)",
    "noise": "Noise (N)",
    "adjust": "Adjustments (A)",
    "ops": "Classic Processing (P)",
    "history": "History",
}

_TOOL_STACK_INDEX: dict[str, int] = {
    "pan": 0,
    "crop": 1,
    "rotate": 2,
    "flip": 3,
    "resize": 4,
    "select": 5,
    "noise": 6,
    "ops": 7,
}

# Right Inspector tab indices (Tool, Adjust, History). Classic Processing operations are
# configured inside the Tool tab (stack 7); they are browsed only from the LEFT sidebar.
_TAB_TOOL: int = 0
_TAB_ADJUST: int = 1
_TAB_HISTORY: int = 2

_NOISE_DEFAULT_PARAMS = NoiseParams()

_ASYNC_PIXEL_THRESHOLD: int = 1_000_000

_LIGHT_SPECS: tuple[tuple[str, str, int, int, int, float, bool, str, str], ...] = (
    ("brightness", "Brightness", -100, 100, 0, 1.0, False, "", "Uniform tonal lift or darken [-100..+100]."),
    ("exposure", "Exposure", -200, 200, 0, 100.0, True, " EV", "Photographic EV stop multiplier (2^EV) [-2.00..+2.00 EV]."),
    ("contrast", "Contrast", -100, 100, 0, 1.0, False, "", "Expand or compress midtone separation [-100..+100]."),
    ("gamma", "Gamma", 20, 300, 100, 100.0, True, "", "Non-linear midtone power curve x^(1/gamma) [0.20..3.00]."),
)

_COLOR_SPECS: tuple[tuple[str, str, int, int, int, float, bool, str, str], ...] = (
    ("saturation", "Saturation", -100, 100, 0, 1.0, False, "%", "Uniform chroma intensity scale [-100%..+100%]."),
    ("vibrance", "Vibrance", -100, 100, 0, 1.0, False, "%", "Boost muted colors while protecting saturated tones [-100%..+100%]."),
    ("hue", "Hue Shift", -180, 180, 0, 1.0, False, "°", "Circular color hue rotation [-180°..+180°]."),
    ("temperature", "Temp", -100, 100, 0, 1.0, False, "", "Cool blue (-) to warm amber (+) white balance [-100..+100]."),
    ("tint", "Tint", -100, 100, 0, 1.0, False, "", "Green (-) to magenta (+) color tint balance [-100..+100]."),
)

_ADJ_DEFAULTS: dict[str, float | int] = {
    "brightness": 0,
    "contrast": 0,
    "exposure": 0.0,
    "gamma": 1.0,
    "saturation": 0,
    "vibrance": 0,
    "hue": 0,
    "temperature": 0,
    "tint": 0,
}


class _EditorOpSignals(QObject):
    """Qt signal carrier emitted back to the main GUI thread on worker completion."""

    finished = Signal(int, bool, object, str)


class _EditorOpTask(QRunnable):
    """Background worker executing heavy Editor Studio operations off the GUI thread."""

    def __init__(
        self,
        token: int,
        commit: bool,
        tool_id: str,
        image: np.ndarray,
        params: dict[str, Any],
        selection: SelectionState | None,
        dft_cache: DFTCacheSlot,
        dft_source_token: int,
        lock: threading.Lock,
    ) -> None:
        super().__init__()
        self.signals = _EditorOpSignals()
        self._token = token
        self._commit = commit
        self._tool_id = tool_id
        self._image = image
        self._params = params
        self._selection = selection
        self._dft_cache = dft_cache
        self._dft_source_token = dft_source_token
        self._lock = lock

    def run(self) -> None:
        try:
            with self._lock:
                res = execute_editor_operation(
                    self._tool_id,
                    self._image,
                    self._params,
                    selection=self._selection,
                    dft_cache=self._dft_cache,
                    dft_source_token=self._dft_source_token,
                )
            self.signals.finished.emit(self._token, self._commit, res, "")
        except Exception as exc:  # noqa: BLE001
            self.signals.finished.emit(self._token, self._commit, None, str(exc))


class _EditorNoiseTask(QRunnable):
    """Background worker executing large-image Noise previews/commits off the GUI thread."""

    def __init__(
        self,
        token: int,
        commit: bool,
        image: np.ndarray,
        params: NoiseParams,
        selection: SelectionState | None,
        seed: int,
        doc_revision: int,
    ) -> None:
        super().__init__()
        self.signals = _EditorOpSignals()
        self._token = token
        self._commit = commit
        self._image = image
        self._params = params
        self._selection = selection
        self._seed = seed
        self._doc_revision = doc_revision

    def run(self) -> None:
        try:
            out = run_noise_engine(
                self._image,
                self._params,
                selection=self._selection,
                seed=self._seed,
            )
            payload = (self._doc_revision, self._params, self._seed, self._selection, out)
            self.signals.finished.emit(self._token, self._commit, payload, "")
        except Exception as exc:  # noqa: BLE001
            self.signals.finished.emit(self._token, self._commit, None, str(exc))


class EditorExportDialog(QDialog):
    """Single-step export dialog clearly showing dimensions, format, alpha status, and destination."""

    _FORMAT_SPECS: tuple[tuple[str, str], ...] = (
        ("PNG — Lossless (Preserves Alpha)", ".png"),
        ("JPEG — Compressed (Opaque RGB)", ".jpg"),
        ("BMP — Uncompressed (Opaque RGB)", ".bmp"),
    )

    def __init__(
        self,
        display_image: np.ndarray,
        source_path: str,
        is_preview: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Edited Image")
        self.setModal(True)
        self.setMinimumWidth(460)

        h, w = display_image.shape[:2]
        ch = 1 if display_image.ndim == 2 else display_image.shape[2]
        self._channels = ch
        self._source_path = source_path.strip()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("Export Edited Image")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        # Document summary card
        summary = QFrame()
        summary.setObjectName("DiagRow")
        s_lay = QGridLayout(summary)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(6)

        mode = "GRAY (1 ch)" if ch == 1 else ("RGBA (4 ch)" if ch == 4 else "RGB (3 ch)")
        src_kind = "Uncommitted Preview" if is_preview else "Committed Working Image"
        src_name = Path(self._source_path).name if self._source_path else "In-Memory Buffer"

        s_lay.addWidget(QLabel("Export Source:"), 0, 0)
        self.export_source_label = QLabel(f"{src_kind} ({src_name})")
        self.export_source_label.setObjectName("MonoValue")
        s_lay.addWidget(self.export_source_label, 0, 1)

        s_lay.addWidget(QLabel("Dimensions:"), 1, 0)
        self.export_dims_label = QLabel(f"{w} × {h} px · {mode}")
        self.export_dims_label.setObjectName("MonoValue")
        s_lay.addWidget(self.export_dims_label, 1, 1)
        layout.addWidget(summary)

        # Format selector
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(8)
        fmt_row.addWidget(QLabel("Format:"))
        self.format_combo = QComboBox()
        for label, ext in self._FORMAT_SPECS:
            self.format_combo.addItem(label, ext)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self.format_combo, stretch=1)
        layout.addLayout(fmt_row)

        self.alpha_status_label = QLabel("")
        self.alpha_status_label.setObjectName("ConversionNotice")
        self.alpha_status_label.setWordWrap(True)
        layout.addWidget(self.alpha_status_label)

        # Destination path row (never defaults to overwriting source file)
        dest_hdr = QLabel("Destination File:")
        layout.addWidget(dest_hdr)

        dest_row = QHBoxLayout()
        dest_row.setSpacing(6)
        self.path_edit = QLineEdit()
        self.path_edit.setObjectName("PaletteSearch")
        self.path_edit.setText(self._default_destination(".png"))
        self.path_edit.textChanged.connect(self._validate_destination)
        dest_row.addWidget(self.path_edit, stretch=1)

        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setProperty("variant", "compact")
        self.btn_browse.clicked.connect(self._browse_destination)
        dest_row.addWidget(self.btn_browse)
        layout.addLayout(dest_row)

        self.overwrite_warning_label = QLabel("")
        self.overwrite_warning_label.setObjectName("MutedText")
        self.overwrite_warning_label.setStyleSheet("color: #FCD34D;")
        self.overwrite_warning_label.setWordWrap(True)
        self.overwrite_warning_label.hide()
        layout.addWidget(self.overwrite_warning_label)

        # Dialog action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setProperty("variant", "compact")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_confirm_export = QPushButton("Export Image")
        self.btn_confirm_export.setProperty("variant", "primary")
        self.btn_confirm_export.setIcon(make_icon("save", PALETTE["accent_primary_text"], 14))
        self.btn_confirm_export.clicked.connect(self._accept_export)
        btn_row.addWidget(self.btn_confirm_export)
        layout.addLayout(btn_row)

        self._sync_alpha_note()
        self._validate_destination()

    def _default_destination(self, ext: str) -> str:
        if self._source_path:
            p = Path(self._source_path)
            stem = p.stem or "pixellab"
            candidate = p.with_name(f"{stem}_edited{ext}") if str(p.parent) not in ("", ".") else Path(f"{stem}_edited{ext}")
            return str(candidate)
        return f"pixellab_edited{ext}"

    def _on_format_changed(self) -> None:
        ext = str(self.format_combo.currentData())
        cur = self.path_edit.text().strip()
        if cur:
            p = Path(cur)
            self.path_edit.setText(str(p.with_suffix(ext)))
        else:
            self.path_edit.setText(self._default_destination(ext))
        self._sync_alpha_note()

    def _sync_alpha_note(self) -> None:
        ext = str(self.format_combo.currentData())
        if self._channels == 4:
            if ext == ".png":
                self.alpha_status_label.setText(
                    "Transparency: Alpha channel (4-ch RGBA) will be preserved losslessly in PNG."
                )
            else:
                self.alpha_status_label.setText(
                    f"Transparency: {ext.upper().lstrip('.')} does not support alpha; transparency will flatten to opaque RGB."
                )
        else:
            self.alpha_status_label.setText(
                f"Opaque { 'Grayscale' if self._channels == 1 else 'RGB' } output — no alpha channel present."
            )

    def _browse_destination(self) -> None:
        ext = str(self.format_combo.currentData())
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Choose Export Destination",
            self.path_edit.text() or self._default_destination(ext),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;BMP Image (*.bmp)",
        )
        if path_str:
            self.path_edit.setText(path_str)
            suf = Path(path_str).suffix.lower()
            target_ext = ".jpg" if suf in (".jpg", ".jpeg") else (".bmp" if suf == ".bmp" else ".png")
            idx = self.format_combo.findData(target_ext)
            if idx >= 0:
                self.format_combo.blockSignals(True)
                self.format_combo.setCurrentIndex(idx)
                self.format_combo.blockSignals(False)
                self._sync_alpha_note()

    def _validate_destination(self) -> None:
        text = self.path_edit.text().strip()
        self.btn_confirm_export.setEnabled(bool(text))
        same_as_source = False
        if text and self._source_path:
            try:
                same_as_source = Path(text).resolve(strict=False) == Path(self._source_path).resolve(strict=False)
            except OSError:
                same_as_source = text == self._source_path
        if same_as_source:
            self.overwrite_warning_label.setText(
                "Note: Destination matches the original uploaded file path and will overwrite it on disk."
            )
            self.overwrite_warning_label.show()
        else:
            self.overwrite_warning_label.hide()

    def _accept_export(self) -> None:
        if not self.path_edit.text().strip():
            return
        self.accept()

    @property
    def selected_path(self) -> Path:
        """Return validated destination Path with selected format extension."""
        raw = self.path_edit.text().strip()
        p = Path(raw)
        if not p.suffix:
            p = p.with_suffix(str(self.format_combo.currentData()))
        return p


class _AdaptiveStackedWidget(QStackedWidget):
    """QStackedWidget whose vertical sizeHint adapts to the active page only."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.currentChanged.connect(lambda _idx: self.updateGeometry())

    def sizeHint(self) -> Any:
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> Any:
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


class EditorStudioPage(QWidget):
    """Independent interactive Editor Studio preserving document isolation from the Toolbox."""

    status_message = Signal(str)
    send_to_toolbox_requested = Signal(object, str)
    document_changed = Signal()
    active_tool_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document = EditorDocument()
        # Isolated ImageState feeding Editor's 33 Dashboard tool pages (never touches Dashboard ImageState).
        self._op_image_state = ImageState(self)
        self._editor_tool_pages: dict[str, BaseToolPage] = {}
        self._editor_stage_containers: dict[str, QWidget] = {}
        self._active_classic_page: BaseToolPage | None = None
        self._classic_page_container = QWidget(self)
        self._classic_page_container.hide()
        self._synced_doc_revision: int = -1
        self._syncing_classic_preview: bool = False
        self._dft_cache = DFTCacheSlot()
        self._dft_lock = threading.Lock()
        self._source_token: int = 0
        self._active_job_token: int = 0
        self._is_processing: bool = False
        self._last_op_result: EditorOpExecutionResult | None = None
        self._current_tool_id: str = "traditional_filter"
        self._active_rail_tool: str = "pan"
        self._last_tool_tab_key: str = "pan"
        self._populated_tool_id: str | None = None
        self.tool_rail_buttons: dict[str, QPushButton] = {}
        self._param_widgets: dict[str, tuple[ParamSpec, Any]] = {}
        self._adj_controls: dict[str, tuple[QSlider, Any, float]] = {}
        self._adj_labels: dict[str, QLabel] = {}
        self._adj_reset_btns: dict[str, QPushButton] = {}
        # Classic Processing operation buttons owned by the MainWindow LEFT sidebar (stateless view).
        self.op_nav_buttons: dict[str, QPushButton] = {}
        self._pending_tasks: list[QRunnable] = []

        # Dedicated Noise preview state (stable seed per preview session; never accumulates)
        self._noise_preview_seed: int = generate_random_seed()
        self._noise_preview_active: bool = False
        self._noise_preview_cache: (
            tuple[int, NoiseParams, int, SelectionState, np.ndarray] | None
        ) = None

        self._adj_timer = QTimer(self)
        self._adj_timer.setSingleShot(True)
        self._adj_timer.setInterval(40)
        self._adj_timer.timeout.connect(self._run_adjustment_preview)

        self._noise_timer = QTimer(self)
        self._noise_timer.setSingleShot(True)
        self._noise_timer.setInterval(45)
        self._noise_timer.timeout.connect(self._run_noise_preview_debounced)

        self._dft_slider_timer = QTimer(self)
        self._dft_slider_timer.setSingleShot(True)
        self._dft_slider_timer.setInterval(35)
        self._dft_slider_timer.timeout.connect(self._on_dft_slider_debounce)

        self._op_auto_timer = QTimer(self)
        self._op_auto_timer.setSingleShot(True)
        self._op_auto_timer.setInterval(50)
        self._op_auto_timer.timeout.connect(self._on_btn_op_preview)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_toolbar())

        # Inline non-blocking error banner (visible across both Canvas and 33-op Classic modes)
        self.error_banner = QFrame()
        self.error_banner.setObjectName("InlineErrorBar")
        e_layout = QHBoxLayout(self.error_banner)
        e_layout.setContentsMargins(10, 6, 10, 6)
        e_layout.setSpacing(8)
        e_icon = QLabel()
        e_icon.setPixmap(make_icon("alert", PALETTE["accent_error"], 15).pixmap(15, 15))
        e_layout.addWidget(e_icon)
        self.error_banner_label = QLabel("")
        self.error_banner_label.setWordWrap(True)
        self.error_banner_label.setStyleSheet("color: #FECDD3; font-weight: 600;")
        e_layout.addWidget(self.error_banner_label, stretch=1)
        self.btn_dismiss_error = QPushButton("Dismiss")
        self.btn_dismiss_error.setProperty("variant", "compact")
        self.btn_dismiss_error.clicked.connect(self.clear_error)
        e_layout.addWidget(self.btn_dismiss_error)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.setHandleWidth(6)

        self.center_area = self._build_center_area()
        self.inspector_panel = self._build_right_inspector()
        self.workspace_splitter.addWidget(self.center_area)
        self.workspace_splitter.addWidget(self.inspector_panel)
        self.workspace_splitter.setStretchFactor(0, 7)
        self.workspace_splitter.setStretchFactor(1, 3)
        self.workspace_splitter.setSizes([680, 340])

        root.addWidget(self.workspace_splitter, stretch=1)

        self._register_editor_shortcuts()
        self._sync_ui_state()
        self._populate_operation_params(self._current_tool_id)
        self._sync_op_compatibility_ui()
        self._sync_noise_ui_metadata()

    # ------------------------------------------------------------------
    # Top Toolbar, Left Tool Rail, Center Canvas, Contextual Right Inspector
    # ------------------------------------------------------------------
    @staticmethod
    def _vsep() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFixedWidth(1)
        line.setFixedHeight(22)
        line.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")
        return line

    @staticmethod
    def _hsep() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")
        return line

    def _build_top_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("ToolToolbar")
        bar.setFixedHeight(48)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        def _mk_btn(
            text: str,
            icon_name: str,
            tooltip: str,
            *,
            variant: str = "compact",
            icon_only: bool = False,
            checkable: bool = False,
        ) -> QPushButton:
            btn = QPushButton("" if icon_only else text)
            btn.setProperty("variant", variant)
            color = (
                PALETTE["accent_primary_text"]
                if variant == "primary"
                else PALETTE["text_primary"]
            )
            btn.setIcon(make_icon(icon_name, color, 14))
            btn.setToolTip(tooltip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setCheckable(checkable)
            if icon_only:
                btn.setFixedSize(30, 30)
            return btn

        # File & History group
        self.btn_open = _mk_btn("Open", "upload", "Open an image into Editor Studio (Ctrl+O)")
        self.btn_open.clicked.connect(self.open_image_dialog)
        layout.addWidget(self.btn_open)

        self.btn_undo = _mk_btn("", "undo", "Undo last committed edit (Ctrl+Z)", icon_only=True)
        self.btn_undo.clicked.connect(self.undo)
        layout.addWidget(self.btn_undo)

        self.btn_redo = _mk_btn("", "redo", "Redo undone edit (Ctrl+Y / Ctrl+Shift+Z)", icon_only=True)
        self.btn_redo.clicked.connect(self.redo)
        layout.addWidget(self.btn_redo)

        self.btn_reset = _mk_btn("Reset", "reset", "Reset entire working image back to original uploaded image")
        self.btn_reset.clicked.connect(self.reset_all)
        layout.addWidget(self.btn_reset)

        layout.addWidget(self._vsep())

        # Comparison & Zoom group
        self.btn_before_after = _mk_btn(
            "Before/After",
            "compare",
            "Toggle interactive Before vs After split comparison (B)",
            variant="segment",
            checkable=True,
        )
        self.btn_before_after.setMinimumHeight(28)
        self.btn_before_after.toggled.connect(self._on_before_after_toggled)
        layout.addWidget(self.btn_before_after)

        self.btn_zoom_out = _mk_btn("", "zoom_out", "Zoom Out (Ctrl+-)", icon_only=True)
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_out())
        layout.addWidget(self.btn_zoom_out)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("StatusPill")
        self.zoom_label.setFixedWidth(50)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.zoom_label)

        self.btn_zoom_in = _mk_btn("", "zoom_in", "Zoom In (Ctrl+=)", icon_only=True)
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_in())
        layout.addWidget(self.btn_zoom_in)

        self.btn_fit = _mk_btn("Fit", "fit", "Fit image cleanly inside canvas (Ctrl+0)")
        self.btn_fit.clicked.connect(lambda: self.canvas.fit_to_view())
        layout.addWidget(self.btn_fit)

        self.btn_actual_size = _mk_btn("1:1", "image", "View image at actual 100% pixel scale (Ctrl+1)")
        self.btn_actual_size.clicked.connect(lambda: self.canvas.actual_size())
        layout.addWidget(self.btn_actual_size)

        layout.addStretch(1)

        # Quick History access (reachable from all 33 Classic Processing workspaces and Canvas tools)
        self.btn_history = _mk_btn(
            "History",
            "history",
            "Open Edit History, Undo/Redo stack & revision jump list",
        )
        self.btn_history.clicked.connect(lambda: self.select_tool("history", switch_tab=True))
        layout.addWidget(self.btn_history)

        # Handoff & Export group
        self.btn_send_to_toolbox = _mk_btn(
            "To Toolbox",
            "send",
            "Copy current edited image into Image Processing Toolbox",
        )
        self.btn_send_to_toolbox.clicked.connect(self.send_to_toolbox)
        layout.addWidget(self.btn_send_to_toolbox)

        self.btn_export = _mk_btn(
            "Export",
            "save",
            "Export final edited image (PNG, JPEG, BMP) (Ctrl+S)",
            variant="primary",
        )
        self.btn_export.clicked.connect(self.export_dialog)
        layout.addWidget(self.btn_export)

        self.btn_toggle_inspector = _mk_btn(
            "",
            "panel_right",
            "Show or hide the Right Inspector panel",
            variant="segment",
            icon_only=True,
            checkable=True,
        )
        self.btn_toggle_inspector.setChecked(True)
        self.btn_toggle_inspector.toggled.connect(self.set_inspector_visible)
        layout.addWidget(self.btn_toggle_inspector)
        return bar

    def bind_external_nav_buttons(self, buttons: dict[str, QPushButton]) -> None:
        """Bind contextual Editor navigation buttons from MainWindow sidebar."""
        self.tool_rail_buttons = dict(buttons)
        self._sync_external_nav_highlight()
        has_img = self.document.has_image()
        for key, btn in self.tool_rail_buttons.items():
            if key == "pan":
                btn.setEnabled(True)
            else:
                btn.setEnabled(has_img)

    def bind_external_op_buttons(self, buttons: dict[str, QPushButton]) -> None:
        """Bind LEFT sidebar Classic Processing operation buttons (keyed by Editor ``tool_id``)."""
        self.op_nav_buttons = dict(buttons)
        has_img = self.document.has_image()
        for btn in self.op_nav_buttons.values():
            btn.setEnabled(has_img)
        self._sync_external_nav_highlight()

    def _sync_external_nav_highlight(self) -> None:
        for key, btn in self.tool_rail_buttons.items():
            is_act = key == self._active_rail_tool
            btn.blockSignals(True)
            if btn.isCheckable():
                btn.setChecked(is_act)
            btn.setProperty("active", "true" if is_act else "false")
            btn.blockSignals(False)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        ops_active = self._active_rail_tool == "ops"
        for tid, btn in self.op_nav_buttons.items():
            is_act = ops_active and tid == self._current_tool_id
            btn.blockSignals(True)
            if btn.isCheckable():
                btn.setChecked(is_act)
            btn.setProperty("active", "true" if is_act else "false")
            btn.blockSignals(False)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_inspector_visible(self, visible: bool) -> None:
        """Show or collapse the right contextual Inspector while recovering canvas space."""
        self.inspector_panel.setVisible(visible)
        if hasattr(self, "btn_toggle_inspector"):
            self.btn_toggle_inspector.blockSignals(True)
            self.btn_toggle_inspector.setChecked(visible)
            self.btn_toggle_inspector.blockSignals(False)
        if visible:
            total_w = max(900, self.workspace_splitter.width())
            insp_w = max(336, int(total_w * 0.34))
            self.workspace_splitter.setSizes([max(300, total_w - insp_w), insp_w])

    def _build_classic_inspector_host(self) -> QWidget:
        """Build the Right Inspector host for all 33 Dashboard-parity Classic Processing operations.

        Keeps the Editor center as ONE single interactive EditorCanvas while hosting the
        authentic Dashboard Parameters / Academic / Diagnostics tabs and on-demand intermediate
        stage visualizations (Binary Input, DFT spectra, Histograms) inside the Right Inspector.
        """
        host = QWidget()
        v_lay = QVBoxLayout(host)
        v_lay.setContentsMargins(0, 0, 0, 0)
        v_lay.setSpacing(6)

        # Compact Operation Header + Commit & Scope Controls
        hdr = QFrame()
        hdr.setObjectName("MatrixCell")
        h_lay = QVBoxLayout(hdr)
        h_lay.setContentsMargins(10, 8, 10, 8)
        h_lay.setSpacing(6)

        self.classic_op_title_label = QLabel("Classic Operation")
        self.classic_op_title_label.setObjectName("SectionTitle")
        self.classic_op_title_label.setWordWrap(True)
        self.classic_op_title_label.setMinimumWidth(0)
        h_lay.addWidget(self.classic_op_title_label)

        self.classic_op_source_pill = QLabel("")
        self.classic_op_source_pill.setObjectName("SourcePill")
        self.classic_op_source_pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        h_lay.addWidget(self.classic_op_source_pill)

        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.classic_auto_run_chk = QCheckBox("Auto Preview")
        self.classic_auto_run_chk.setChecked(self._op_image_state.auto_run_enabled)
        self.classic_auto_run_chk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.classic_auto_run_chk.toggled.connect(self._op_image_state.set_auto_run_enabled)
        self._op_image_state.auto_run_changed.connect(self._on_op_auto_run_synced)
        run_row.addWidget(self.classic_auto_run_chk)
        run_row.addStretch(1)

        self.btn_classic_recalc = QPushButton("Run")
        self.btn_classic_recalc.setProperty("variant", "compact")
        self.btn_classic_recalc.setIcon(make_icon("play", PALETTE["text_primary"], 12))
        self.btn_classic_recalc.setToolTip("Recalculate preview on the central canvas (F5)")
        self.btn_classic_recalc.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_classic_recalc.clicked.connect(self._on_classic_recalc_clicked)
        run_row.addWidget(self.btn_classic_recalc)

        self.btn_classic_reset = QPushButton("Reset")
        self.btn_classic_reset.setProperty("variant", "compact")
        self.btn_classic_reset.setIcon(make_icon("reset", PALETTE["text_primary"], 12))
        self.btn_classic_reset.setToolTip("Reset operation parameters to academic defaults")
        self.btn_classic_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_classic_reset.clicked.connect(self._on_classic_reset_clicked)
        run_row.addWidget(self.btn_classic_reset)
        h_lay.addLayout(run_row)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(8)
        self.classic_scope_group = QButtonGroup(self)
        self.classic_scope_full_radio = QRadioButton("Entire Image")
        self.classic_scope_sel_radio = QRadioButton("Selected Region")
        self.classic_scope_full_radio.setChecked(True)
        self.classic_scope_group.addButton(self.classic_scope_full_radio, 0)
        self.classic_scope_group.addButton(self.classic_scope_sel_radio, 1)
        self.classic_scope_full_radio.toggled.connect(self._on_classic_scope_toggled)
        self.classic_scope_sel_radio.toggled.connect(self._on_classic_scope_toggled)
        scope_row.addWidget(self.classic_scope_full_radio)
        scope_row.addWidget(self.classic_scope_sel_radio)
        scope_row.addStretch(1)
        h_lay.addLayout(scope_row)

        self.classic_scope_hint = QLabel("Live preview updates the central canvas — click Apply to commit.")
        self.classic_scope_hint.setObjectName("MutedText")
        self.classic_scope_hint.setWordWrap(True)
        self.classic_scope_hint.setMinimumWidth(0)
        h_lay.addWidget(self.classic_scope_hint)

        commit_row = QHBoxLayout()
        commit_row.setSpacing(6)
        self.btn_classic_cancel = QPushButton("Cancel")
        self.btn_classic_cancel.setProperty("variant", "compact")
        self.btn_classic_cancel.setIcon(make_icon("x", PALETTE["text_primary"], 13))
        self.btn_classic_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_classic_cancel.setToolTip("Discard uncommitted preview and restore committed image (Escape)")
        self.btn_classic_cancel.clicked.connect(self.cancel_preview)
        commit_row.addWidget(self.btn_classic_cancel, stretch=1)

        self.btn_classic_apply = QPushButton("Apply")
        self.btn_classic_apply.setProperty("variant", "primary")
        self.btn_classic_apply.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_classic_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_classic_apply.setToolTip("Commit the previewed result into EditorDocument History")
        self.btn_classic_apply.clicked.connect(self.apply_classic_operation)
        commit_row.addWidget(self.btn_classic_apply, stretch=2)
        h_lay.addLayout(commit_row)

        v_lay.addWidget(hdr)

        # On-demand collapsible Intermediate Stages drawer (Binary Input, DFT spectra, Histograms)
        self.btn_classic_stages_toggle = QPushButton("Show Intermediate Stages")
        self.btn_classic_stages_toggle.setProperty("variant", "compact")
        self.btn_classic_stages_toggle.setIcon(make_icon("layers", PALETTE["accent_primary"], 13))
        self.btn_classic_stages_toggle.setCheckable(True)
        self.btn_classic_stages_toggle.setChecked(False)
        self.btn_classic_stages_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_classic_stages_toggle.toggled.connect(self._on_classic_stages_toggled)
        self.btn_classic_stages_toggle.hide()
        v_lay.addWidget(self.btn_classic_stages_toggle)

        self.classic_stages_frame = QFrame()
        self.classic_stages_frame.setObjectName("MatrixCell")
        st_lay = QVBoxLayout(self.classic_stages_frame)
        st_lay.setContentsMargins(6, 6, 6, 6)
        st_lay.setSpacing(4)
        self.classic_stages_stack = QStackedWidget()
        self.classic_stages_stack.setMinimumHeight(210)
        self.classic_stages_stack.setMaximumHeight(280)
        st_lay.addWidget(self.classic_stages_stack)
        self.classic_stages_frame.hide()
        v_lay.addWidget(self.classic_stages_frame)

        # Authentic Dashboard Parameters / Academic / Diagnostics QTabWidget per operation
        self.editor_inspector_stack = QStackedWidget()
        v_lay.addWidget(self.editor_inspector_stack, stretch=1)
        return host

    def _on_op_auto_run_synced(self, enabled: bool) -> None:
        if hasattr(self, "classic_auto_run_chk") and self.classic_auto_run_chk.isChecked() != enabled:
            self.classic_auto_run_chk.blockSignals(True)
            self.classic_auto_run_chk.setChecked(enabled)
            self.classic_auto_run_chk.blockSignals(False)

    def _on_classic_recalc_clicked(self) -> None:
        if self._active_classic_page is not None:
            self._sync_op_image_state_from_doc(force=False)
            self._active_classic_page.run_operation(auto=False)

    def _on_classic_reset_clicked(self) -> None:
        if self._active_classic_page is not None:
            self._active_classic_page.reset_parameters()

    def _on_classic_stages_toggled(self, expanded: bool) -> None:
        self.classic_stages_frame.setVisible(expanded)
        self.btn_classic_stages_toggle.setText(
            "Hide Intermediate Stages" if expanded else "Show Intermediate Stages"
        )

    def get_editor_tool_page(self, tool_id: str) -> BaseToolPage:
        """Return (lazily creating if needed) Editor's isolated Dashboard BaseToolPage for ``tool_id``."""
        page = self._editor_tool_pages.get(tool_id)
        if page is not None:
            return page
        page = create_tool_page(tool_id, self._op_image_state, parent=self._classic_page_container)
        stage_widgets = page.configure_for_editor(on_open_image=self.open_image_dialog)
        page.status_message.connect(self.status_message.emit)
        page.result_changed.connect(
            lambda has_res, tid=tool_id: self._on_classic_page_result_changed(tid, has_res)
        )
        # Host the authentic Parameters / Academic / Diagnostics tabs inside Editor's Right Inspector
        page.inspector_tabs.setParent(self.editor_inspector_stack)
        self.editor_inspector_stack.addWidget(page.inspector_tabs)

        # Host any operation-specific intermediate stages (Binary Input, DFT spectra, Histograms) on demand
        if stage_widgets:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            inner = QWidget()
            inner.setMinimumWidth(0)
            i_lay = QVBoxLayout(inner)
            i_lay.setContentsMargins(2, 2, 2, 2)
            i_lay.setSpacing(6)
            for sw in stage_widgets:
                sw.setMinimumWidth(0)
                sw.setMinimumHeight(185)
                i_lay.addWidget(sw)
            scroll.setWidget(inner)
            self.classic_stages_stack.addWidget(scroll)
            self._editor_stage_containers[tool_id] = scroll

        self._editor_tool_pages[tool_id] = page
        return page

    def _sync_op_image_state_from_doc(self, *, force: bool = False, suppress_auto_run: bool = False) -> None:
        """Sync Editor's isolated ImageState from EditorDocument's committed working buffer."""
        if not force and self._synced_doc_revision == self.document.revision:
            return
        self._synced_doc_revision = self.document.revision
        working = self.document.get_working_image()
        prev_active = self._active_classic_page._is_active_page if self._active_classic_page is not None else False
        if suppress_auto_run and self._active_classic_page is not None:
            self._active_classic_page._is_active_page = False
        try:
            if working is None:
                self._op_image_state.clear()
                return
            # Pass 3-ch BGR when 4-ch BGRA so all 33 Dashboard ops match Dashboard identically;
            # _compose_classic_output preserves the original alpha channel for same-size results.
            src_for_op = working[:, :, :3].copy() if (working.ndim == 3 and working.shape[2] == 4) else working.copy()
            self._op_image_state.set_image(
                src_for_op,
                file_path=self.document.source_path or "editor_document.png",
                source_kind="editor",
            )
        finally:
            if suppress_auto_run and self._active_classic_page is not None:
                self._active_classic_page._is_active_page = prev_active

    def _compose_classic_output(self, tool_id: str, raw_out: np.ndarray) -> tuple[np.ndarray, bool]:
        """Preserve BGRA alpha and apply selection mask compositing when Selected Region is active."""
        working = self.document.get_working_image()
        if working is None:
            return raw_out.copy(), False
        out = raw_out.copy()
        same_spatial = out.shape[:2] == working.shape[:2]
        # Preserve original BGRA alpha channel when spatial dimensions match
        if working.ndim == 3 and working.shape[2] == 4 and same_spatial:
            if out.ndim == 2:
                out = np.repeat(out[:, :, None], 3, axis=2)
            if out.ndim == 3 and out.shape[2] == 3:
                out = np.dstack([out, working[:, :, 3]])
        spec = get_editor_operation(tool_id)
        use_sel = bool(
            spec.supports_selection
            and same_spatial
            and self.document.selection.is_active
            and (self.classic_scope_sel_radio.isChecked() or self.scope_sel_radio.isChecked())
        )
        if use_sel:
            mask = build_selection_mask(self.document.selection, working.shape[0], working.shape[1])
            out = composite_with_mask(working, out, mask)
        return out, use_sel

    def _on_classic_scope_toggled(self) -> None:
        use_sel = self.classic_scope_sel_radio.isChecked()
        self.scope_sel_radio.blockSignals(True)
        self.scope_full_radio.blockSignals(True)
        self.scope_sel_radio.setChecked(use_sel)
        self.scope_full_radio.setChecked(not use_sel)
        self.scope_sel_radio.blockSignals(False)
        self.scope_full_radio.blockSignals(False)
        if self._active_rail_tool == "ops" and self._active_classic_page is not None:
            self._on_classic_page_result_changed(
                self._active_classic_page.tool_id,
                self._active_classic_page.has_result(),
            )

    def _on_classic_page_result_changed(self, tool_id: str, has_res: bool) -> None:
        if self._syncing_classic_preview:
            return
        if self._active_classic_page is None or self._active_classic_page.tool_id != tool_id:
            return
        if self._active_rail_tool != "ops":
            return
        spec = get_editor_operation(tool_id)
        if not has_res or spec.is_analysis_only:
            self.btn_classic_apply.setEnabled(False)
            self.btn_classic_cancel.setEnabled(self.document.has_preview())
            self._sync_status_strip()
            return
        raw_out = self._active_classic_page.get_result_image()
        if raw_out is None:
            self.btn_classic_apply.setEnabled(False)
            return
        self._syncing_classic_preview = True
        try:
            final_out, used_sel = self._compose_classic_output(tool_id, raw_out)
            scope_tag = "Selection" if used_sel else "Full"
            self.document.set_preview(final_out, label=f"{spec.title} ({scope_tag})")
            # Render the live preview directly onto the ONE central EditorCanvas
            self._refresh_canvas(reset_view=False)
            self.preview_banner.setVisible(True)
            self.preview_label.setText(f"Previewing: {self.document.preview_label} (uncommitted)")
            self.btn_classic_apply.setEnabled(self.document.has_image())
            self.btn_classic_cancel.setEnabled(self.document.has_preview())
            self._sync_status_strip()
        finally:
            self._syncing_classic_preview = False

    def apply_classic_operation(self) -> bool:
        """Commit the active embedded Dashboard operation output onto EditorDocument History."""
        if not self.document.has_image():
            return False
        page = self._active_classic_page
        if page is None:
            page = self.get_editor_tool_page(self._current_tool_id)
            self._active_classic_page = page
        spec = get_editor_operation(page.tool_id)
        if spec.is_analysis_only:
            return False
        self._sync_op_image_state_from_doc(force=False)
        if not page.has_result():
            if not page.run_operation(auto=False):
                return False
        raw_out = page.get_result_image()
        if raw_out is None:
            return False
        final_out, used_sel = self._compose_classic_output(page.tool_id, raw_out)
        scope_tag = "Selection" if used_sel else "Full"
        label = f"{spec.title} ({scope_tag})"
        self.document.commit_image(final_out, label=label)
        self._invalidate_dft_cache()
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Applied {label}.")
        return True

    def _build_center_area(self) -> QWidget:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(6)

        # Uncommitted Preview Confirmation Bar
        self.preview_banner = QFrame()
        self.preview_banner.setObjectName("WorkflowBar")
        p_layout = QHBoxLayout(self.preview_banner)
        p_layout.setContentsMargins(10, 6, 10, 6)
        p_layout.setSpacing(8)
        self.preview_label = QLabel("Previewing uncommitted change")
        self.preview_label.setStyleSheet("color: #93C5FD; font-weight: 600;")
        self.preview_label.setMinimumWidth(0)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        p_layout.addWidget(self.preview_label, stretch=1)

        self.btn_banner_cancel = QPushButton("Cancel")
        self.btn_banner_cancel.setProperty("variant", "compact")
        self.btn_banner_cancel.setIcon(make_icon("x", PALETTE["text_primary"], 13))
        self.btn_banner_cancel.setToolTip("Discard uncommitted preview (Escape)")
        self.btn_banner_cancel.clicked.connect(self.cancel_preview)
        p_layout.addWidget(self.btn_banner_cancel)

        self.btn_banner_apply = QPushButton("Apply Preview")
        self.btn_banner_apply.setProperty("variant", "primary")
        self.btn_banner_apply.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_banner_apply.clicked.connect(self.apply_preview)
        p_layout.addWidget(self.btn_banner_apply)
        self.preview_banner.hide()
        layout.addWidget(self.preview_banner)

        # Interactive Canvas
        self.canvas = EditorCanvas()
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.crop_rect_changed.connect(self._on_canvas_crop_changed)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.open_requested.connect(self.open_image_dialog)
        self.canvas.pixel_hovered.connect(self._on_canvas_pixel_hovered)
        layout.addWidget(self.canvas, stretch=1)

        # Compact Bottom Document Status Strip
        footer = QFrame()
        footer.setObjectName("CanvasToolbar")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(10, 5, 10, 5)
        f_layout.setSpacing(10)
        self.doc_info_label = QLabel("No document loaded")
        self.doc_info_label.setObjectName("MonoValue")
        self.doc_info_label.setMinimumWidth(0)
        self.doc_info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        f_layout.addWidget(self.doc_info_label, stretch=1)

        self.pixel_hover_label = QLabel("Pixel: —")
        self.pixel_hover_label.setObjectName("MonoValue")
        f_layout.addWidget(self.pixel_hover_label)

        self.processing_pill = QLabel("Ready")
        self.processing_pill.setObjectName("StatusPill")
        f_layout.addWidget(self.processing_pill)

        self.history_info_label = QLabel("History: 0 / 0")
        self.history_info_label.setObjectName("MutedText")
        f_layout.addWidget(self.history_info_label)
        layout.addWidget(footer)
        return center

    def _build_right_inspector(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("InspectorPanel")
        panel.setMinimumWidth(332)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        self.inspector_stack = QStackedWidget()
        self.inspector_stack.addWidget(self._build_inspector_empty_page())

        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName("InspectorTabs")
        self.inspector_tabs.tabBar().setExpanding(True)
        self.inspector_tabs.tabBar().setUsesScrollButtons(False)

        self.inspector_tabs.addTab(
            self._build_tool_properties_tab(),
            make_icon("crop", PALETTE["text_secondary"], 12),
            "Tool",
        )
        self.inspector_tabs.addTab(
            self._build_adjustments_tab(),
            make_icon("sliders", PALETTE["text_secondary"], 12),
            "Adjust",
        )
        self.inspector_tabs.addTab(
            self._build_history_tab(),
            make_icon("history", PALETTE["text_secondary"], 12),
            "History",
        )
        self.inspector_tabs.currentChanged.connect(self._on_inspector_tab_changed)

        self.inspector_stack.addWidget(self.inspector_tabs)
        self.classic_inspector_host = self._build_classic_inspector_host()
        self.inspector_stack.addWidget(self.classic_inspector_host)
        outer.addWidget(self.inspector_stack)
        return panel

    def _build_inspector_empty_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 12, 8, 12)
        lay.setSpacing(10)

        card = QFrame()
        card.setObjectName("MatrixCell")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(14, 14, 14, 14)
        c_lay.setSpacing(8)

        hdr = QLabel("GETTING STARTED")
        hdr.setObjectName("CategoryHeader")
        hdr.setStyleSheet("padding: 0px;")
        c_lay.addWidget(hdr)

        desc = QLabel(
            "Open an image to unlock contextual tools from the left sidebar:\n\n"
            "1. Canvas & Geometry — Pan, Selection, Crop, Rotate, Flip, Resize\n"
            "2. Adjustments — Live Light & Color tuning\n"
            "3. Effects — Dedicated Noise synthesis (4 models)\n"
            "4. Classic Processing — All 42 operations across 9 categories\n"
            "5. History — Step list, Undo, Redo & Export"
        )
        desc.setObjectName("MutedText")
        desc.setWordWrap(True)
        c_lay.addWidget(desc)

        self.btn_inspector_open = QPushButton("Open Image")
        self.btn_inspector_open.setProperty("variant", "primary")
        self.btn_inspector_open.setIcon(make_icon("upload", PALETTE["accent_primary_text"], 14))
        self.btn_inspector_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_inspector_open.clicked.connect(self.open_image_dialog)
        c_lay.addWidget(self.btn_inspector_open)

        lay.addWidget(card)
        lay.addStretch(1)
        return page

    @staticmethod
    def _wrap_tab_scroll(inner: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner.setMinimumWidth(0)
        scroll.setWidget(inner)
        return scroll

    def _build_tool_properties_tab(self) -> QScrollArea:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 8, 4, 12)
        layout.setSpacing(8)

        self.tool_props_stack = _AdaptiveStackedWidget()

        # ---- Stack 0: Move / Pan Overview ----
        pan_card = QFrame()
        pan_card.setObjectName("MatrixCell")
        pan_lay = QVBoxLayout(pan_card)
        pan_lay.setContentsMargins(10, 10, 10, 10)
        pan_lay.setSpacing(8)
        pan_hdr = QLabel("CANVAS & DOCUMENT")
        pan_hdr.setObjectName("CategoryHeader")
        pan_hdr.setStyleSheet("padding: 0px;")
        pan_lay.addWidget(pan_hdr)

        self.pan_doc_summary = QLabel("Drag on canvas to pan, scroll wheel to zoom.")
        self.pan_doc_summary.setObjectName("MutedText")
        self.pan_doc_summary.setWordWrap(True)
        pan_lay.addWidget(self.pan_doc_summary)

        q_grid = QGridLayout()
        q_grid.setSpacing(6)
        self.btn_quick_crop = QPushButton("Crop (C)")
        self.btn_quick_rotate = QPushButton("Rotate (R)")
        self.btn_quick_adjust = QPushButton("Adjust (A)")
        self.btn_quick_noise = QPushButton("Noise (N)")
        self.btn_quick_ops = QPushButton("Classic Processing (P)")
        for b, target in (
            (self.btn_quick_crop, "crop"),
            (self.btn_quick_rotate, "rotate"),
            (self.btn_quick_adjust, "adjust"),
            (self.btn_quick_noise, "noise"),
            (self.btn_quick_ops, "ops"),
        ):
            b.setProperty("variant", "compact")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _chk=False, t=target: self._on_left_tool_selected(t))
        q_grid.addWidget(self.btn_quick_crop, 0, 0)
        q_grid.addWidget(self.btn_quick_rotate, 0, 1)
        q_grid.addWidget(self.btn_quick_adjust, 1, 0)
        q_grid.addWidget(self.btn_quick_noise, 1, 1)
        q_grid.addWidget(self.btn_quick_ops, 2, 0, 1, 2)
        pan_lay.addLayout(q_grid)
        pan_lay.addStretch(1)
        self.tool_props_stack.addWidget(pan_card)

        # ---- Stack 1: Crop Properties ----
        crop_card = QFrame()
        crop_card.setObjectName("MatrixCell")
        c_lay = QVBoxLayout(crop_card)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(8)
        c_hdr = QLabel("CROP FRAME")
        c_hdr.setObjectName("CategoryHeader")
        c_hdr.setStyleSheet("padding: 0px;")
        c_lay.addWidget(c_hdr)

        c_lay.addWidget(QLabel("Aspect Ratio:"))
        self.crop_aspect_combo = QComboBox()
        self.crop_aspect_combo.setMinimumWidth(0)
        self.crop_aspect_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.crop_aspect_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for text, preset in (
            ("Freeform", "free"),
            ("1 : 1 Square", "1:1"),
            ("4 : 3 Standard", "4:3"),
            ("16 : 9 Widescreen", "16:9"),
            ("Original Image Ratio", "original"),
        ):
            self.crop_aspect_combo.addItem(text, preset)
        self.crop_aspect_combo.setToolTip("Constrain crop handles to a fixed aspect ratio or freeform box.")
        self.crop_aspect_combo.currentIndexChanged.connect(self._on_crop_aspect_changed)
        c_lay.addWidget(self.crop_aspect_combo)

        crop_grid = QGridLayout()
        crop_grid.setSpacing(6)
        crop_grid.addWidget(QLabel("X (px)"), 0, 0)
        crop_grid.addWidget(QLabel("Y (px)"), 0, 1)
        crop_grid.addWidget(QLabel("Width (px)"), 2, 0)
        crop_grid.addWidget(QLabel("Height (px)"), 2, 1)
        self.crop_x_spin = QSpinBox()
        self.crop_y_spin = QSpinBox()
        self.crop_w_spin = QSpinBox()
        self.crop_h_spin = QSpinBox()
        for sp in (self.crop_x_spin, self.crop_y_spin, self.crop_w_spin, self.crop_h_spin):
            sp.setRange(0, 16384)
            sp.setMinimumWidth(0)
            sp.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            sp.valueChanged.connect(self._on_crop_spin_edited)
        self.crop_w_spin.setMinimum(1)
        self.crop_h_spin.setMinimum(1)
        crop_grid.addWidget(self.crop_x_spin, 1, 0)
        crop_grid.addWidget(self.crop_y_spin, 1, 1)
        crop_grid.addWidget(self.crop_w_spin, 3, 0)
        crop_grid.addWidget(self.crop_h_spin, 3, 1)
        c_lay.addLayout(crop_grid)

        self.crop_output_label = QLabel("Output: —")
        self.crop_output_label.setObjectName("MonoValue")
        c_lay.addWidget(self.crop_output_label)

        crop_util_row = QHBoxLayout()
        crop_util_row.setSpacing(6)
        self.btn_reset_crop = QPushButton("Reset Crop")
        self.btn_reset_crop.setProperty("variant", "compact")
        self.btn_reset_crop.clicked.connect(self.canvas.reset_crop_rect)
        self.btn_cancel_crop = QPushButton("Cancel Crop")
        self.btn_cancel_crop.setProperty("variant", "compact")
        self.btn_cancel_crop.clicked.connect(self.cancel_crop)
        for b in (self.btn_reset_crop, self.btn_cancel_crop):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            crop_util_row.addWidget(b, stretch=1)
        c_lay.addLayout(crop_util_row)

        self.btn_apply_crop = QPushButton("Apply Crop")
        self.btn_apply_crop.setProperty("variant", "primary")
        self.btn_apply_crop.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_apply_crop.clicked.connect(self.apply_crop)
        c_lay.addWidget(self.btn_apply_crop)
        c_lay.addStretch(1)
        self.tool_props_stack.addWidget(crop_card)

        # ---- Stack 2: Rotate Properties ----
        rot_card = QFrame()
        rot_card.setObjectName("MatrixCell")
        r_lay = QVBoxLayout(rot_card)
        r_lay.setContentsMargins(10, 10, 10, 10)
        r_lay.setSpacing(8)
        r_hdr = QLabel("ROTATE")
        r_hdr.setObjectName("CategoryHeader")
        r_hdr.setStyleSheet("padding: 0px;")
        r_lay.addWidget(r_hdr)

        quick_rot = QHBoxLayout()
        quick_rot.setSpacing(5)
        self.btn_rot_ccw = QPushButton("90° CCW")
        self.btn_rot_ccw.clicked.connect(lambda: self._apply_quick_transform("rot_ccw"))
        self.btn_rot_cw = QPushButton("90° CW")
        self.btn_rot_cw.clicked.connect(lambda: self._apply_quick_transform("rot_cw"))
        self.btn_rot_180 = QPushButton("180°")
        self.btn_rot_180.clicked.connect(lambda: self._apply_quick_transform("rot_180"))
        for b in (self.btn_rot_ccw, self.btn_rot_cw, self.btn_rot_180):
            b.setProperty("variant", "compact")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            quick_rot.addWidget(b, stretch=1)
        r_lay.addLayout(quick_rot)

        rot_row = QHBoxLayout()
        rot_row.setSpacing(5)
        rot_row.addWidget(QLabel("Free Angle:"))
        self.free_angle_spin = QDoubleSpinBox()
        self.free_angle_spin.setRange(-180.0, 180.0)
        self.free_angle_spin.setSingleStep(1.0)
        self.free_angle_spin.setDecimals(1)
        self.free_angle_spin.setValue(0.0)
        self.free_angle_spin.setSuffix("°")
        self.free_angle_spin.setMinimumWidth(0)
        self.free_angle_spin.setFixedWidth(84)
        self.free_angle_spin.setToolTip("Counterclockwise rotation angle [-180°..+180°].")
        self.free_angle_spin.valueChanged.connect(self._on_free_angle_spin)
        rot_row.addWidget(self.free_angle_spin)

        self.btn_reset_rotate_param = QPushButton()
        self.btn_reset_rotate_param.setProperty("variant", "icon_reset")
        self.btn_reset_rotate_param.setFixedSize(22, 22)
        self.btn_reset_rotate_param.setIcon(make_icon("reset", PALETTE["text_secondary"], 12))
        self.btn_reset_rotate_param.setToolTip("Reset Free Angle to 0.0°")
        self.btn_reset_rotate_param.clicked.connect(self._reset_free_rotate)
        rot_row.addWidget(self.btn_reset_rotate_param)
        rot_row.addStretch(1)
        r_lay.addLayout(rot_row)

        self.free_angle_slider = QSlider(Qt.Orientation.Horizontal)
        self.free_angle_slider.setRange(-180, 180)
        self.free_angle_slider.setValue(0)
        self.free_angle_slider.valueChanged.connect(self._on_free_angle_slider)
        r_lay.addWidget(self.free_angle_slider)

        self.expand_rotate_chk = QCheckBox("Expand Canvas to Fit Corners")
        self.expand_rotate_chk.setChecked(True)
        r_lay.addWidget(self.expand_rotate_chk)

        rot_btns = QHBoxLayout()
        rot_btns.setSpacing(5)
        self.btn_preview_rotate = QPushButton("Preview")
        self.btn_preview_rotate.setProperty("variant", "compact")
        self.btn_preview_rotate.clicked.connect(self._preview_free_rotate)
        self.btn_cancel_rotate = QPushButton("Cancel")
        self.btn_cancel_rotate.setProperty("variant", "compact")
        self.btn_cancel_rotate.clicked.connect(self._reset_free_rotate)
        self.btn_apply_rotate = QPushButton("Apply")
        self.btn_apply_rotate.setProperty("variant", "primary")
        self.btn_apply_rotate.clicked.connect(self._apply_free_rotate)
        for b in (self.btn_preview_rotate, self.btn_cancel_rotate, self.btn_apply_rotate):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            rot_btns.addWidget(b, stretch=1)
        r_lay.addLayout(rot_btns)
        r_lay.addStretch(1)
        self.tool_props_stack.addWidget(rot_card)

        # ---- Stack 3: Flip Properties ----
        flip_card = QFrame()
        flip_card.setObjectName("MatrixCell")
        f_lay = QVBoxLayout(flip_card)
        f_lay.setContentsMargins(10, 10, 10, 10)
        f_lay.setSpacing(8)
        f_hdr = QLabel("FLIP & MIRROR")
        f_hdr.setObjectName("CategoryHeader")
        f_hdr.setStyleSheet("padding: 0px;")
        f_lay.addWidget(f_hdr)

        self.btn_flip_h = QPushButton("  Flip Horizontal (Left ↔ Right)")
        self.btn_flip_h.setProperty("variant", "compact")
        self.btn_flip_h.setIcon(make_icon("flip_h", PALETTE["text_primary"], 14))
        self.btn_flip_h.clicked.connect(lambda: self._apply_quick_transform("flip_h"))
        f_lay.addWidget(self.btn_flip_h)

        self.btn_flip_v = QPushButton("  Flip Vertical (Top ↕ Bottom)")
        self.btn_flip_v.setProperty("variant", "compact")
        self.btn_flip_v.setIcon(make_icon("flip_v", PALETTE["text_primary"], 14))
        self.btn_flip_v.clicked.connect(lambda: self._apply_quick_transform("flip_v"))
        f_lay.addWidget(self.btn_flip_v)

        self.btn_flip_both = QPushButton("  Flip Both Axes (180°)")
        self.btn_flip_both.setProperty("variant", "compact")
        self.btn_flip_both.setIcon(make_icon("rotate_cw", PALETTE["text_primary"], 14))
        self.btn_flip_both.clicked.connect(lambda: self._apply_quick_transform("flip_both"))
        f_lay.addWidget(self.btn_flip_both)

        flip_note = QLabel(
            "Flip is the canonical Editor tool for the academic Flipping operation "
            "(cv2.flip codes 1, 0, and -1). Each action commits one step to History."
        )
        flip_note.setObjectName("MutedText")
        flip_note.setWordWrap(True)
        f_lay.addWidget(flip_note)
        f_lay.addStretch(1)
        self.tool_props_stack.addWidget(flip_card)

        # ---- Stack 4: Resize Properties ----
        res_card = QFrame()
        res_card.setObjectName("MatrixCell")
        rs_lay = QVBoxLayout(res_card)
        rs_lay.setContentsMargins(10, 10, 10, 10)
        rs_lay.setSpacing(8)
        rs_hdr = QLabel("RESIZE IMAGE")
        rs_hdr.setObjectName("CategoryHeader")
        rs_hdr.setStyleSheet("padding: 0px;")
        rs_lay.addWidget(rs_hdr)

        res_grid = QGridLayout()
        res_grid.setSpacing(6)
        res_grid.addWidget(QLabel("Width (px)"), 0, 0)
        res_grid.addWidget(QLabel("Height (px)"), 0, 1)
        self.resize_w_spin = QSpinBox()
        self.resize_w_spin.setRange(1, 16384)
        self.resize_w_spin.setMinimumWidth(0)
        self.resize_w_spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.resize_w_spin.valueChanged.connect(self._on_resize_w_changed)
        self.resize_h_spin = QSpinBox()
        self.resize_h_spin.setRange(1, 16384)
        self.resize_h_spin.setMinimumWidth(0)
        self.resize_h_spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.resize_h_spin.valueChanged.connect(self._on_resize_h_changed)
        res_grid.addWidget(self.resize_w_spin, 1, 0)
        res_grid.addWidget(self.resize_h_spin, 1, 1)
        rs_lay.addLayout(res_grid)

        self.resize_lock_chk = QCheckBox("Maintain Aspect Ratio")
        self.resize_lock_chk.setChecked(True)
        rs_lay.addWidget(self.resize_lock_chk)

        rs_lay.addWidget(QLabel("Interpolation:"))
        self.resize_interp_combo = QComboBox()
        self.resize_interp_combo.setMinimumWidth(0)
        self.resize_interp_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.resize_interp_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for label, key in (
            ("Bilinear (Smooth)", "linear"),
            ("Bicubic (Sharp)", "cubic"),
            ("Area (Best Downscale)", "area"),
            ("Nearest Neighbor (Crisp Pixels)", "nearest"),
        ):
            self.resize_interp_combo.addItem(label, key)
        rs_lay.addWidget(self.resize_interp_combo)

        res_btns = QHBoxLayout()
        res_btns.setSpacing(6)
        self.btn_reset_resize = QPushButton("Reset Size")
        self.btn_reset_resize.setProperty("variant", "compact")
        self.btn_reset_resize.clicked.connect(self._sync_resize_spinboxes_from_doc)
        self.btn_apply_resize = QPushButton("Apply Resize")
        self.btn_apply_resize.setProperty("variant", "primary")
        self.btn_apply_resize.clicked.connect(self.apply_resize)
        for b in (self.btn_reset_resize, self.btn_apply_resize):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            res_btns.addWidget(b, stretch=1)
        rs_lay.addLayout(res_btns)
        rs_lay.addStretch(1)
        self.tool_props_stack.addWidget(res_card)

        # ---- Stack 5: Selection Mask Properties ----
        sel_card = QFrame()
        sel_card.setObjectName("MatrixCell")
        s_lay = QVBoxLayout(sel_card)
        s_lay.setContentsMargins(10, 10, 10, 10)
        s_lay.setSpacing(8)
        s_hdr = QLabel("SELECTION MASK")
        s_hdr.setObjectName("CategoryHeader")
        s_hdr.setStyleSheet("padding: 0px;")
        s_lay.addWidget(s_hdr)

        shape_row = QHBoxLayout()
        shape_row.setSpacing(6)
        self.sel_rect_btn = QPushButton("Rectangle")
        self.sel_rect_btn.setProperty("variant", "segment")
        self.sel_rect_btn.setIcon(make_icon("select_rect", PALETTE["text_primary"], 13))
        self.sel_rect_btn.setCheckable(True)
        self.sel_rect_btn.setChecked(True)
        self.sel_rect_btn.clicked.connect(lambda: self._set_selection_shape("rect"))

        self.sel_ellipse_btn = QPushButton("Ellipse")
        self.sel_ellipse_btn.setProperty("variant", "segment")
        self.sel_ellipse_btn.setIcon(make_icon("select_ellipse", PALETTE["text_primary"], 13))
        self.sel_ellipse_btn.setCheckable(True)
        self.sel_ellipse_btn.clicked.connect(lambda: self._set_selection_shape("ellipse"))

        self.sel_shape_group = QButtonGroup(self)
        self.sel_shape_group.setExclusive(True)
        self.sel_shape_group.addButton(self.sel_rect_btn, 0)
        self.sel_shape_group.addButton(self.sel_ellipse_btn, 1)
        for b in (self.sel_rect_btn, self.sel_ellipse_btn):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            shape_row.addWidget(b, stretch=1)
        s_lay.addLayout(shape_row)

        feather_row = QHBoxLayout()
        feather_row.setSpacing(5)
        feather_row.addWidget(QLabel("Feather Edge:"))
        self.sel_feather_spin = QSpinBox()
        self.sel_feather_spin.setRange(0, 40)
        self.sel_feather_spin.setSuffix(" px")
        self.sel_feather_spin.setValue(0)
        self.sel_feather_spin.setMinimumWidth(0)
        self.sel_feather_spin.setFixedWidth(80)
        self.sel_feather_spin.setToolTip("Soften mask boundary over [0..40] px radius.")
        self.sel_feather_spin.valueChanged.connect(self._on_feather_changed)
        feather_row.addWidget(self.sel_feather_spin)
        feather_row.addStretch(1)
        s_lay.addLayout(feather_row)

        sel_act = QHBoxLayout()
        sel_act.setSpacing(6)
        self.btn_invert_sel = QPushButton("Invert Mask")
        self.btn_invert_sel.setProperty("variant", "compact")
        self.btn_invert_sel.clicked.connect(self.invert_selection)
        self.btn_clear_sel = QPushButton("Clear Mask")
        self.btn_clear_sel.setProperty("variant", "compact")
        self.btn_clear_sel.clicked.connect(self.clear_selection)
        for b in (self.btn_invert_sel, self.btn_clear_sel):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            sel_act.addWidget(b, stretch=1)
        s_lay.addLayout(sel_act)

        self.sel_info_label = QLabel("Drag on canvas to create a selection.")
        self.sel_info_label.setObjectName("MonoValue")
        self.sel_info_label.setWordWrap(True)
        s_lay.addWidget(self.sel_info_label)

        self.btn_use_sel_ops = QPushButton("Process Selection with Classic Operation →")
        self.btn_use_sel_ops.setProperty("variant", "compact")
        self.btn_use_sel_ops.clicked.connect(self._jump_to_selection_ops)
        s_lay.addWidget(self.btn_use_sel_ops)
        s_lay.addStretch(1)
        self.tool_props_stack.addWidget(sel_card)

        # ---- Stack 6: Dedicated Noise Synthesis Tool ----
        self.tool_props_stack.addWidget(self._build_noise_tool_page())

        # ---- Stack 7: Selected Classic Processing Operation (chosen from LEFT sidebar) ----
        self.tool_props_stack.addWidget(self._build_operation_tool_page())

        layout.addWidget(self.tool_props_stack)
        layout.addStretch(1)
        self.tool_tab_scroll = self._wrap_tab_scroll(container)
        return self.tool_tab_scroll

    def _build_noise_tool_page(self) -> QFrame:
        card = QFrame()
        card.setObjectName("MatrixCell")
        card.setMinimumWidth(0)
        n_lay = QVBoxLayout(card)
        n_lay.setContentsMargins(9, 8, 9, 8)
        n_lay.setSpacing(6)

        # ---- 1. Header ----
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        hdr = QLabel("NOISE SYNTHESIS")
        hdr.setObjectName("CategoryHeader")
        hdr.setStyleSheet("padding: 0px;")
        top_row.addWidget(hdr)
        top_row.addStretch(1)

        self.noise_model_badge = QLabel("Gaussian")
        self.noise_model_badge.setObjectName("ActiveBadge")
        self.noise_model_badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.noise_model_badge)
        n_lay.addLayout(top_row)

        # ---- 2. Model Selector & Clean Formula Card ----
        model_card = QFrame()
        model_card.setObjectName("InspectorSubCard")
        model_card.setMinimumWidth(0)
        mc_lay = QVBoxLayout(model_card)
        mc_lay.setContentsMargins(8, 6, 8, 6)
        mc_lay.setSpacing(5)

        m_row = QHBoxLayout()
        m_row.setSpacing(8)
        m_lbl = QLabel("MODEL")
        m_lbl.setObjectName("CategoryHeader")
        m_lbl.setStyleSheet("padding: 0px;")
        m_row.addWidget(m_lbl)

        self.noise_type_combo = QComboBox()
        self.noise_type_combo.setMinimumWidth(0)
        self.noise_type_combo.setAccessibleName("Noise Model")
        self.noise_type_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.noise_type_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for nt in NOISE_TYPES:
            self.noise_type_combo.addItem(NOISE_MODEL_SPECS[nt]["title"].replace(" Noise", ""), nt)
        self.noise_type_combo.currentIndexChanged.connect(self._on_noise_type_changed)
        m_row.addWidget(self.noise_type_combo, stretch=1)
        mc_lay.addLayout(m_row)

        formula_box = QFrame()
        formula_box.setObjectName("FormulaBox")
        formula_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        fb_lay = QVBoxLayout(formula_box)
        fb_lay.setContentsMargins(8, 5, 8, 5)
        fb_lay.setSpacing(2)

        self.noise_formula_label = QLabel("")
        self.noise_formula_label.setObjectName("MonoValue")
        self.noise_formula_label.setWordWrap(True)
        self.noise_formula_label.setMinimumWidth(0)
        self.noise_formula_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        fb_lay.addWidget(self.noise_formula_label)

        self.noise_units_label = QLabel("")
        self.noise_units_label.setObjectName("MutedText")
        self.noise_units_label.setWordWrap(True)
        self.noise_units_label.setMinimumWidth(0)
        self.noise_units_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.noise_units_label.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']};")
        fb_lay.addWidget(self.noise_units_label)
        mc_lay.addWidget(formula_box)
        n_lay.addWidget(model_card)

        # ---- 3. Model Parameters Card ----
        params_card = QFrame()
        params_card.setObjectName("InspectorSubCard")
        params_card.setMinimumWidth(0)
        pc_lay = QVBoxLayout(params_card)
        pc_lay.setContentsMargins(8, 6, 8, 6)
        pc_lay.setSpacing(5)

        p_hdr = QLabel("PARAMETERS")
        p_hdr.setObjectName("CategoryHeader")
        p_hdr.setStyleSheet("padding: 0px;")
        pc_lay.addWidget(p_hdr)

        def _mk_slider_spin(
            label_text: str,
            s_min: int,
            s_max: int,
            s_val: int,
            scale: float,
            decimals: int,
            step: float,
            tooltip: str,
        ) -> tuple[QWidget, QSlider, QDoubleSpinBox]:
            wrap = QWidget()
            wl = QVBoxLayout(wrap)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.setSpacing(4)

            row = QHBoxLayout()
            row.setSpacing(8)
            lbl_col = QVBoxLayout()
            lbl_col.setSpacing(0)
            lbl = QLabel(label_text)
            lbl.setStyleSheet("font-weight: 600;")
            lbl.setToolTip(tooltip)
            range_lbl = QLabel(f"[{s_min / scale:.{decimals}f} .. {s_max / scale:.{decimals}f}]")
            range_lbl.setObjectName("MutedText")
            range_lbl.setStyleSheet(f"font-size: 10.5px; color: {PALETTE['text_muted']};")
            lbl_col.addWidget(lbl)
            lbl_col.addWidget(range_lbl)
            row.addLayout(lbl_col, stretch=1)

            spin = QDoubleSpinBox()
            spin.setRange(s_min / scale, s_max / scale)
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setValue(s_val / scale)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setMinimumWidth(0)
            spin.setFixedWidth(84)
            spin.setToolTip(tooltip)
            spin.setAccessibleName(label_text)
            row.addWidget(spin, alignment=Qt.AlignmentFlag.AlignVCenter)
            wl.addLayout(row)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimumWidth(36)
            slider.setRange(s_min, s_max)
            slider.setValue(s_val)
            slider.setToolTip(tooltip)
            slider.setAccessibleName(f"{label_text} Slider")
            wl.addWidget(slider)

            slider.valueChanged.connect(
                lambda v, sp=spin, sc=scale: self._on_noise_slider_sync(sp, v / sc)
            )
            spin.valueChanged.connect(
                lambda v, sl=slider, sc=scale: self._on_noise_spin_sync(sl, int(round(v * sc)))
            )
            return wrap, slider, spin

        self.noise_params_stack = _AdaptiveStackedWidget()

        # Page 0: Gaussian Noise (Mean mu, Std Dev sigma)
        p_gauss = QWidget()
        pg_lay = QVBoxLayout(p_gauss)
        pg_lay.setContentsMargins(0, 0, 0, 0)
        pg_lay.setSpacing(10)
        w_gm, self.noise_gauss_mean_slider, self.noise_gauss_mean_spin = _mk_slider_spin(
            "Mean (mu)", -100, 100, 0, 1.0, 1, 1.0,
            "Gaussian mean shift mu in intensity units [-100..+100].",
        )
        w_gs, self.noise_gauss_sigma_slider, self.noise_gauss_sigma_spin = _mk_slider_spin(
            "Std Dev (sigma)", 0, 1280, 200, 10.0, 1, 1.0,
            "Gaussian noise standard deviation sigma >= 0 [0.0..128.0].",
        )
        pg_lay.addWidget(w_gm)
        pg_lay.addWidget(w_gs)
        self.noise_params_stack.addWidget(p_gauss)

        # Page 1: Salt & Pepper Noise (Density, Salt Ratio)
        p_sp = QWidget()
        psp_lay = QVBoxLayout(p_sp)
        psp_lay.setContentsMargins(0, 0, 0, 0)
        psp_lay.setSpacing(10)
        w_spd, self.noise_sp_density_slider, self.noise_sp_density_spin = _mk_slider_spin(
            "Noise Density", 0, 100, 5, 100.0, 2, 0.01,
            "Total fraction of pixels replaced with salt or pepper impulses [0.00..1.00].",
        )
        w_spr, self.noise_sp_ratio_slider, self.noise_sp_ratio_spin = _mk_slider_spin(
            "Salt Ratio", 0, 100, 50, 100.0, 2, 0.01,
            "Proportion of selected pixels set to salt (white); remainder become pepper (black).",
        )
        psp_lay.addWidget(w_spd)
        psp_lay.addWidget(w_spr)
        self.noise_params_stack.addWidget(p_sp)

        # Page 2: Uniform Noise (Min a, Max b with a <= b)
        p_uni = QWidget()
        pu_lay = QVBoxLayout(p_uni)
        pu_lay.setContentsMargins(0, 0, 0, 0)
        pu_lay.setSpacing(10)
        w_ul, self.noise_uni_low_slider, self.noise_uni_low_spin = _mk_slider_spin(
            "Min Amplitude (a)", -255, 255, -25, 1.0, 1, 1.0,
            "Lower uniform noise bound a (must satisfy a <= b).",
        )
        w_uh, self.noise_uni_high_slider, self.noise_uni_high_spin = _mk_slider_spin(
            "Max Amplitude (b)", -255, 255, 25, 1.0, 1, 1.0,
            "Upper uniform noise bound b (must satisfy a <= b).",
        )
        self.noise_uni_low_spin.valueChanged.connect(self._enforce_uniform_low_le_high)
        self.noise_uni_high_spin.valueChanged.connect(self._enforce_uniform_high_ge_low)
        pu_lay.addWidget(w_ul)
        pu_lay.addWidget(w_uh)
        self.noise_params_stack.addWidget(p_uni)

        # Page 3: Speckle Noise (Multiplicative sigma)
        p_spk = QWidget()
        pspk_lay = QVBoxLayout(p_spk)
        pspk_lay.setContentsMargins(0, 0, 0, 0)
        pspk_lay.setSpacing(10)
        w_ss, self.noise_speckle_sigma_slider, self.noise_speckle_sigma_spin = _mk_slider_spin(
            "Std Dev (sigma)", 0, 200, 20, 100.0, 2, 0.05,
            "Dimensionless multiplicative Gaussian standard deviation sigma [0.00..2.00].",
        )
        pspk_lay.addWidget(w_ss)
        self.noise_params_stack.addWidget(p_spk)

        pc_lay.addWidget(self.noise_params_stack)
        n_lay.addWidget(params_card)

        # ---- 4. Unified Random Sampling & Seed Card ----
        seed_card = QFrame()
        seed_card.setObjectName("InspectorSubCard")
        seed_card.setMinimumWidth(0)
        sc_lay = QVBoxLayout(seed_card)
        sc_lay.setContentsMargins(8, 6, 8, 6)
        sc_lay.setSpacing(5)

        seed_top = QHBoxLayout()
        seed_top.setSpacing(6)
        s_hdr = QLabel("RANDOM SAMPLING")
        s_hdr.setObjectName("CategoryHeader")
        s_hdr.setStyleSheet("padding: 0px;")
        seed_top.addWidget(s_hdr)
        seed_top.addStretch(1)
        self.noise_fixed_seed_chk = QCheckBox("Lock Seed")
        self.noise_fixed_seed_chk.setToolTip("Lock explicit RNG seed for reproducible noise sampling.")
        self.noise_fixed_seed_chk.toggled.connect(self._on_noise_fixed_seed_toggled)
        seed_top.addWidget(self.noise_fixed_seed_chk)
        sc_lay.addLayout(seed_top)

        seed_ctrl = QHBoxLayout()
        seed_ctrl.setSpacing(6)
        self.noise_seed_spin = QSpinBox()
        self.noise_seed_spin.setRange(0, 2_147_483_646)
        self.noise_seed_spin.setValue(self._noise_preview_seed)
        self.noise_seed_spin.setEnabled(False)
        self.noise_seed_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.noise_seed_spin.setMinimumWidth(0)
        self.noise_seed_spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.noise_seed_spin.setToolTip("Active seed value passed to numpy.random.default_rng.")
        self.noise_seed_spin.setAccessibleName("Noise RNG Seed")
        self.noise_seed_spin.valueChanged.connect(self._on_noise_seed_edited)
        seed_ctrl.addWidget(self.noise_seed_spin, stretch=3)

        self.btn_noise_resample = QPushButton("New Sample")
        self.btn_noise_resample.setProperty("variant", "compact")
        self.btn_noise_resample.setIcon(make_icon("noise", PALETTE["text_primary"], 13))
        self.btn_noise_resample.setMinimumWidth(0)
        self.btn_noise_resample.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.btn_noise_resample.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_noise_resample.setToolTip("Generate a fresh random noise sample while keeping parameters.")
        self.btn_noise_resample.clicked.connect(self.resample_noise)
        seed_ctrl.addWidget(self.btn_noise_resample, stretch=2)
        sc_lay.addLayout(seed_ctrl)
        n_lay.addWidget(seed_card)

        # ---- 5. Live Preview & Processing Scope Card ----
        scope_card = QFrame()
        scope_card.setObjectName("InspectorSubCard")
        scope_card.setMinimumWidth(0)
        scp_lay = QVBoxLayout(scope_card)
        scp_lay.setContentsMargins(8, 5, 8, 5)
        scp_lay.setSpacing(4)

        self.noise_live_preview_chk = QCheckBox("Live Preview")
        self.noise_live_preview_chk.setChecked(True)
        self.noise_live_preview_chk.toggled.connect(self._on_noise_live_toggled)
        scp_lay.addWidget(self.noise_live_preview_chk)

        self.noise_scope_label = QLabel("Scope: Entire Image (alpha preserved)")
        self.noise_scope_label.setObjectName("MutedText")
        self.noise_scope_label.setWordWrap(True)
        self.noise_scope_label.setMinimumWidth(0)
        self.noise_scope_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        scp_lay.addWidget(self.noise_scope_label)
        n_lay.addWidget(scope_card)

        # ---- 6. Action Controls ----
        act_grid = QGridLayout()
        act_grid.setSpacing(6)
        self.btn_noise_preview = QPushButton("Preview")
        self.btn_noise_preview.setProperty("variant", "compact")
        self.btn_noise_preview.setIcon(make_icon("play", PALETTE["text_primary"], 13))
        self.btn_noise_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_noise_preview.clicked.connect(lambda: self.preview_noise())

        self.btn_noise_apply = QPushButton("Apply Noise")
        self.btn_noise_apply.setProperty("variant", "primary")
        self.btn_noise_apply.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_noise_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_noise_apply.clicked.connect(self.apply_noise)

        self.btn_noise_cancel = QPushButton("Cancel Preview")
        self.btn_noise_cancel.setProperty("variant", "compact")
        self.btn_noise_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_noise_cancel.clicked.connect(self.cancel_noise_preview)

        self.btn_noise_reset = QPushButton("Reset Defaults")
        self.btn_noise_reset.setProperty("variant", "compact")
        self.btn_noise_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_noise_reset.clicked.connect(self.reset_noise_controls)

        for b in (
            self.btn_noise_preview,
            self.btn_noise_apply,
            self.btn_noise_cancel,
            self.btn_noise_reset,
        ):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        act_grid.addWidget(self.btn_noise_preview, 0, 0)
        act_grid.addWidget(self.btn_noise_apply, 0, 1)
        act_grid.addWidget(self.btn_noise_cancel, 1, 0)
        act_grid.addWidget(self.btn_noise_reset, 1, 1)
        n_lay.addLayout(act_grid)
        n_lay.addStretch(1)
        return card

    def _build_adjustments_tab(self) -> QScrollArea:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 8, 4, 12)
        layout.setSpacing(8)

        # Header + Active Count Badge
        top_row = QHBoxLayout()
        hdr = QLabel("ADJUSTMENTS")
        hdr.setObjectName("CategoryHeader")
        hdr.setStyleSheet("padding: 0px;")
        top_row.addWidget(hdr)
        top_row.addStretch(1)
        self.adj_active_badge = QLabel("Neutral")
        self.adj_active_badge.setObjectName("StatusPill")
        top_row.addWidget(self.adj_active_badge)
        layout.addLayout(top_row)

        def _add_adj_group(
            group_title: str,
            specs: tuple[tuple[str, str, int, int, int, float, bool, str, str], ...],
            reset_fn,
        ) -> tuple[QFrame, QPushButton]:
            card = QFrame()
            card.setObjectName("MatrixCell")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(6)

            g_hdr_row = QHBoxLayout()
            g_hdr = QLabel(group_title)
            g_hdr.setObjectName("CategoryHeader")
            g_hdr.setStyleSheet("padding: 0px;")
            g_hdr_row.addWidget(g_hdr)
            g_hdr_row.addStretch(1)
            btn_g_reset = QPushButton(f"Reset {group_title.title()}")
            btn_g_reset.setProperty("variant", "compact")
            btn_g_reset.clicked.connect(reset_fn)
            g_hdr_row.addWidget(btn_g_reset)
            c_lay.addLayout(g_hdr_row)

            for key, label, smin, smax, sdef, scale, is_float, unit, tip in specs:
                row = QHBoxLayout()
                row.setSpacing(4)
                lbl = QLabel(label)
                lbl.setFixedWidth(64)
                lbl.setToolTip(tip)

                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setMinimumWidth(36)
                slider.setRange(smin, smax)
                slider.setValue(sdef)
                slider.setToolTip(tip)

                if is_float:
                    spin: Any = QDoubleSpinBox()
                    spin.setRange(smin / scale, smax / scale)
                    spin.setSingleStep(0.1)
                    spin.setDecimals(2)
                    spin.setValue(sdef / scale)
                    if unit:
                        spin.setSuffix(unit)
                    spin.setMinimumWidth(0)
                    spin.setFixedWidth(74)
                    slider.valueChanged.connect(
                        lambda val, sp=spin, sc=scale: self._sync_adj_slider_to_spin(sp, val / sc)
                    )
                    spin.valueChanged.connect(
                        lambda val, sl=slider, sc=scale: self._sync_adj_spin_to_slider(sl, int(round(val * sc)))
                    )
                else:
                    spin = QSpinBox()
                    spin.setRange(smin, smax)
                    spin.setValue(sdef)
                    if unit:
                        spin.setSuffix(unit)
                    spin.setMinimumWidth(0)
                    spin.setFixedWidth(74)
                    slider.valueChanged.connect(
                        lambda val, sp=spin: self._sync_adj_slider_to_spin(sp, val)
                    )
                    spin.valueChanged.connect(
                        lambda val, sl=slider: self._sync_adj_spin_to_slider(sl, val)
                    )
                spin.setToolTip(tip)

                rbtn = QPushButton()
                rbtn.setProperty("variant", "icon_reset")
                rbtn.setFixedSize(20, 20)
                rbtn.setIcon(make_icon("reset", PALETTE["text_secondary"], 11))
                rbtn.setToolTip(f"Reset {label} to default ({sdef / scale if is_float else sdef}{unit})")
                rbtn.setEnabled(False)
                rbtn.clicked.connect(lambda _c=False, k=key: self.reset_single_adjustment(k))

                row.addWidget(lbl)
                row.addWidget(slider, stretch=1)
                row.addWidget(spin)
                row.addWidget(rbtn)
                c_lay.addLayout(row)

                self._adj_controls[key] = (slider, spin, scale)
                self._adj_labels[key] = lbl
                self._adj_reset_btns[key] = rbtn
            return card, btn_g_reset

        self.light_card, self.btn_reset_light = _add_adj_group(
            "LIGHT",
            _LIGHT_SPECS,
            lambda: self._reset_adjustment_group([k for k, *_ in _LIGHT_SPECS]),
        )
        layout.addWidget(self.light_card)

        self.color_card, self.btn_reset_color = _add_adj_group(
            "COLOR",
            _COLOR_SPECS,
            lambda: self._reset_adjustment_group([k for k, *_ in _COLOR_SPECS]),
        )
        self.adj_color_gray_note = QLabel("Grayscale input active — color sliders apply only to RGB/RGBA images.")
        self.adj_color_gray_note.setObjectName("MutedText")
        self.adj_color_gray_note.setWordWrap(True)
        self.adj_color_gray_note.hide()
        self.color_card.layout().addWidget(self.adj_color_gray_note)  # type: ignore[union-attr]
        layout.addWidget(self.color_card)

        adj_btns = QHBoxLayout()
        adj_btns.setSpacing(5)
        self.btn_reset_adjust = QPushButton("Reset All")
        self.btn_reset_adjust.setProperty("variant", "compact")
        self.btn_reset_adjust.clicked.connect(self.reset_adjustment_sliders)
        self.btn_cancel_adjust = QPushButton("Cancel")
        self.btn_cancel_adjust.setProperty("variant", "compact")
        self.btn_cancel_adjust.clicked.connect(self._cancel_adjustments)
        self.btn_apply_adjust = QPushButton("Apply")
        self.btn_apply_adjust.setProperty("variant", "primary")
        self.btn_apply_adjust.clicked.connect(self.apply_adjustments)
        for b in (self.btn_reset_adjust, self.btn_cancel_adjust, self.btn_apply_adjust):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            adj_btns.addWidget(b, stretch=1)
        layout.addLayout(adj_btns)
        layout.addStretch(1)
        return self._wrap_tab_scroll(container)

    def _build_operation_tool_page(self) -> QWidget:
        """Build the Tool-tab configuration page for the Classic Processing operation chosen in the LEFT sidebar."""
        self.ops_detail_page = QWidget()
        self.ops_detail_page.setMinimumWidth(0)
        det_lay = QVBoxLayout(self.ops_detail_page)
        det_lay.setContentsMargins(0, 0, 0, 0)
        det_lay.setSpacing(8)

        nav_bar = QHBoxLayout()
        nav_bar.setSpacing(6)
        op_hdr = QLabel("CLASSIC PROCESSING")
        op_hdr.setObjectName("CategoryHeader")
        op_hdr.setStyleSheet("padding: 0px;")
        nav_bar.addWidget(op_hdr)
        nav_bar.addStretch(1)
        self.op_detail_category_label = QLabel("Smoothing Filters")
        self.op_detail_category_label.setObjectName("StatusPill")
        self.op_detail_category_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        nav_bar.addWidget(self.op_detail_category_label)
        det_lay.addLayout(nav_bar)

        # Operation Header & Formula Card
        info_card = QFrame()
        info_card.setObjectName("InspectorSubCard")
        ic_lay = QVBoxLayout(info_card)
        ic_lay.setContentsMargins(10, 9, 10, 9)
        ic_lay.setSpacing(7)

        self.op_selected_title = QLabel("")
        self.op_selected_title.setObjectName("SectionTitle")
        self.op_selected_title.setWordWrap(True)
        self.op_selected_title.setMinimumWidth(0)
        self.op_selected_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        ic_lay.addWidget(self.op_selected_title)

        self.op_summary_label = QLabel("")
        self.op_summary_label.setObjectName("MutedText")
        self.op_summary_label.setWordWrap(True)
        self.op_summary_label.setMinimumWidth(0)
        self.op_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        ic_lay.addWidget(self.op_summary_label)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(5)
        self.op_cap_badge = QLabel("RGB + Gray")
        self.op_cap_badge.setObjectName("CapBadgeBoth")
        badge_row.addWidget(self.op_cap_badge)
        self.op_sel_badge = QLabel("Selection OK")
        self.op_sel_badge.setObjectName("SelBadgeOk")
        badge_row.addWidget(self.op_sel_badge)
        badge_row.addStretch(1)
        ic_lay.addLayout(badge_row)

        self.op_source_badge = QLabel("Source")
        self.op_source_badge.setObjectName("SourceBadge")
        self.op_source_badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        ic_lay.addWidget(self.op_source_badge)

        self.btn_toggle_op_details = QPushButton("Formula && Kernel Details ▸")
        self.btn_toggle_op_details.setProperty("variant", "ghost")
        self.btn_toggle_op_details.setCheckable(True)
        self.btn_toggle_op_details.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_op_details.toggled.connect(self._on_op_details_toggled)
        ic_lay.addWidget(self.btn_toggle_op_details)

        self.op_details_box = QFrame()
        self.op_details_box.setObjectName("FormulaBox")
        db_lay = QVBoxLayout(self.op_details_box)
        db_lay.setContentsMargins(9, 7, 9, 7)
        db_lay.setSpacing(0)
        self.op_details_label = QLabel("")
        self.op_details_label.setObjectName("MonoValue")
        self.op_details_label.setWordWrap(True)
        self.op_details_label.setMinimumWidth(0)
        self.op_details_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.op_details_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        db_lay.addWidget(self.op_details_label)
        self.op_details_box.hide()
        ic_lay.addWidget(self.op_details_box)

        self.op_notice_label = QLabel("")
        self.op_notice_label.setObjectName("ConversionNotice")
        self.op_notice_label.setWordWrap(True)
        self.op_notice_label.setMinimumWidth(0)
        self.op_notice_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.op_notice_label.hide()
        ic_lay.addWidget(self.op_notice_label)
        det_lay.addWidget(info_card)

        # Parameters Card
        params_card = QFrame()
        params_card.setObjectName("InspectorSubCard")
        pm_lay = QVBoxLayout(params_card)
        pm_lay.setContentsMargins(10, 9, 10, 9)
        pm_lay.setSpacing(7)

        p_hdr_row = QHBoxLayout()
        p_hdr = QLabel("PARAMETERS")
        p_hdr.setObjectName("CategoryHeader")
        p_hdr.setStyleSheet("padding: 0px;")
        p_hdr_row.addWidget(p_hdr)
        p_hdr_row.addStretch(1)
        self.btn_op_reset_params = QPushButton("Reset")
        self.btn_op_reset_params.setProperty("variant", "compact")
        self.btn_op_reset_params.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_op_reset_params.setToolTip("Restore default parameter values for this operation.")
        self.btn_op_reset_params.clicked.connect(self.reset_operation_params)
        p_hdr_row.addWidget(self.btn_op_reset_params)
        pm_lay.addLayout(p_hdr_row)

        self.op_params_layout = QVBoxLayout()
        self.op_params_layout.setSpacing(7)
        pm_lay.addLayout(self.op_params_layout)

        self.op_auto_preview_chk = QCheckBox("Auto Preview on parameter change")
        self.op_auto_preview_chk.setChecked(False)
        self.op_auto_preview_chk.setToolTip("Automatically run a non-destructive preview when parameters change.")
        pm_lay.addWidget(self.op_auto_preview_chk)
        det_lay.addWidget(params_card)

        # Processing Scope Card
        scope_card = QFrame()
        scope_card.setObjectName("InspectorSubCard")
        sc_lay = QVBoxLayout(scope_card)
        sc_lay.setContentsMargins(10, 9, 10, 9)
        sc_lay.setSpacing(6)

        sc_hdr = QLabel("PROCESSING SCOPE")
        sc_hdr.setObjectName("CategoryHeader")
        sc_hdr.setStyleSheet("padding: 0px;")
        sc_lay.addWidget(sc_hdr)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(10)
        self.scope_group = QButtonGroup(self)
        self.scope_full_radio = QRadioButton("Entire Image")
        self.scope_sel_radio = QRadioButton("Selected Region")
        self.scope_full_radio.setChecked(True)
        self.scope_group.addButton(self.scope_full_radio, 0)
        self.scope_group.addButton(self.scope_sel_radio, 1)
        scope_row.addWidget(self.scope_full_radio)
        scope_row.addWidget(self.scope_sel_radio)
        scope_row.addStretch(1)
        sc_lay.addLayout(scope_row)

        self.op_scope_hint = QLabel("")
        self.op_scope_hint.setObjectName("MutedText")
        self.op_scope_hint.setWordWrap(True)
        self.op_scope_hint.setMinimumWidth(0)
        self.op_scope_hint.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        sc_lay.addWidget(self.op_scope_hint)
        det_lay.addWidget(scope_card)

        # Actions & Diagnostics
        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_op_preview = QPushButton("Preview")
        self.btn_op_preview.setProperty("variant", "compact")
        self.btn_op_preview.setIcon(make_icon("play", PALETTE["text_primary"], 13))
        self.btn_op_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_op_preview.setToolTip("Run a non-destructive preview of the selected operation.")
        self.btn_op_preview.clicked.connect(self._on_btn_op_preview)

        self.btn_op_apply = QPushButton("Apply")
        self.btn_op_apply.setProperty("variant", "primary")
        self.btn_op_apply.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_op_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_op_apply.setToolTip("Commit operation output into Editor History.")
        self.btn_op_apply.clicked.connect(self._on_btn_op_apply)

        self.btn_op_cancel = QPushButton("Cancel")
        self.btn_op_cancel.setProperty("variant", "compact")
        self.btn_op_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_op_cancel.setToolTip("Discard active uncommitted preview.")
        self.btn_op_cancel.clicked.connect(self.cancel_preview)

        for b in (self.btn_op_preview, self.btn_op_apply, self.btn_op_cancel):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            act_row.addWidget(b, stretch=1)
        det_lay.addLayout(act_row)

        diag_box = QFrame()
        diag_box.setObjectName("DiagRow")
        d_lay = QVBoxLayout(diag_box)
        d_lay.setContentsMargins(9, 7, 9, 7)
        d_lay.setSpacing(0)
        self.op_diag_label = QLabel("Configure parameters and click Preview or Apply.")
        self.op_diag_label.setObjectName("MonoValue")
        self.op_diag_label.setWordWrap(True)
        self.op_diag_label.setMinimumWidth(0)
        self.op_diag_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        d_lay.addWidget(self.op_diag_label)
        det_lay.addWidget(diag_box)
        det_lay.addStretch(1)

        return self.ops_detail_page

    def _build_history_tab(self) -> QScrollArea:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 8, 4, 12)
        layout.setSpacing(8)

        card = QFrame()
        card.setObjectName("MatrixCell")
        h_lay = QVBoxLayout(card)
        h_lay.setContentsMargins(10, 8, 10, 8)
        h_lay.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr = QLabel("EDIT HISTORY")
        hdr.setObjectName("CategoryHeader")
        hdr.setStyleSheet("padding: 0px;")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.history_mem_label = QLabel("0 / 30 · 0 MB")
        self.history_mem_label.setObjectName("MutedText")
        hdr_row.addWidget(self.history_mem_label)
        h_lay.addLayout(hdr_row)

        self.history_list = QListWidget()
        self.history_list.setObjectName("HistoryList")
        self.history_list.setMinimumHeight(240)
        self.history_list.setToolTip("Click any committed state to jump directly without losing forward Redo steps.")
        self.history_list.itemClicked.connect(self._on_history_item_clicked)
        h_lay.addWidget(self.history_list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)
        self.btn_hist_undo = QPushButton("Undo")
        self.btn_hist_undo.setProperty("variant", "compact")
        self.btn_hist_undo.clicked.connect(self.undo)
        self.btn_hist_redo = QPushButton("Redo")
        self.btn_hist_redo.setProperty("variant", "compact")
        self.btn_hist_redo.clicked.connect(self.redo)
        self.btn_hist_reset = QPushButton("Reset")
        self.btn_hist_reset.setProperty("variant", "compact")
        self.btn_hist_reset.setToolTip("Reset working image back to original uploaded image")
        self.btn_hist_reset.clicked.connect(self.reset_all)
        for b in (self.btn_hist_undo, self.btn_hist_redo, self.btn_hist_reset):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_row.addWidget(b, stretch=1)
        h_lay.addLayout(btn_row)
        layout.addWidget(card)
        layout.addStretch(1)
        return self._wrap_tab_scroll(container)

    # ------------------------------------------------------------------
    # Keyboard Shortcuts (Scoped cleanly without conflicting with MainWindow)
    # ------------------------------------------------------------------
    def _register_editor_shortcuts(self) -> None:
        def _sc(seq: str, fn) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

        _sc("Ctrl+Z", self.undo)
        _sc("Ctrl+Y", self.redo)
        _sc("Ctrl+Shift+Z", self.redo)
        _sc("Escape", self._handle_escape_shortcut)
        _sc("Ctrl+=", lambda: self.canvas.zoom_in())
        _sc("Ctrl++", lambda: self.canvas.zoom_in())
        _sc("Ctrl+-", lambda: self.canvas.zoom_out())
        _sc("Ctrl+0", lambda: self.canvas.fit_to_view())
        _sc("Ctrl+1", lambda: self.canvas.actual_size())

    def _handle_escape_shortcut(self) -> None:
        if self.document.has_preview():
            self.cancel_preview()
        elif self.canvas.tool_mode == "crop":
            self.cancel_crop()
        elif self.document.selection.is_active:
            self.clear_selection()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        focus_w = self.focusWidget()
        if isinstance(focus_w, (QLineEdit, QAbstractSpinBox, QComboBox)):
            super().keyPressEvent(event)
            return
        if event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            key_map = {
                Qt.Key.Key_V: "pan",
                Qt.Key.Key_M: "select",
                Qt.Key.Key_C: "crop",
                Qt.Key.Key_R: "rotate",
                Qt.Key.Key_F: "flip",
                Qt.Key.Key_S: "resize",
                Qt.Key.Key_A: "adjust",
                Qt.Key.Key_N: "noise",
                Qt.Key.Key_P: "ops",
            }
            if event.key() in key_map and self.document.has_image():
                self._on_left_tool_selected(key_map[event.key()])
                event.accept()
                return
            if event.key() == Qt.Key.Key_B and self.document.has_image():
                self.btn_before_after.toggle()
                event.accept()
                return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Error Banner & Processing Status Helpers
    # ------------------------------------------------------------------
    def show_error(self, message: str) -> None:
        """Display non-blocking inline error message cleanly inside Editor Studio."""
        self.error_banner_label.setText(message)
        self.error_banner.show()
        self.status_message.emit(f"Editor error: {message}")

    def clear_error(self) -> None:
        """Dismiss any active inline error banner."""
        was_visible = not self.error_banner.isHidden()
        self.error_banner.hide()
        self.error_banner_label.setText("")
        if was_visible:
            self.status_message.emit("Ready.")

    def _set_processing_state(self, busy: bool, text: str = "") -> None:
        self._is_processing = busy
        if busy:
            self.processing_pill.setText(text or "Processing…")
            self.processing_pill.setObjectName("ProcessingPill")
        else:
            self.processing_pill.setText("Ready")
            self.processing_pill.setObjectName("StatusPill")
        self.processing_pill.style().unpolish(self.processing_pill)
        self.processing_pill.style().polish(self.processing_pill)
        has_img = self.document.has_image()
        self.btn_op_preview.setEnabled(not busy and has_img)
        self.btn_op_apply.setEnabled(
            not busy and has_img and not get_editor_operation(self._current_tool_id).is_analysis_only
        )
        if hasattr(self, "btn_noise_preview"):
            self.btn_noise_preview.setEnabled(not busy and has_img)
            self.btn_noise_apply.setEnabled(not busy and has_img)

    def _stop_background_timers(self) -> None:
        self._adj_timer.stop()
        self._noise_timer.stop()
        self._dft_slider_timer.stop()
        self._op_auto_timer.stop()

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Stop Editor Studio timers, invalidate pending jobs, and wait for background workers."""
        self._stop_background_timers()
        for page in self._editor_tool_pages.values():
            if hasattr(page, "_auto_run_timer"):
                page._auto_run_timer.stop()
            if hasattr(page, "_debounce_timer"):
                page._debounce_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        QThreadPool.globalInstance().waitForDone(timeout_ms)

    def wait_for_pending_jobs(self, timeout_ms: int = 5000) -> bool:
        """Block cleanly until background worker pool finishes; helper for deterministic QA tests."""
        ok = QThreadPool.globalInstance().waitForDone(timeout_ms)
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        return ok

    # ------------------------------------------------------------------
    # Document Lifecycle: Load, Export, History, Explicit Integration
    # ------------------------------------------------------------------
    def load_image_from_path(self, path: str | Path) -> bool:
        """Load an image file directly into Editor Studio with alpha preserved."""
        try:
            self.clear_error()
            img = load_image(path, preserve_alpha=True)
            self.load_image_array(img, str(path))
            return True
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            QMessageBox.warning(self, "Editor Image Load Error", str(exc))
            return False

    def load_image_array(self, image: np.ndarray, source_label: str = "In-Memory") -> None:
        """Load an array into Editor Studio's isolated document without touching Toolbox state."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self.clear_error()
        self.document.load_image(image, source_path=source_label)
        self._dft_cache = DFTCacheSlot()
        self._source_token += 1
        self._last_op_result = None
        self._noise_preview_active = False
        self._noise_preview_cache = None
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        self._sync_resize_spinboxes_from_doc()
        self.select_tool("pan", switch_tab=True)
        self._refresh_canvas(reset_view=True)
        self._sync_op_image_state_from_doc(force=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self._sync_noise_ui_metadata()
        self.document_changed.emit()
        h, w = image.shape[:2]
        self.status_message.emit(
            f"Editor Studio loaded {Path(source_label).name if source_label else 'image'} ({w}×{h})."
        )

    def open_image_dialog(self) -> None:
        """Open file dialog to load an independent image into Editor Studio."""
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image in Editor Studio",
            "",
            f"Image Files ({patterns});;All Files (*)",
        )
        if file_path:
            self.load_image_from_path(file_path)

    def export_to_path(self, path: str | Path) -> Path:
        """Export current Editor result to disk without altering original uploaded file."""
        return self.document.export_image(path)

    def create_export_dialog(self) -> EditorExportDialog | None:
        """Construct the informative EditorExportDialog for current image (or return None if empty)."""
        display = self.document.get_display_image()
        if display is None:
            return None
        return EditorExportDialog(
            display,
            self.document.source_path,
            self.document.has_preview(),
            parent=self,
        )

    def export_dialog(self) -> Path | None:
        """Open clear EditorExportDialog and export PNG/JPEG/BMP without overwriting source."""
        dlg = self.create_export_dialog()
        if dlg is None:
            QMessageBox.information(self, "No Image Loaded", "Open an image in Editor Studio first.")
            return None
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        try:
            saved = self.export_to_path(dlg.selected_path)
            self.status_message.emit(f"Exported edited image to {saved.name}")
            return saved
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            QMessageBox.warning(self, "Export Error", str(exc))
            return None

    def send_to_toolbox(self) -> bool:
        """Explicitly emit current rendered Editor result for loading into Toolbox."""
        display = self.document.get_display_image()
        if display is None:
            QMessageBox.information(self, "No Image Loaded", "Open an image in Editor Studio first.")
            return False
        label = self.document.source_path or "editor_output.png"
        stem = Path(label).stem or "editor_output"
        self.send_to_toolbox_requested.emit(display.copy(), f"{stem}_from_editor.png")
        self.status_message.emit("Sent current Editor Studio image to Image Processing Toolbox.")
        return True

    def undo(self) -> bool:
        """Undo last committed edit and refresh view."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        had_preview = self.document.has_preview()
        ok = self.document.undo()
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            if self._active_rail_tool == "ops":
                self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit(f"Undo -> {self.document.current_label}")
        elif had_preview:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
        return ok

    def redo(self) -> bool:
        """Redo next edit and refresh view."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        had_preview = self.document.has_preview()
        ok = self.document.redo()
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            if self._active_rail_tool == "ops":
                self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit(f"Redo -> {self.document.current_label}")
        elif had_preview:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
        return ok

    def jump_to_history(self, index: int) -> bool:
        """Jump directly to a specific history entry index without discarding Redo states."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        had_preview = self.document.has_preview()
        ok = self.document.jump_to_history(index)
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            if self._active_rail_tool == "ops":
                self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit(f"History -> {self.document.current_label}")
        elif had_preview:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
        return ok

    def _on_history_item_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(idx, int):
            self.jump_to_history(idx)

    def reset_all(self) -> bool:
        """Restore working image back to original uploaded buffer (preserving Undo history)."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        self.clear_error()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        had_preview = self.document.has_preview()
        had_selection = self.document.selection.is_active
        ok = self.document.reset_all()
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            if self._active_rail_tool == "ops":
                self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit("Reset working image back to original.")
        elif had_preview or had_selection:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit("Discarded preview; back at original state.")
        return ok

    def apply_preview(self) -> bool:
        """Commit currently displayed preview onto EditorDocument history."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        if not self.document.has_preview():
            return False
        was_noise = self._noise_preview_active
        lbl = self.document.preview_label
        self.document.commit_preview()
        self._noise_preview_active = False
        self._noise_preview_cache = None
        if was_noise and not self.noise_fixed_seed_chk.isChecked():
            self._rotate_noise_preview_seed()
        self._invalidate_dft_cache()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        if self._active_rail_tool == "ops":
            self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Applied: {lbl}")
        return True

    def cancel_preview(self) -> bool:
        """Discard uncommitted preview and restore committed working image cleanly."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        had = self.document.cancel_preview()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        if had:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit("Cancelled preview.")
        return had

    def _clear_uncommitted_preview_only(self) -> None:
        """Cancel stale/uncommitted preview on tool switch without discarding saved tool parameters."""
        self._stop_background_timers()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        if self.document.cancel_preview():
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()

    def _invalidate_dft_cache(self) -> None:
        self._dft_cache = DFTCacheSlot()
        self._source_token += 1

    # ------------------------------------------------------------------
    # Contextual Sidebar Routing, Transform & Crop Controls
    # ------------------------------------------------------------------
    def select_tool(self, key: str, *, switch_tab: bool = True) -> None:
        """Select active Editor tool and route cleanly to the matching Inspector destination."""
        prev_key = self._active_rail_tool
        if prev_key != key and prev_key != "history" and key != "history":
            self._clear_uncommitted_preview_only()

        self._active_rail_tool = key
        canvas_mode: CanvasTool = key if key in ("pan", "crop", "select") else "pan"  # type: ignore[assignment]
        self.canvas.set_tool_mode(canvas_mode)

        if key == "ops":
            self._sync_op_image_state_from_doc(force=False)
            page = self.get_editor_tool_page(self._current_tool_id)
            if self._active_classic_page is not None and self._active_classic_page is not page:
                self._active_classic_page.on_page_deactivated()
            self._active_classic_page = page
            self.editor_inspector_stack.setCurrentWidget(page.inspector_tabs)
            self.classic_op_title_label.setText(page._title_label.text())
            self.classic_op_source_pill.setText(page._source_pill.text())
            stage_container = self._editor_stage_containers.get(self._current_tool_id)
            if stage_container is not None:
                self.classic_stages_stack.setCurrentWidget(stage_container)
                self.btn_classic_stages_toggle.show()
                self.classic_stages_frame.setVisible(self.btn_classic_stages_toggle.isChecked())
            else:
                self.btn_classic_stages_toggle.hide()
                self.classic_stages_frame.hide()
            if self.document.has_image():
                self.inspector_stack.setCurrentIndex(2)
            self._sync_op_compatibility_ui()
            self.status_message.emit(f"Editor Studio — {get_editor_operation(self._current_tool_id).title}")
            page.on_page_activated()
            if page.has_result():
                self._on_classic_page_result_changed(page.tool_id, True)
        else:
            if self._active_classic_page is not None:
                self._active_classic_page.on_page_deactivated()
            if self.document.has_image():
                self.inspector_stack.setCurrentIndex(1)
            if key in _TOOL_STACK_INDEX:
                self._last_tool_tab_key = key
                self.tool_props_stack.setCurrentIndex(_TOOL_STACK_INDEX[key])
                if key == "noise":
                    self._sync_noise_ui_metadata()
                if switch_tab:
                    self.inspector_tabs.setCurrentIndex(_TAB_TOOL)
            elif key == "adjust" and switch_tab:
                self.inspector_tabs.setCurrentIndex(_TAB_ADJUST)
            elif key == "history" and switch_tab:
                self.inspector_tabs.setCurrentIndex(_TAB_HISTORY)
            self.emit_current_status()

        self._sync_external_nav_highlight()
        self._sync_status_strip()
        self.active_tool_changed.emit(key)

    def emit_current_status(self) -> None:
        """Broadcast the active Editor Studio context to the MainWindow status bar."""
        if not self.document.has_image():
            self.status_message.emit("Editor Studio — Open an image to start editing")
            return
        if self.document.has_preview():
            self.status_message.emit(
                f"Editor Studio — Previewing: {self.document.preview_label} (uncommitted)"
            )
            return
        if self._active_rail_tool == "ops":
            op_title = get_editor_operation(self._current_tool_id).title
            self.status_message.emit(f"Editor Studio — {op_title}")
            return
        tool_name = _TOOL_LABELS.get(self._active_rail_tool, self._active_rail_tool).split(" (")[0]
        self.status_message.emit(f"Editor Studio — {tool_name}")

    def _on_left_tool_selected(self, key: str, *, switch_tab: bool = True) -> None:
        self.select_tool(key, switch_tab=switch_tab)

    def _on_inspector_tab_changed(self, idx: int) -> None:
        if idx == _TAB_TOOL and self._active_rail_tool not in _TOOL_STACK_INDEX:
            self.select_tool(self._last_tool_tab_key, switch_tab=False)
            return
        if idx == _TAB_ADJUST and self._active_rail_tool != "adjust":
            self.select_tool("adjust", switch_tab=False)
            return
        if idx == _TAB_HISTORY and self._active_rail_tool != "history":
            self.select_tool("history", switch_tab=False)
            return
        self._sync_status_strip()

    def _on_before_after_toggled(self, checked: bool) -> None:
        self.canvas.set_before_after_enabled(checked)

    def _on_canvas_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"{int(round(zoom * 100))}%")
        self._sync_status_strip()

    def _on_canvas_pixel_hovered(self, row: int, col: int) -> None:
        display = self.document.get_display_image()
        if display is None or row < 0 or col < 0 or row >= display.shape[0] or col >= display.shape[1]:
            self.pixel_hover_label.setText("Pixel: —")
            return
        if display.ndim == 2:
            val_txt = f"Gray={int(display[row, col])}"
        elif display.shape[2] == 4:
            b, g, r, a = display[row, col]
            val_txt = f"RGB=({int(r)},{int(g)},{int(b)}) A={int(a)}"
        else:
            b, g, r = display[row, col]
            val_txt = f"RGB=({int(r)},{int(g)},{int(b)})"
        self.pixel_hover_label.setText(f"(r={row}, c={col}) {val_txt}")

    def _on_crop_aspect_changed(self) -> None:
        preset = str(self.crop_aspect_combo.currentData())
        self.canvas.set_crop_aspect_ratio(preset)

    def _on_canvas_crop_changed(self, x: int, y: int, w: int, h: int) -> None:
        for sp, val in ((self.crop_x_spin, x), (self.crop_y_spin, y), (self.crop_w_spin, w), (self.crop_h_spin, h)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self.crop_output_label.setText(f"Output: {w} × {h} px")

    def _on_crop_spin_edited(self) -> None:
        if not self.document.has_image():
            return
        if self.canvas.tool_mode != "crop":
            self._on_left_tool_selected("crop")
        self.canvas.set_crop_rect(
            self.crop_x_spin.value(),
            self.crop_y_spin.value(),
            self.crop_w_spin.value(),
            self.crop_h_spin.value(),
        )
        rect = self.canvas.get_crop_rect()
        if rect is not None:
            self.crop_output_label.setText(f"Output: {rect[2]} × {rect[3]} px")

    def cancel_crop(self) -> None:
        """Exit Crop mode and clear pending crop frame cleanly."""
        self.canvas.cancel_crop()
        self._on_left_tool_selected("pan")
        self.status_message.emit("Cancelled crop overlay.")

    def apply_crop(self) -> bool:
        """Apply active crop rectangle cleanly to working image and record Undo step."""
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        working = self.document.get_working_image()
        if working is None:
            return False
        rect = self.canvas.get_crop_rect()
        if rect is None:
            rect = (
                self.crop_x_spin.value(),
                self.crop_y_spin.value(),
                self.crop_w_spin.value(),
                self.crop_h_spin.value(),
            )
        try:
            cropped = basic_edits.crop_image(working, *rect)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            QMessageBox.warning(self, "Crop Error", str(exc))
            return False
        self.document.commit_image(cropped, label=f"Crop {cropped.shape[1]}×{cropped.shape[0]}")
        self._invalidate_dft_cache()
        self._on_left_tool_selected("pan")
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        if self._active_rail_tool == "ops":
            self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Cropped image to {cropped.shape[1]} × {cropped.shape[0]} px.")
        return True

    def _apply_quick_transform(self, kind: str) -> None:
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        working = self.document.get_working_image()
        if working is None:
            return
        mapping = {
            "rot_ccw": (basic_edits.rotate_90_ccw, "Rotate 90° CCW"),
            "rot_cw": (basic_edits.rotate_90_cw, "Rotate 90° CW"),
            "rot_180": (basic_edits.rotate_180, "Rotate 180°"),
            "flip_h": (basic_edits.flip_horizontal, "Flip Horizontal"),
            "flip_v": (basic_edits.flip_vertical, "Flip Vertical"),
            "flip_both": (basic_edits.flip_both, "Flip Both Axes"),
        }
        fn, label = mapping[kind]
        try:
            transformed = fn(working)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return
        self.document.commit_image(transformed, label=label)
        self._invalidate_dft_cache()
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        if self._active_rail_tool == "ops":
            self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Applied {label}.")

    def _sync_free_rotate_controls(self, angle: float) -> None:
        self.free_angle_spin.blockSignals(True)
        self.free_angle_slider.blockSignals(True)
        self.free_angle_spin.setValue(angle)
        self.free_angle_slider.setValue(int(round(angle)))
        self.free_angle_spin.blockSignals(False)
        self.free_angle_slider.blockSignals(False)

    def _reset_free_rotate(self) -> None:
        self._sync_free_rotate_controls(0.0)
        if self.document.has_preview() and self.document.preview_label.startswith("Rotate "):
            self.cancel_preview()

    def _on_free_angle_spin(self, val: float) -> None:
        self.free_angle_slider.blockSignals(True)
        self.free_angle_slider.setValue(int(round(val)))
        self.free_angle_slider.blockSignals(False)

    def _on_free_angle_slider(self, val: int) -> None:
        self.free_angle_spin.blockSignals(True)
        self.free_angle_spin.setValue(float(val))
        self.free_angle_spin.blockSignals(False)

    def _preview_free_rotate(self) -> None:
        working = self.document.get_working_image()
        if working is None:
            return
        angle = self.free_angle_spin.value()
        try:
            out = basic_edits.rotate_free(working, angle_deg=angle, expand=self.expand_rotate_chk.isChecked())
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return
        self.document.set_preview(out, label=f"Rotate {angle:.1f}°")
        self._refresh_canvas(reset_view=False)
        self._sync_ui_state()

    def _apply_free_rotate(self) -> None:
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        working = self.document.get_working_image()
        if working is None:
            return
        angle = self.free_angle_spin.value()
        try:
            out = basic_edits.rotate_free(working, angle_deg=angle, expand=self.expand_rotate_chk.isChecked())
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return
        self.document.commit_image(out, label=f"Rotate {angle:.1f}°")
        self._invalidate_dft_cache()
        self._sync_free_rotate_controls(0.0)
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        if self._active_rail_tool == "ops":
            self._sync_op_image_state_from_doc(force=True, suppress_auto_run=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()

    def _sync_resize_spinboxes_from_doc(self) -> None:
        working = self.document.get_working_image()
        if working is None:
            return
        h, w = working.shape[:2]
        self.resize_w_spin.blockSignals(True)
        self.resize_h_spin.blockSignals(True)
        self.resize_w_spin.setValue(w)
        self.resize_h_spin.setValue(h)
        self.resize_w_spin.blockSignals(False)
        self.resize_h_spin.blockSignals(False)

    def _on_resize_w_changed(self, new_w: int) -> None:
        working = self.document.get_working_image()
        if working is None or not self.resize_lock_chk.isChecked():
            return
        h, w = working.shape[:2]
        if w > 0:
            new_h = max(1, int(round(new_w * (h / w))))
            self.resize_h_spin.blockSignals(True)
            self.resize_h_spin.setValue(new_h)
            self.resize_h_spin.blockSignals(False)

    def _on_resize_h_changed(self, new_h: int) -> None:
        working = self.document.get_working_image()
        if working is None or not self.resize_lock_chk.isChecked():
            return
        h, w = working.shape[:2]
        if h > 0:
            new_w = max(1, int(round(new_h * (w / h))))
            self.resize_w_spin.blockSignals(True)
            self.resize_w_spin.setValue(new_w)
            self.resize_w_spin.blockSignals(False)

    def apply_resize(self) -> bool:
        """Apply Resize transformation directly onto EditorDocument."""
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        working = self.document.get_working_image()
        if working is None:
            return False
        w = self.resize_w_spin.value()
        h = self.resize_h_spin.value()
        interp = str(self.resize_interp_combo.currentData())
        try:
            out = basic_edits.resize_image(working, width=w, height=h, interpolation=interp)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return False
        self.document.commit_image(out, label=f"Resize {w}×{h}")
        self._invalidate_dft_cache()
        self._refresh_canvas(reset_view=False)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Resized image to {w} × {h} px.")
        return True

    # ------------------------------------------------------------------
    # Grouped Light & Color Adjustments Controls
    # ------------------------------------------------------------------
    def _sync_adj_slider_to_spin(self, spin: Any, val: Any) -> None:
        spin.blockSignals(True)
        spin.setValue(val)
        spin.blockSignals(False)
        self._refresh_adjustment_indicators()
        if self.document.has_image():
            self._adj_timer.start()

    def _sync_adj_spin_to_slider(self, slider: QSlider, val: int) -> None:
        slider.blockSignals(True)
        slider.setValue(val)
        slider.blockSignals(False)
        self._refresh_adjustment_indicators()
        if self.document.has_image():
            self._adj_timer.start()

    def _refresh_adjustment_indicators(self) -> None:
        active_count = 0
        has_img = self.document.has_image()
        for key, (slider, spin, _scale) in self._adj_controls.items():
            d_val = _ADJ_DEFAULTS[key]
            cur_val = spin.value()
            changed = abs(float(cur_val) - float(d_val)) > 1e-4
            if changed:
                active_count += 1
            lbl = self._adj_labels[key]
            lbl.setStyleSheet("color: #93C5FD; font-weight: 700;" if changed else "")
            self._adj_reset_btns[key].setEnabled(has_img and changed)

        if active_count > 0:
            self.adj_active_badge.setText(f"{active_count} active")
            self.adj_active_badge.setObjectName("ActiveBadge")
        else:
            self.adj_active_badge.setText("Neutral")
            self.adj_active_badge.setObjectName("StatusPill")
        self.adj_active_badge.style().unpolish(self.adj_active_badge)
        self.adj_active_badge.style().polish(self.adj_active_badge)

    def current_adjustments(self) -> basic_edits.AdjustmentParams:
        """Collect all 9 Light & Color adjustment widget values into an immutable dataclass."""
        return basic_edits.AdjustmentParams(
            brightness=int(self._adj_controls["brightness"][1].value()),
            contrast=int(self._adj_controls["contrast"][1].value()),
            exposure=float(self._adj_controls["exposure"][1].value()),
            gamma=float(self._adj_controls["gamma"][1].value()),
            saturation=int(self._adj_controls["saturation"][1].value()),
            vibrance=int(self._adj_controls["vibrance"][1].value()),
            hue=int(self._adj_controls["hue"][1].value()),
            temperature=int(self._adj_controls["temperature"][1].value()),
            tint=int(self._adj_controls["tint"][1].value()),
        )

    def _run_adjustment_preview(self) -> None:
        working = self.document.get_working_image()
        if working is None:
            return
        params = self.current_adjustments()
        if params.is_identity():
            self.document.cancel_preview()
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            return
        try:
            out = basic_edits.apply_adjustments(working, params, selection=self.document.selection)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return
        self.document.set_preview(out, label="Light & Color Adjustments")
        self._refresh_canvas(reset_view=False)
        self._sync_ui_state()

    def _set_adjustment_widget_value(self, key: str, value: float | int) -> None:
        slider, spin, scale = self._adj_controls[key]
        slider.blockSignals(True)
        spin.blockSignals(True)
        slider.setValue(int(round(float(value) * scale)))
        spin.setValue(value)
        slider.blockSignals(False)
        spin.blockSignals(False)

    def reset_single_adjustment(self, key: str, *, trigger_preview: bool = True) -> None:
        """Reset one adjustment parameter back to its neutral default."""
        if key not in self._adj_controls:
            return
        self._set_adjustment_widget_value(key, _ADJ_DEFAULTS[key])
        self._refresh_adjustment_indicators()
        if trigger_preview and self.document.has_image():
            self._run_adjustment_preview()

    def _reset_adjustment_group(self, keys: list[str]) -> None:
        for key in keys:
            self._set_adjustment_widget_value(key, _ADJ_DEFAULTS[key])
        self._refresh_adjustment_indicators()
        if self.document.has_image():
            self._run_adjustment_preview()

    def reset_adjustment_sliders(self, trigger_preview: bool = True) -> None:
        """Reset all Light & Color adjustment sliders back to neutral defaults."""
        for key in self._adj_controls:
            self._set_adjustment_widget_value(key, _ADJ_DEFAULTS[key])
        self._refresh_adjustment_indicators()
        if trigger_preview:
            self._cancel_adjustments()

    def _cancel_adjustments(self) -> None:
        self.reset_adjustment_sliders(trigger_preview=False)
        self.cancel_preview()

    def apply_adjustments(self) -> bool:
        """Commit current adjustment parameters onto EditorDocument history."""
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        working = self.document.get_working_image()
        if working is None:
            return False
        params = self.current_adjustments()
        if params.is_identity():
            if self.document.cancel_preview():
                self._refresh_canvas(reset_view=False)
                self._sync_ui_state()
            return False
        try:
            out = basic_edits.apply_adjustments(working, params, selection=self.document.selection)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return False
        self.document.commit_image(out, label="Light & Color Adjustments")
        self._invalidate_dft_cache()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._refresh_canvas(reset_view=False)
        self._sync_ui_state()
        self.document_changed.emit()
        self.status_message.emit("Applied Light & Color Adjustments.")
        return True

    # ------------------------------------------------------------------
    # Selection Management
    # ------------------------------------------------------------------
    def _set_selection_shape(self, shape: SelectionShape) -> None:
        self.canvas.set_selection_shape(shape)
        self.select_tool("select")

    def _refresh_active_region_preview(self) -> None:
        if not self.current_adjustments().is_identity():
            self._run_adjustment_preview()
        elif self._noise_preview_active and self._active_rail_tool == "noise":
            self.preview_noise()
        else:
            self._sync_ui_state()

    def _on_canvas_selection_changed(self, sel: SelectionState) -> None:
        clamped = self.document.set_selection(sel)
        self.canvas.set_selection(clamped)
        self._refresh_active_region_preview()

    def _on_feather_changed(self, radius: int) -> None:
        cur = self.document.selection
        updated = SelectionState(
            shape=cur.shape,
            x=cur.x,
            y=cur.y,
            width=cur.width,
            height=cur.height,
            inverted=cur.inverted,
            feather_radius=radius,
        )
        clamped = self.document.set_selection(updated)
        self.canvas.set_selection(clamped)
        self._refresh_active_region_preview()

    def invert_selection(self) -> None:
        """Invert active selection mask cleanly."""
        sel = self.document.invert_selection()
        self.canvas.set_selection(sel)
        self._refresh_active_region_preview()

    def clear_selection(self) -> None:
        """Remove active selection and revert scope to Entire Image."""
        self.document.clear_selection()
        self.canvas.set_selection(self.document.selection)
        self.scope_full_radio.setChecked(True)
        self._refresh_active_region_preview()

    def _jump_to_selection_ops(self) -> None:
        if not get_editor_operation(self._current_tool_id).supports_selection:
            self.select_operation("traditional_filter", switch_tab=True)
        else:
            self.select_tool("ops", switch_tab=True)
        if self.classic_scope_sel_radio.isEnabled():
            self.classic_scope_sel_radio.setChecked(True)
        if self.scope_sel_radio.isEnabled():
            self.scope_sel_radio.setChecked(True)

    # ------------------------------------------------------------------
    # Dedicated Noise Tool Controller (Preview Stability, Seed, Async)
    # ------------------------------------------------------------------
    def _active_noise_seed(self) -> int:
        if self.noise_fixed_seed_chk.isChecked():
            return int(self.noise_seed_spin.value())
        return int(self._noise_preview_seed)

    def _rotate_noise_preview_seed(self) -> int:
        self._noise_preview_seed = generate_random_seed()
        if not self.noise_fixed_seed_chk.isChecked():
            self.noise_seed_spin.blockSignals(True)
            self.noise_seed_spin.setValue(self._noise_preview_seed)
            self.noise_seed_spin.blockSignals(False)
        return self._noise_preview_seed

    def current_noise_params(self) -> NoiseParams:
        """Collect current Noise Inspector parameters into an immutable ``NoiseParams``."""
        nt = str(self.noise_type_combo.currentData() or "gaussian")
        return NoiseParams(
            noise_type=nt,  # type: ignore[arg-type]
            mean=float(self.noise_gauss_mean_spin.value()),
            sigma=float(self.noise_gauss_sigma_spin.value()),
            density=float(self.noise_sp_density_spin.value()),
            salt_ratio=float(self.noise_sp_ratio_spin.value()),
            low=float(self.noise_uni_low_spin.value()),
            high=float(self.noise_uni_high_spin.value()),
            speckle_sigma=float(self.noise_speckle_sigma_spin.value()),
        )

    def set_noise_type(self, noise_type: NoiseType) -> None:
        """Select a noise model ('gaussian', 'salt_pepper', 'uniform', 'speckle')."""
        idx = self.noise_type_combo.findData(noise_type)
        if idx >= 0:
            self.noise_type_combo.setCurrentIndex(idx)

    def _sync_noise_ui_metadata(self) -> None:
        nt = str(self.noise_type_combo.currentData() or "gaussian")
        idx = NOISE_TYPES.index(nt) if nt in NOISE_TYPES else 0
        self.noise_params_stack.setCurrentIndex(idx)
        spec = NOISE_MODEL_SPECS[nt]  # type: ignore[index]
        self.noise_model_badge.setText(spec["title"].replace(" Noise", ""))
        self.noise_formula_label.setText(spec["formula"])
        working = self.document.get_working_image()
        dtype_hint = ""
        if working is not None and working.dtype in (np.float32, np.float64):
            mn, mx = float(np.min(working)), float(np.max(working))
            dtype_hint = " · float [0..1]" if (mn >= 0.0 and mx <= 1.0) else " · float"
        self.noise_units_label.setText(f"Units: {spec['units']}{dtype_hint}")
        sel = self.document.selection
        if sel.is_active:
            self.noise_scope_label.setText(
                f"Scope: Selected Region ({sel.shape.upper()} {sel.width}×{sel.height})"
            )
        else:
            self.noise_scope_label.setText("Scope: Entire Image (alpha preserved)")

    def _on_noise_type_changed(self) -> None:
        self._sync_noise_ui_metadata()
        self._noise_preview_cache = None
        if self.noise_live_preview_chk.isChecked() and self.document.has_image():
            self._noise_timer.start()

    def _on_noise_slider_sync(self, spin: QDoubleSpinBox, val: float) -> None:
        spin.blockSignals(True)
        spin.setValue(val)
        spin.blockSignals(False)
        if spin is self.noise_uni_low_spin:
            self._enforce_uniform_low_le_high(val)
        elif spin is self.noise_uni_high_spin:
            self._enforce_uniform_high_ge_low(val)
        self._noise_preview_cache = None
        if self.noise_live_preview_chk.isChecked() and self.document.has_image():
            self._noise_timer.start()

    def _on_noise_spin_sync(self, slider: QSlider, slider_val: int) -> None:
        slider.blockSignals(True)
        slider.setValue(slider_val)
        slider.blockSignals(False)
        self._noise_preview_cache = None
        if self.noise_live_preview_chk.isChecked() and self.document.has_image():
            self._noise_timer.start()

    def _enforce_uniform_low_le_high(self, low_val: float) -> None:
        if low_val > self.noise_uni_high_spin.value():
            self.noise_uni_high_spin.blockSignals(True)
            self.noise_uni_high_slider.blockSignals(True)
            self.noise_uni_high_spin.setValue(low_val)
            self.noise_uni_high_slider.setValue(int(round(low_val)))
            self.noise_uni_high_spin.blockSignals(False)
            self.noise_uni_high_slider.blockSignals(False)

    def _enforce_uniform_high_ge_low(self, high_val: float) -> None:
        if high_val < self.noise_uni_low_spin.value():
            self.noise_uni_low_spin.blockSignals(True)
            self.noise_uni_low_slider.blockSignals(True)
            self.noise_uni_low_spin.setValue(high_val)
            self.noise_uni_low_slider.setValue(int(round(high_val)))
            self.noise_uni_low_spin.blockSignals(False)
            self.noise_uni_low_slider.blockSignals(False)

    def _on_noise_fixed_seed_toggled(self, checked: bool) -> None:
        self.noise_seed_spin.setEnabled(checked)
        if not checked:
            self.noise_seed_spin.blockSignals(True)
            self.noise_seed_spin.setValue(self._noise_preview_seed)
            self.noise_seed_spin.blockSignals(False)
        self._noise_preview_cache = None
        if self.noise_live_preview_chk.isChecked() and self.document.has_image():
            self._noise_timer.start()

    def _on_noise_seed_edited(self) -> None:
        self._noise_preview_cache = None
        if self.noise_fixed_seed_chk.isChecked() and self.noise_live_preview_chk.isChecked() and self.document.has_image():
            self._noise_timer.start()

    def _on_noise_live_toggled(self, checked: bool) -> None:
        if checked and self.document.has_image() and self._active_rail_tool == "noise":
            self.preview_noise()

    def _run_noise_preview_debounced(self) -> None:
        if self.document.has_image():
            self.preview_noise()

    def _run_noise_impl(self, *, commit: bool, force_async: bool = False) -> bool | int | None:
        working = self.document.get_working_image()
        if working is None:
            if not force_async:
                QMessageBox.information(self, "No Image Loaded", "Open an image in Editor Studio first.")
            return None if force_async else False

        params = self.current_noise_params()
        seed = self._active_noise_seed()
        sel = self.document.selection if self.document.selection.is_active else None
        rev = self.document.revision

        # Guarantee Apply commits the exact displayed preview buffer without resampling.
        if (
            commit
            and self.document.has_preview()
            and self._noise_preview_cache is not None
            and self._noise_preview_cache[0] == rev
            and self._noise_preview_cache[1] == params
            and self._noise_preview_cache[2] == seed
            and self._noise_preview_cache[3] == self.document.selection
        ):
            cached_out = self._noise_preview_cache[4]
            return self._finalize_noise_result((rev, params, seed, self.document.selection, cached_out), commit=True)

        use_async = force_async or (working.shape[0] * working.shape[1]) >= _ASYNC_PIXEL_THRESHOLD
        if use_async:
            self._active_job_token += 1
            token = self._active_job_token
            self.clear_error()
            title = NOISE_MODEL_SPECS[params.noise_type]["title"]
            self._set_processing_state(True, f"Synthesizing {title}…")
            task = _EditorNoiseTask(
                token=token,
                commit=commit,
                image=working,
                params=params,
                selection=sel,
                seed=seed,
                doc_revision=rev,
            )
            task.signals.finished.connect(self._on_async_noise_finished)
            self._pending_tasks.append(task)
            QThreadPool.globalInstance().start(task)
            return token

        self._active_job_token += 1
        self._set_processing_state(False)
        self.clear_error()
        try:
            out = run_noise_engine(working, params, selection=sel, seed=seed)
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            return False
        return self._finalize_noise_result((rev, params, seed, self.document.selection, out), commit=commit)

    def _on_async_noise_finished(
        self,
        token: int,
        commit: bool,
        payload: Any,
        error_msg: str,
    ) -> None:
        self._pending_tasks = [t for t in self._pending_tasks if getattr(t, "_token", -1) != token]
        if token != self._active_job_token:
            return
        self._set_processing_state(False)
        if error_msg or payload is None:
            self.show_error(error_msg or "Noise synthesis failed.")
            return
        rev = payload[0]
        if rev != self.document.revision:
            return
        self._finalize_noise_result(payload, commit=commit)

    def _finalize_noise_result(
        self,
        payload: tuple[int, NoiseParams, int, SelectionState | None, np.ndarray],
        *,
        commit: bool,
    ) -> bool:
        rev, params, seed, raw_sel, out = payload
        sel = raw_sel if raw_sel is not None else SelectionState()
        title = NOISE_MODEL_SPECS[params.noise_type]["title"]
        scope_tag = "Selection" if sel.is_active else "Full"
        label = f"{title} ({scope_tag})"
        if commit:
            self.document.commit_image(out, label=label)
            self._noise_preview_active = False
            self._noise_preview_cache = None
            if not self.noise_fixed_seed_chk.isChecked():
                self._rotate_noise_preview_seed()
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit(f"Applied {label}.")
        else:
            self._noise_preview_active = True
            self._noise_preview_cache = (rev, params, seed, sel, out.copy())
            self.document.set_preview(out, label=label)
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit(f"Previewing {label} (seed={seed}).")
        return True

    def preview_noise(self) -> bool:
        """Preview active Noise parameters cleanly from committed working image."""
        self._noise_timer.stop()
        res = self._run_noise_impl(commit=False, force_async=False)
        return bool(res) if not isinstance(res, int) else True

    def preview_noise_async(self) -> int | None:
        """Execute Noise preview on background thread pool with stale-token cancellation."""
        self._noise_timer.stop()
        res = self._run_noise_impl(commit=False, force_async=True)
        return res if isinstance(res, int) else None

    def resample_noise(self) -> None:
        """Switch to a fresh random seed while keeping current parameters and refresh preview."""
        self._noise_timer.stop()
        new_seed = generate_random_seed()
        self._noise_preview_seed = new_seed
        self.noise_seed_spin.blockSignals(True)
        self.noise_seed_spin.setValue(new_seed)
        self.noise_seed_spin.blockSignals(False)
        self._noise_preview_cache = None
        if self.document.has_image():
            self.preview_noise()

    def apply_noise(self) -> bool:
        """Commit Noise onto EditorDocument history (matching displayed preview identically)."""
        self._noise_timer.stop()
        res = self._run_noise_impl(commit=True, force_async=False)
        return bool(res) if not isinstance(res, int) else True

    def cancel_noise_preview(self) -> bool:
        """Discard uncommitted Noise preview without altering parameters or history."""
        self._noise_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        self._noise_preview_active = False
        self._noise_preview_cache = None
        had = self.document.cancel_preview()
        if had:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit("Cancelled Noise preview.")
        return had

    def reset_noise_controls(self) -> None:
        """Restore Noise parameters to clean defaults and clear any active Noise preview."""
        self._noise_timer.stop()
        d = _NOISE_DEFAULT_PARAMS
        pairs = (
            (self.noise_gauss_mean_slider, self.noise_gauss_mean_spin, int(round(d.mean)), d.mean),
            (self.noise_gauss_sigma_slider, self.noise_gauss_sigma_spin, int(round(d.sigma * 10)), d.sigma),
            (self.noise_sp_density_slider, self.noise_sp_density_spin, int(round(d.density * 100)), d.density),
            (self.noise_sp_ratio_slider, self.noise_sp_ratio_spin, int(round(d.salt_ratio * 100)), d.salt_ratio),
            (self.noise_uni_low_slider, self.noise_uni_low_spin, int(round(d.low)), d.low),
            (self.noise_uni_high_slider, self.noise_uni_high_spin, int(round(d.high)), d.high),
            (self.noise_speckle_sigma_slider, self.noise_speckle_sigma_spin, int(round(d.speckle_sigma * 100)), d.speckle_sigma),
        )
        for slider, spin, s_val, sp_val in pairs:
            slider.blockSignals(True)
            spin.blockSignals(True)
            slider.setValue(s_val)
            spin.setValue(sp_val)
            slider.blockSignals(False)
            spin.blockSignals(False)
        self._sync_noise_ui_metadata()
        self.cancel_noise_preview()

    # ------------------------------------------------------------------
    # Existing 25 PixelLab Operations Browser & Async Execution
    # ------------------------------------------------------------------
    def _on_op_details_toggled(self, expanded: bool) -> None:
        self.btn_toggle_op_details.setText(
            "Formula && Kernel Details \u25be" if expanded else "Formula && Kernel Details \u25b8"
        )
        self.op_details_box.setVisible(expanded)

    def select_operation(self, tool_id: str, *, switch_tab: bool = True) -> None:
        """Select any of the 33 Classic Processing operations with full Dashboard parity in Editor."""
        get_editor_operation(tool_id)
        changed = str(tool_id) != self._current_tool_id
        if changed and self._active_rail_tool == "ops":
            self._clear_uncommitted_preview_only()
        self._current_tool_id = str(tool_id)
        if changed or self._populated_tool_id != self._current_tool_id:
            self._populate_operation_params(self._current_tool_id)
        self._sync_op_compatibility_ui()
        self.select_tool("ops", switch_tab=switch_tab)

    def open_operation_detail(self, tool_id: str, *, switch_tab: bool = True) -> None:
        """Backward-compatible alias for :meth:`select_operation`."""
        self.select_operation(tool_id, switch_tab=switch_tab)

    @property
    def current_operation_id(self) -> str:
        """Return the Editor ``tool_id`` currently configured in the Tool Inspector."""
        return self._current_tool_id

    def _clear_op_params_layout(self) -> None:
        self._param_widgets.clear()
        while self.op_params_layout.count():
            item = self.op_params_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _populate_operation_params(self, tool_id: str) -> None:
        self._clear_op_params_layout()
        self._populated_tool_id = str(tool_id)
        spec = get_editor_operation(tool_id)
        if not spec.params:
            lbl = QLabel("Fixed academic formula / kernel — no user parameters required.")
            lbl.setObjectName("MutedText")
            lbl.setWordWrap(True)
            self.op_params_layout.addWidget(lbl)
        else:
            for p in spec.params:
                if p.kind == "bool":
                    chk = QCheckBox(p.label)
                    chk.setChecked(bool(p.default))
                    chk.setToolTip(p.tooltip)
                    if tool_id == "ideal_low_pass_dft" and p.name == "preserve_color":
                        chk.toggled.connect(lambda _c: self._sync_op_compatibility_ui())
                    chk.toggled.connect(self._on_op_param_changed)
                    self.op_params_layout.addWidget(chk)
                    self._param_widgets[p.name] = (p, chk)
                elif p.kind == "choice":
                    lbl = QLabel(f"{p.label}:")
                    lbl.setToolTip(p.tooltip)
                    self.op_params_layout.addWidget(lbl)
                    combo = QComboBox()
                    combo.setMinimumWidth(0)
                    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                    combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                    combo.setToolTip(p.tooltip)
                    for text, data in p.choices:
                        combo.addItem(text, data)
                    idx = combo.findData(p.default)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                    combo.currentIndexChanged.connect(self._on_op_param_changed)
                    self.op_params_layout.addWidget(combo)
                    self._param_widgets[p.name] = (p, combo)
                elif p.kind == "int":
                    if tool_id == "ideal_low_pass_dft" and p.name == "cutoff_radius":
                        hdr = QHBoxLayout()
                        lbl = QLabel(f"{p.label}:")
                        lbl.setToolTip(p.tooltip)
                        hdr.addWidget(lbl)
                        spin = QSpinBox()
                        spin.setRange(int(p.minimum or 0), int(p.maximum or 512))
                        spin.setValue(int(p.default))
                        if p.unit:
                            spin.setSuffix(p.unit)
                        spin.setMinimumWidth(0)
                        spin.setFixedWidth(84)
                        spin.setToolTip(p.tooltip)
                        hdr.addWidget(spin)
                        wrap = QWidget()
                        wl = QVBoxLayout(wrap)
                        wl.setContentsMargins(0, 0, 0, 0)
                        wl.setSpacing(4)
                        wl.addLayout(hdr)
                        slider = QSlider(Qt.Orientation.Horizontal)
                        slider.setRange(spin.minimum(), spin.maximum())
                        slider.setValue(spin.value())
                        slider.setToolTip(p.tooltip)
                        slider.valueChanged.connect(lambda v, sp=spin: self._sync_dft_slider(sp, v))
                        spin.valueChanged.connect(lambda v, sl=slider: self._sync_dft_spin(sl, v))
                        spin.valueChanged.connect(self._on_op_param_changed)
                        wl.addWidget(slider)
                        self.op_params_layout.addWidget(wrap)
                        self._param_widgets[p.name] = (p, (spin, slider))
                    else:
                        row = QWidget()
                        rl = QHBoxLayout(row)
                        rl.setContentsMargins(0, 0, 0, 0)
                        lbl = QLabel(f"{p.label}:")
                        lbl.setToolTip(p.tooltip)
                        rl.addWidget(lbl)
                        spin = QSpinBox()
                        spin.setRange(
                            int(p.minimum if p.minimum is not None else -10000),
                            int(p.maximum if p.maximum is not None else 10000),
                        )
                        spin.setSingleStep(int(p.step))
                        spin.setValue(int(p.default))
                        if p.unit:
                            spin.setSuffix(p.unit)
                        spin.setMinimumWidth(0)
                        spin.setFixedWidth(88)
                        spin.setToolTip(p.tooltip)
                        spin.valueChanged.connect(self._on_op_param_changed)
                        rl.addWidget(spin)
                        self.op_params_layout.addWidget(row)
                        self._param_widgets[p.name] = (p, spin)
                else:  # float
                    row = QWidget()
                    rl = QHBoxLayout(row)
                    rl.setContentsMargins(0, 0, 0, 0)
                    lbl = QLabel(f"{p.label}:")
                    lbl.setToolTip(p.tooltip)
                    rl.addWidget(lbl)
                    dspin = QDoubleSpinBox()
                    dspin.setRange(
                        float(p.minimum if p.minimum is not None else -10000.0),
                        float(p.maximum if p.maximum is not None else 10000.0),
                    )
                    dspin.setSingleStep(float(p.step))
                    dspin.setDecimals(p.decimals)
                    dspin.setValue(float(p.default))
                    if p.unit:
                        dspin.setSuffix(p.unit)
                    dspin.setMinimumWidth(0)
                    dspin.setFixedWidth(92)
                    dspin.setToolTip(p.tooltip)
                    dspin.valueChanged.connect(self._on_op_param_changed)
                    rl.addWidget(dspin)
                    self.op_params_layout.addWidget(row)
                    self._param_widgets[p.name] = (p, dspin)

        self._update_op_metadata_and_bounds()
        self._sync_op_compatibility_ui()

    def _on_op_param_changed(self) -> None:
        if hasattr(self, "op_auto_preview_chk") and self.op_auto_preview_chk.isChecked() and self.document.has_image():
            self._op_auto_timer.start()

    def _sync_dft_slider(self, spin: QSpinBox, val: int) -> None:
        spin.blockSignals(True)
        spin.setValue(val)
        spin.blockSignals(False)
        if self._dft_cache.context is not None and self.document.has_image():
            self._dft_slider_timer.start()

    def _sync_dft_spin(self, slider: QSlider, val: int) -> None:
        slider.blockSignals(True)
        slider.setValue(val)
        slider.blockSignals(False)

    def _on_dft_slider_debounce(self) -> None:
        if self._current_tool_id == "ideal_low_pass_dft" and self.document.has_image():
            self._on_btn_op_preview()

    def _update_op_metadata_and_bounds(self) -> None:
        working = self.document.get_working_image()
        if working is None:
            return
        rows, cols = working.shape[:2]
        if self._current_tool_id == "image_info":
            for name in ("row", "col"):
                if name in self._param_widgets:
                    spin = self._param_widgets[name][1]
                    max_v = (rows - 1) if name == "row" else (cols - 1)
                    spin.setRange(0, max(0, max_v))
        elif self._current_tool_id == "ideal_low_pass_dft" and "cutoff_radius" in self._param_widgets:
            m, n = ideal_low_pass.compute_optimal_dft_shape(rows, cols)
            max_r = max(1, min(m, n) // 2)
            spin, slider = self._param_widgets["cutoff_radius"][1]
            spin.blockSignals(True)
            slider.blockSignals(True)
            spin.setRange(0, max_r)
            slider.setRange(0, max_r)
            cur = min(spin.value(), max_r)
            spin.setValue(cur)
            slider.setValue(cur)
            spin.blockSignals(False)
            slider.blockSignals(False)

    def _sync_op_compatibility_ui(self) -> None:
        spec = get_editor_operation(self._current_tool_id)
        cap = spec.capability
        if hasattr(self, "op_detail_category_label"):
            self.op_detail_category_label.setText(spec.category)
        self.op_selected_title.setText(spec.title)
        self.op_summary_label.setText(spec.summary)
        self.op_details_label.setText(spec.details or spec.summary)
        self.op_source_badge.setText(f"Source: {spec.source_file}")
        self.op_cap_badge.setText(cap.badge_label)
        badge_name = (
            "CapBadgeGray"
            if cap.requires_grayscale
            else ("CapBadgeConvert" if cap.tool_id == "grayscale_conversion" else "CapBadgeBoth")
        )
        self.op_cap_badge.setObjectName(badge_name)
        self.op_cap_badge.style().unpolish(self.op_cap_badge)
        self.op_cap_badge.style().polish(self.op_cap_badge)

        if spec.supports_selection:
            self.op_sel_badge.setText("Selection OK")
            self.op_sel_badge.setObjectName("SelBadgeOk")
        else:
            self.op_sel_badge.setText("Full Image Only")
            self.op_sel_badge.setObjectName("SelBadgeFull")
        self.op_sel_badge.style().unpolish(self.op_sel_badge)
        self.op_sel_badge.style().polish(self.op_sel_badge)

        working = self.document.get_working_image()
        is_color = working is not None and working.ndim == 3
        if cap.requires_grayscale and is_color:
            self.op_notice_label.setText(
                f"Input is RGB/BGR; '{spec.title}' converts luminance internally via ensure_grayscale()."
            )
            self.op_notice_label.show()
        elif self._current_tool_id == "ideal_low_pass_dft" and working is not None and working.ndim == 2:
            self.op_notice_label.setText("Grayscale input — transformed directly on single luminance channel.")
            self.op_notice_label.show()
        else:
            self.op_notice_label.hide()

        # Selection compatibility gating (synced across both Classic Commit Bar and Inspector radios)
        has_sel = self.document.selection.is_active
        can_select_scope = spec.supports_selection and has_sel
        self.scope_sel_radio.setEnabled(can_select_scope)
        self.classic_scope_sel_radio.setEnabled(can_select_scope)
        if not spec.supports_selection:
            self.scope_full_radio.setChecked(True)
            self.classic_scope_full_radio.setChecked(True)
            hint_txt = f"Full Image Only: {spec.selection_disabled_reason}"
        elif not has_sel:
            self.scope_full_radio.setChecked(True)
            self.classic_scope_full_radio.setChecked(True)
            hint_txt = "Supports Selected Region: activate Selection (M) on canvas to mask a region."
        else:
            hint_txt = "Selection active: choose Entire Image or Selected Region."
        self.op_scope_hint.setText(hint_txt)
        self.classic_scope_hint.setText(hint_txt)

        has_img = self.document.has_image()
        self.btn_op_preview.setText("Inspect" if spec.is_analysis_only else "Preview")
        self.btn_op_preview.setEnabled(has_img and not self._is_processing)
        self.btn_op_apply.setEnabled(has_img and not spec.is_analysis_only and not self._is_processing)
        self.btn_op_cancel.setEnabled(has_img and self.document.has_preview())
        self.btn_classic_apply.setEnabled(has_img and not spec.is_analysis_only and not self._is_processing)
        self.btn_classic_cancel.setEnabled(has_img and self.document.has_preview())

    def collect_operation_params(self) -> dict[str, Any]:
        """Read current dynamic parameter widget values for the active Editor operation."""
        collected: dict[str, Any] = {}
        for name, (spec, widget) in self._param_widgets.items():
            if spec.kind == "bool":
                collected[name] = bool(widget.isChecked())
            elif spec.kind == "choice":
                collected[name] = widget.currentData()
            elif spec.kind == "int":
                if isinstance(widget, tuple):
                    collected[name] = int(widget[0].value())
                else:
                    collected[name] = int(widget.value())
            else:
                collected[name] = float(widget.value())
        return collected

    def reset_operation_params(self) -> None:
        """Restore all parameter widgets of the selected operation back to original defaults."""
        for _name, (spec, widget) in self._param_widgets.items():
            if spec.kind == "bool":
                widget.setChecked(bool(spec.default))
            elif spec.kind == "choice":
                idx = widget.findData(spec.default)
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            elif spec.kind == "int":
                if isinstance(widget, tuple):
                    target = min(int(spec.default), widget[0].maximum())
                    widget[0].setValue(target)
                else:
                    widget.setValue(int(spec.default))
            else:
                widget.setValue(float(spec.default))

    def _apply_op_result(self, res: EditorOpExecutionResult, *, commit: bool) -> bool:
        spec = get_editor_operation(res.tool_id)
        self._last_op_result = res
        diag_lines = [f"{k}: {v}" for k, v in res.diagnostics.items()]
        scope_tag = "Selection" if res.used_selection else "Full"
        if res.is_analysis_only:
            self.op_diag_label.setText("\n".join(diag_lines) or "Inspection complete.")
            self.status_message.emit(f"Inspected {spec.title} ({scope_tag}).")
            return True

        label = f"{spec.title} ({scope_tag})"
        if commit:
            self.document.commit_image(res.output_image, label=label)
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self._update_op_metadata_and_bounds()
            self.document_changed.emit()
            self.status_message.emit(f"Applied {label}.")
        else:
            self.document.set_preview(res.output_image, label=label)
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit(f"Previewing {label}.")

        if diag_lines:
            self.op_diag_label.setText("\n".join(diag_lines))
        else:
            oh, ow = res.output_image.shape[:2]
            self.op_diag_label.setText(f"Output: {ow} × {oh} px · Scope: {scope_tag}")
        return True

    def _run_selected_op(self, *, commit: bool) -> bool:
        working = self.document.get_working_image()
        if working is None:
            QMessageBox.information(self, "No Image Loaded", "Open an image in Editor Studio first.")
            return False
        spec = get_editor_operation(self._current_tool_id)
        params = self.collect_operation_params()
        use_selection = (
            spec.supports_selection
            and self.scope_sel_radio.isEnabled()
            and self.scope_sel_radio.isChecked()
            and self.document.selection.is_active
        )
        sel = self.document.selection if use_selection else None
        self._active_job_token += 1
        self._set_processing_state(False)
        self.clear_error()
        try:
            with self._dft_lock:
                res = execute_editor_operation(
                    self._current_tool_id,
                    working,
                    params,
                    selection=sel,
                    dft_cache=self._dft_cache,
                    dft_source_token=self._source_token,
                )
        except Exception as exc:  # noqa: BLE001
            self.show_error(str(exc))
            QMessageBox.warning(self, f"{spec.title} Error", str(exc))
            return False
        return self._apply_op_result(res, commit=commit)

    def _run_selected_op_async(self, *, commit: bool) -> int | None:
        working = self.document.get_working_image()
        if working is None:
            return None
        spec = get_editor_operation(self._current_tool_id)
        params = self.collect_operation_params()
        use_selection = (
            spec.supports_selection
            and self.scope_sel_radio.isEnabled()
            and self.scope_sel_radio.isChecked()
            and self.document.selection.is_active
        )
        sel = self.document.selection if use_selection else None
        self._active_job_token += 1
        token = self._active_job_token
        self.clear_error()
        self._set_processing_state(True, f"Processing {spec.title}…")

        task = _EditorOpTask(
            token=token,
            commit=commit,
            tool_id=self._current_tool_id,
            image=working,
            params=params,
            selection=sel,
            dft_cache=self._dft_cache,
            dft_source_token=self._source_token,
            lock=self._dft_lock,
        )
        task.signals.finished.connect(self._on_async_op_finished)
        self._pending_tasks.append(task)
        QThreadPool.globalInstance().start(task)
        return token

    def _on_async_op_finished(
        self,
        token: int,
        commit: bool,
        res: Any,
        error_msg: str,
    ) -> None:
        self._pending_tasks = [t for t in self._pending_tasks if t._token != token]
        if token != self._active_job_token:
            return
        self._set_processing_state(False)
        if error_msg or res is None:
            self.show_error(error_msg or "Operation failed.")
            return
        self._apply_op_result(res, commit=commit)

    def _on_btn_op_preview(self) -> None:
        working = self.document.get_working_image()
        if working is not None and (working.shape[0] * working.shape[1]) >= _ASYNC_PIXEL_THRESHOLD:
            self.preview_selected_operation_async()
        else:
            self.preview_selected_operation()

    def _on_btn_op_apply(self) -> None:
        working = self.document.get_working_image()
        if working is not None and (working.shape[0] * working.shape[1]) >= _ASYNC_PIXEL_THRESHOLD:
            self._run_selected_op_async(commit=True)
        else:
            self.apply_selected_operation()

    def preview_selected_operation(self) -> bool:
        """Execute selected PixelLab operation synchronously as a non-destructive Editor preview."""
        return self._run_selected_op(commit=False)

    def preview_selected_operation_async(self) -> int | None:
        """Execute selected PixelLab operation off the UI thread with stale-result rejection."""
        return self._run_selected_op_async(commit=False)

    def apply_selected_operation(self) -> bool:
        """Execute and commit selected PixelLab operation onto EditorDocument history."""
        return self._run_selected_op(commit=True)

    # ------------------------------------------------------------------
    # Refresh & UI Synchronization
    # ------------------------------------------------------------------
    def _refresh_canvas(self, *, reset_view: bool) -> None:
        before_ref = (
            self.document.get_working_image()
            if self.document.has_preview()
            else self.document.get_original_image()
        )
        self.canvas.set_images(
            self.document.get_display_image(),
            before_ref,
            reset_view=reset_view,
        )
        self.canvas.set_selection(self.document.selection)

    def _refresh_history_panel(self) -> None:
        self.history_list.blockSignals(True)
        self.history_list.clear()
        entries = self.document.history_entries
        cur_idx = self.document.history_index
        for idx, label, is_cur in entries:
            prefix = "● " if is_cur else ("   " if idx < cur_idx else "↷ ")
            item = QListWidgetItem(f"{prefix}{idx + 1}. {label}")
            item.setData(Qt.ItemDataRole.UserRole, idx)
            if idx > cur_idx:
                item.setForeground(Qt.GlobalColor.gray)
            self.history_list.addItem(item)
            if is_cur:
                self.history_list.setCurrentItem(item)
        self.history_list.blockSignals(False)

        mem_mb = self.document.history_memory_bytes / (1024 * 1024)
        self.history_mem_label.setText(
            f"{self.document.history_count} / {EditorDocument.MAX_HISTORY} · {mem_mb:.1f} MB"
        )
        self.btn_hist_undo.setEnabled(self.document.can_undo())
        self.btn_hist_redo.setEnabled(self.document.can_redo())
        self.btn_hist_reset.setEnabled(
            self.document.has_image() and (self.document.can_undo() or self.document.has_preview())
        )

    def _sync_status_strip(self) -> None:
        display = self.document.get_display_image()
        if display is None:
            self.doc_info_label.setText("No document loaded — open an image to start editing")
            self.doc_info_label.setToolTip("")
            self.history_info_label.setText("History: 0 / 0")
            return

        h, w = display.shape[:2]
        ch = 1 if display.ndim == 2 else display.shape[2]
        mode = "GRAY" if ch == 1 else ("RGBA" if ch == 4 else "RGB")
        if self._active_rail_tool == "ops":
            tool_name = get_editor_operation(self._current_tool_id).title
        else:
            tool_name = _TOOL_LABELS.get(self._active_rail_tool, self._active_rail_tool).split(" (")[0]
        sel = self.document.selection
        sel_txt = f" · Sel {sel.width}×{sel.height}" if sel.is_active else ""
        zoom_pct = int(round(self.canvas.zoom_factor * 100))
        name = Path(self.document.source_path).name if self.document.source_path else "Buffer"
        full_text = (
            f"{name} · {w} × {h} px · {mode} · Tool: {tool_name} · "
            f"Zoom: {zoom_pct}%{sel_txt} · State: {self.document.current_label}"
        )
        self.doc_info_label.setText(f"{w}×{h} · {mode} · {tool_name} · {zoom_pct}%{sel_txt}")
        self.doc_info_label.setToolTip(full_text)
        self.history_info_label.setText(
            f"History: {self.document.history_index + 1} / {self.document.history_count}"
        )

    def _sync_ui_state(self) -> None:
        has_img = self.document.has_image()
        has_prev = self.document.has_preview()

        if not has_img:
            self.inspector_stack.setCurrentIndex(0)
        elif self._active_rail_tool == "ops":
            self.inspector_stack.setCurrentIndex(2)
        else:
            self.inspector_stack.setCurrentIndex(1)

        self.btn_undo.setEnabled(self.document.can_undo())
        self.btn_redo.setEnabled(self.document.can_redo())
        self.btn_reset.setEnabled(has_img and (self.document.can_undo() or has_prev))
        self.btn_before_after.setEnabled(has_img)
        self.btn_zoom_in.setEnabled(has_img)
        self.btn_zoom_out.setEnabled(has_img)
        self.btn_fit.setEnabled(has_img)
        self.btn_actual_size.setEnabled(has_img)
        self.btn_send_to_toolbox.setEnabled(has_img)
        self.btn_export.setEnabled(has_img)

        self.preview_banner.setVisible(has_prev)
        if has_prev:
            self.preview_label.setText(f"Previewing: {self.document.preview_label} (uncommitted)")

        for key, btn in self.tool_rail_buttons.items():
            btn.setEnabled(has_img or key == "pan")
        for btn in self.op_nav_buttons.values():
            btn.setEnabled(has_img)

        if hasattr(self, "btn_noise_preview"):
            self.btn_noise_preview.setEnabled(has_img and not self._is_processing)
            self.btn_noise_apply.setEnabled(has_img and not self._is_processing)
            self.btn_noise_cancel.setEnabled(has_img and has_prev and self._noise_preview_active)
            self.btn_noise_resample.setEnabled(has_img and not self._is_processing)
            self.btn_noise_reset.setEnabled(has_img)
            self._sync_noise_ui_metadata()

        display = self.document.get_display_image()
        if display is not None:
            dh, dw = display.shape[:2]
            dch = 1 if display.ndim == 2 else display.shape[2]
            dmode = "GRAY" if dch == 1 else ("RGBA" if dch == 4 else "RGB")
            dname = Path(self.document.source_path).name if self.document.source_path else "In-Memory Buffer"
            self.pan_doc_summary.setText(
                f"File: {dname}\nDimensions: {dw} × {dh} px\nMode: {dmode} ({dch} ch)\nState: {self.document.current_label}"
            )
            self.adj_color_gray_note.setVisible(display.ndim == 2)
            self.color_card.setEnabled(display.ndim == 3)
        else:
            self.adj_color_gray_note.hide()
            self.color_card.setEnabled(False)

        sel = self.document.selection
        if sel.shape == "ellipse":
            self.sel_ellipse_btn.blockSignals(True)
            self.sel_ellipse_btn.setChecked(True)
            self.sel_ellipse_btn.blockSignals(False)
        elif sel.shape == "rect":
            self.sel_rect_btn.blockSignals(True)
            self.sel_rect_btn.setChecked(True)
            self.sel_rect_btn.blockSignals(False)
        self.sel_feather_spin.blockSignals(True)
        self.sel_feather_spin.setValue(sel.feather_radius)
        self.sel_feather_spin.blockSignals(False)

        self.btn_invert_sel.setEnabled(has_img and sel.is_active)
        self.btn_clear_sel.setEnabled(has_img and sel.is_active)
        self.btn_use_sel_ops.setEnabled(has_img and sel.is_active)
        if sel.is_active:
            inv_str = " · Inverted" if sel.inverted else ""
            f_str = f" · Feather {sel.feather_radius}px" if sel.feather_radius > 0 else ""
            self.sel_info_label.setText(
                f"{sel.shape.upper()} ({sel.x}, {sel.y}) {sel.width}×{sel.height}{inv_str}{f_str}"
            )
        else:
            self.sel_info_label.setText("Drag on canvas to create a Rectangle or Ellipse selection.")

        self._refresh_adjustment_indicators()
        self._refresh_history_panel()
        self._sync_status_strip()
        self._sync_op_compatibility_ui()
