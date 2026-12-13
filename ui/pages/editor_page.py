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
from editor import basic_edits
from editor.document import EditorDocument
from editor.operation_adapter import (
    EDITOR_CATEGORY_ORDER,
    DFTCacheSlot,
    EditorOpExecutionResult,
    ParamSpec,
    execute_editor_operation,
    get_editor_operation,
    list_operations_by_category,
    search_editor_operations,
)
from editor.selection import SelectionShape, SelectionState
from operations.frequency_domain import ideal_low_pass
from ui.editor.editor_canvas import CanvasTool, EditorCanvas
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon

_TOOL_LABELS: dict[str, str] = {
    "pan": "Move / Pan (V)",
    "select": "Selection (M)",
    "crop": "Crop (C)",
    "rotate": "Rotate (R)",
    "flip": "Flip (F)",
    "resize": "Resize (S)",
    "adjust": "Adjustments (A)",
    "ops": "PixelLab Ops (P)",
}

_TOOL_STACK_INDEX: dict[str, int] = {
    "pan": 0,
    "crop": 1,
    "rotate": 2,
    "flip": 3,
    "resize": 4,
    "select": 5,
}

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


class EditorStudioPage(QWidget):
    """Independent interactive Editor Studio preserving document isolation from the Toolbox."""

    status_message = Signal(str)
    send_to_toolbox_requested = Signal(object, str)
    document_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document = EditorDocument()
        self._dft_cache = DFTCacheSlot()
        self._dft_lock = threading.Lock()
        self._source_token: int = 0
        self._active_job_token: int = 0
        self._is_processing: bool = False
        self._last_op_result: EditorOpExecutionResult | None = None
        self._current_tool_id: str = "traditional_filter"
        self._active_rail_tool: str = "pan"
        self._param_widgets: dict[str, tuple[ParamSpec, Any]] = {}
        self._adj_controls: dict[str, tuple[QSlider, Any, float]] = {}
        self._adj_labels: dict[str, QLabel] = {}
        self._adj_reset_btns: dict[str, QPushButton] = {}
        self._pending_tasks: list[_EditorOpTask] = []

        self._adj_timer = QTimer(self)
        self._adj_timer.setSingleShot(True)
        self._adj_timer.setInterval(40)
        self._adj_timer.timeout.connect(self._run_adjustment_preview)

        self._dft_slider_timer = QTimer(self)
        self._dft_slider_timer.setSingleShot(True)
        self._dft_slider_timer.setInterval(35)
        self._dft_slider_timer.timeout.connect(self._on_dft_slider_debounce)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_toolbar())

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        body_row.addWidget(self._build_left_tool_rail())

        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.setHandleWidth(6)

        self.workspace_splitter.addWidget(self._build_center_area())
        self.workspace_splitter.addWidget(self._build_right_inspector())
        self.workspace_splitter.setStretchFactor(0, 7)
        self.workspace_splitter.setStretchFactor(1, 3)
        self.workspace_splitter.setSizes([640, 336])

        body_row.addWidget(self.workspace_splitter, stretch=1)
        root.addLayout(body_row, stretch=1)

        self._register_editor_shortcuts()
        self._sync_ui_state()
        self._populate_operation_params(self._current_tool_id)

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
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(5)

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

        self.btn_reset = _mk_btn("Reset All", "reset", "Reset entire working image back to original uploaded image")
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
        self.zoom_label.setFixedWidth(48)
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

        # Handoff & Export group
        self.btn_send_to_toolbox = _mk_btn(
            "Send to Toolbox",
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
        return bar

    def _build_left_tool_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("Sidebar")
        rail.setFixedWidth(50)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(7, 10, 7, 10)
        layout.setSpacing(5)

        self.tool_rail_group = QButtonGroup(self)
        self.tool_rail_group.setExclusive(True)
        self.tool_rail_buttons: dict[str, QPushButton] = {}

        groups: tuple[tuple[tuple[str, str, str], ...], ...] = (
            (
                ("pan", "hand", "Move / Pan Canvas (V)"),
                ("select", "select_rect", "Selection Mask — Rectangle / Ellipse (M)"),
            ),
            (
                ("crop", "crop", "Crop Frame (C)"),
                ("rotate", "rotate_cw", "Rotate Image (R)"),
                ("flip", "flip_h", "Flip Horizontal / Vertical (F)"),
                ("resize", "resize", "Resize Dimensions (S)"),
            ),
            (
                ("adjust", "sliders", "Light & Color Adjustments (A)"),
                ("ops", "basics", "PixelLab 25 Academic Operations (P)"),
            ),
        )
        btn_idx = 0
        for g_idx, group in enumerate(groups):
            if g_idx > 0:
                layout.addWidget(self._hsep())
            for key, icon_name, tip in group:
                btn = QPushButton()
                btn.setProperty("variant", "segment")
                btn.setCheckable(True)
                btn.setChecked(key == "pan")
                btn.setFixedSize(36, 36)
                btn.setIcon(make_icon(icon_name, PALETTE["text_primary"], 16))
                btn.setToolTip(tip)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                self.tool_rail_group.addButton(btn, btn_idx)
                self.tool_rail_buttons[key] = btn
                btn.clicked.connect(lambda _chk=False, k=key: self._on_left_tool_selected(k))
                layout.addWidget(btn)
                btn_idx += 1

        layout.addStretch(1)
        return rail

    def _build_center_area(self) -> QWidget:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(6)

        # Inline non-blocking error banner (shown only on failure until dismissed)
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
        layout.addWidget(self.error_banner)

        # Uncommitted Preview Confirmation Bar
        self.preview_banner = QFrame()
        self.preview_banner.setObjectName("WorkflowBar")
        p_layout = QHBoxLayout(self.preview_banner)
        p_layout.setContentsMargins(10, 6, 10, 6)
        p_layout.setSpacing(8)
        self.preview_label = QLabel("Previewing uncommitted change")
        self.preview_label.setStyleSheet("color: #93C5FD; font-weight: 600;")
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
            self._build_operations_tab(),
            make_icon("basics", PALETTE["text_secondary"], 12),
            "Ops",
        )
        self.inspector_tabs.addTab(
            self._build_history_tab(),
            make_icon("history", PALETTE["text_secondary"], 12),
            "History",
        )
        self.inspector_tabs.currentChanged.connect(self._on_inspector_tab_changed)

        self.inspector_stack.addWidget(self.inspector_tabs)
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
            "Open an image to unlock contextual tools:\n\n"
            "1. Transform — Pan, Crop, Rotate, Flip, Resize\n"
            "2. Adjustments — Live Light & Color tuning\n"
            "3. PixelLab Ops — All 25 classic algorithms\n"
            "4. History — Step list, Undo, Redo & Export"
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

        self.tool_props_stack = QStackedWidget()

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
        self.btn_quick_ops = QPushButton("PixelLab Ops (P)")
        for b, target in (
            (self.btn_quick_crop, "crop"),
            (self.btn_quick_rotate, "rotate"),
            (self.btn_quick_adjust, "adjust"),
            (self.btn_quick_ops, "ops"),
        ):
            b.setProperty("variant", "compact")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _chk=False, t=target: self._on_left_tool_selected(t))
        q_grid.addWidget(self.btn_quick_crop, 0, 0)
        q_grid.addWidget(self.btn_quick_rotate, 0, 1)
        q_grid.addWidget(self.btn_quick_adjust, 1, 0)
        q_grid.addWidget(self.btn_quick_ops, 1, 1)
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

        flip_note = QLabel("Uses operations.geometry.flipping cleanly and pushes a committed step to History.")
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

        self.btn_use_sel_ops = QPushButton("Process Selection in PixelLab Ops →")
        self.btn_use_sel_ops.setProperty("variant", "compact")
        self.btn_use_sel_ops.clicked.connect(self._jump_to_selection_ops)
        s_lay.addWidget(self.btn_use_sel_ops)
        s_lay.addStretch(1)
        self.tool_props_stack.addWidget(sel_card)

        layout.addWidget(self.tool_props_stack)
        layout.addStretch(1)
        return self._wrap_tab_scroll(container)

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

    def _build_operations_tab(self) -> QScrollArea:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 8, 4, 12)
        layout.setSpacing(8)

        # ---- 1. Search + Category + Operation Browser ----
        sel_card = QFrame()
        sel_card.setObjectName("MatrixCell")
        c_lay = QVBoxLayout(sel_card)
        c_lay.setContentsMargins(10, 8, 10, 8)
        c_lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr = QLabel("PIXELLAB OPERATIONS (25)")
        hdr.setObjectName("CategoryHeader")
        hdr.setStyleSheet("padding: 0px;")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.op_match_label = QLabel("25 tools")
        self.op_match_label.setObjectName("MutedText")
        hdr_row.addWidget(self.op_match_label)
        c_lay.addLayout(hdr_row)

        self.op_search_input = QLineEdit()
        self.op_search_input.setObjectName("PaletteSearch")
        self.op_search_input.setPlaceholderText("Search 25 ops (e.g. sobel, dft, clahe)…")
        self.op_search_input.setClearButtonEnabled(True)
        self.op_search_input.textChanged.connect(self._on_op_search_changed)
        c_lay.addWidget(self.op_search_input)

        c_lay.addWidget(QLabel("Category:"))
        self.op_category_combo = QComboBox()
        for cat in EDITOR_CATEGORY_ORDER:
            self.op_category_combo.addItem(cat, cat)
        self.op_category_combo.currentIndexChanged.connect(self._on_op_category_changed)
        c_lay.addWidget(self.op_category_combo)

        c_lay.addWidget(QLabel("Operation:"))
        self.op_combo = QComboBox()
        self.op_combo.currentIndexChanged.connect(self._on_op_selected)
        c_lay.addWidget(self.op_combo)

        self.op_summary_label = QLabel("")
        self.op_summary_label.setObjectName("MutedText")
        self.op_summary_label.setWordWrap(True)
        self.op_summary_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        c_lay.addWidget(self.op_summary_label)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(5)
        self.op_cap_badge = QLabel("RGB + Grayscale")
        self.op_cap_badge.setObjectName("CapBadgeBoth")
        badge_row.addWidget(self.op_cap_badge)
        self.op_source_badge = QLabel("Source")
        self.op_source_badge.setObjectName("SourceBadge")
        badge_row.addWidget(self.op_source_badge)
        badge_row.addStretch(1)
        c_lay.addLayout(badge_row)

        self.btn_toggle_op_details = QPushButton("Formula && Kernel Details ▸")
        self.btn_toggle_op_details.setProperty("variant", "ghost")
        self.btn_toggle_op_details.setCheckable(True)
        self.btn_toggle_op_details.toggled.connect(self._on_op_details_toggled)
        c_lay.addWidget(self.btn_toggle_op_details)

        self.op_details_box = QFrame()
        self.op_details_box.setObjectName("FormulaBox")
        db_lay = QVBoxLayout(self.op_details_box)
        db_lay.setContentsMargins(9, 7, 9, 7)
        db_lay.setSpacing(0)
        self.op_details_label = QLabel("")
        self.op_details_label.setObjectName("MonoValue")
        self.op_details_label.setWordWrap(True)
        self.op_details_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.op_details_label.setMinimumHeight(80)
        self.op_details_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        db_lay.addWidget(self.op_details_label)
        self.op_details_box.hide()
        c_lay.addWidget(self.op_details_box)

        self.op_notice_label = QLabel("")
        self.op_notice_label.setObjectName("ConversionNotice")
        self.op_notice_label.setWordWrap(True)
        self.op_notice_label.setMinimumHeight(42)
        self.op_notice_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.op_notice_label.hide()
        c_lay.addWidget(self.op_notice_label)
        layout.addWidget(sel_card)

        # ---- 2. Processing Scope (Entire Image vs Selected Region) ----
        scope_card = QFrame()
        scope_card.setObjectName("MatrixCell")
        sc_lay = QVBoxLayout(scope_card)
        sc_lay.setContentsMargins(10, 8, 10, 8)
        sc_lay.setSpacing(4)
        sc_hdr = QLabel("PROCESSING SCOPE")
        sc_hdr.setObjectName("CategoryHeader")
        sc_hdr.setStyleSheet("padding: 0px;")
        sc_lay.addWidget(sc_hdr)

        self.scope_group = QButtonGroup(self)
        self.scope_full_radio = QRadioButton("Entire Image")
        self.scope_sel_radio = QRadioButton("Selected Region")
        self.scope_full_radio.setChecked(True)
        self.scope_group.addButton(self.scope_full_radio, 0)
        self.scope_group.addButton(self.scope_sel_radio, 1)
        sc_lay.addWidget(self.scope_full_radio)
        sc_lay.addWidget(self.scope_sel_radio)

        self.op_scope_hint = QLabel("")
        self.op_scope_hint.setObjectName("MutedText")
        self.op_scope_hint.setWordWrap(True)
        sc_lay.addWidget(self.op_scope_hint)
        layout.addWidget(scope_card)

        # ---- 3. Dynamic Operation Parameters & Actions ----
        params_card = QFrame()
        params_card.setObjectName("MatrixCell")
        p_lay = QVBoxLayout(params_card)
        p_lay.setContentsMargins(10, 8, 10, 8)
        p_lay.setSpacing(6)
        p_hdr = QLabel("PARAMETERS & ACTIONS")
        p_hdr.setObjectName("CategoryHeader")
        p_hdr.setStyleSheet("padding: 0px;")
        p_lay.addWidget(p_hdr)

        self.op_params_layout = QVBoxLayout()
        self.op_params_layout.setSpacing(6)
        p_lay.addLayout(self.op_params_layout)

        act_grid = QGridLayout()
        act_grid.setSpacing(6)
        self.btn_op_preview = QPushButton("Preview")
        self.btn_op_preview.setProperty("variant", "compact")
        self.btn_op_preview.setIcon(make_icon("play", PALETTE["text_primary"], 13))
        self.btn_op_preview.clicked.connect(self._on_btn_op_preview)

        self.btn_op_apply = QPushButton("Apply")
        self.btn_op_apply.setProperty("variant", "primary")
        self.btn_op_apply.setIcon(make_icon("check", PALETTE["accent_primary_text"], 13))
        self.btn_op_apply.clicked.connect(self._on_btn_op_apply)

        self.btn_op_cancel = QPushButton("Cancel")
        self.btn_op_cancel.setProperty("variant", "compact")
        self.btn_op_cancel.clicked.connect(self.cancel_preview)

        self.btn_op_reset_params = QPushButton("Reset Params")
        self.btn_op_reset_params.setProperty("variant", "compact")
        self.btn_op_reset_params.clicked.connect(self.reset_operation_params)

        for b in (self.btn_op_preview, self.btn_op_apply, self.btn_op_cancel, self.btn_op_reset_params):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        act_grid.addWidget(self.btn_op_preview, 0, 0)
        act_grid.addWidget(self.btn_op_apply, 0, 1)
        act_grid.addWidget(self.btn_op_cancel, 1, 0)
        act_grid.addWidget(self.btn_op_reset_params, 1, 1)
        p_lay.addLayout(act_grid)
        layout.addWidget(params_card)

        # ---- 4. Diagnostics Readout ----
        diag_card = QFrame()
        diag_card.setObjectName("MatrixCell")
        d_lay = QVBoxLayout(diag_card)
        d_lay.setContentsMargins(10, 8, 10, 8)
        d_lay.setSpacing(4)
        d_hdr = QLabel("OPERATION READOUT")
        d_hdr.setObjectName("CategoryHeader")
        d_hdr.setStyleSheet("padding: 0px;")
        d_lay.addWidget(d_hdr)
        self.op_diag_label = QLabel("Select an operation and click Preview or Apply.")
        self.op_diag_label.setObjectName("MonoValue")
        self.op_diag_label.setWordWrap(True)
        d_lay.addWidget(self.op_diag_label)
        layout.addWidget(diag_card)
        layout.addStretch(1)

        self._populate_op_combo("Smoothing Filters", select_tool_id="traditional_filter")
        return self._wrap_tab_scroll(container)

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
        self.btn_hist_reset = QPushButton("Reset Original")
        self.btn_hist_reset.setProperty("variant", "compact")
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
        self.btn_op_preview.setEnabled(not busy and self.document.has_image())
        self.btn_op_apply.setEnabled(
            not busy and self.document.has_image() and not get_editor_operation(self._current_tool_id).is_analysis_only
        )

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Stop Editor Studio timers, invalidate pending jobs, and wait for background workers."""
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        self.clear_error()
        self.document.load_image(image, source_path=source_label)
        self._dft_cache = DFTCacheSlot()
        self._source_token += 1
        self._last_op_result = None
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        self._sync_resize_spinboxes_from_doc()
        self._on_left_tool_selected("pan", switch_tab=True)
        self._refresh_canvas(reset_view=True)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        had_preview = self.document.has_preview()
        ok = self.document.undo()
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        had_preview = self.document.has_preview()
        ok = self.document.redo()
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        had_preview = self.document.has_preview()
        ok = self.document.jump_to_history(index)
        if ok:
            self._invalidate_dft_cache()
            self._sync_resize_spinboxes_from_doc()
            self._refresh_canvas(reset_view=False)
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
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
        self._adj_timer.stop()
        self._dft_slider_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        if not self.document.has_preview():
            return False
        lbl = self.document.preview_label
        self.document.commit_preview()
        self._invalidate_dft_cache()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        self._sync_resize_spinboxes_from_doc()
        self._refresh_canvas(reset_view=False)
        self._sync_ui_state()
        self._update_op_metadata_and_bounds()
        self.document_changed.emit()
        self.status_message.emit(f"Applied: {lbl}")
        return True

    def cancel_preview(self) -> bool:
        """Discard uncommitted preview and restore committed working image cleanly."""
        self._adj_timer.stop()
        self._active_job_token += 1
        self._set_processing_state(False)
        had = self.document.cancel_preview()
        self.reset_adjustment_sliders(trigger_preview=False)
        self._sync_free_rotate_controls(0.0)
        if had:
            self._refresh_canvas(reset_view=False)
            self._sync_ui_state()
            self.status_message.emit("Cancelled preview.")
        return had

    def _invalidate_dft_cache(self) -> None:
        self._dft_cache = DFTCacheSlot()
        self._source_token += 1

    # ------------------------------------------------------------------
    # Contextual Tool Rail, Transform & Crop Controls
    # ------------------------------------------------------------------
    def _on_left_tool_selected(self, key: str, *, switch_tab: bool = True) -> None:
        self._active_rail_tool = key
        if key in self.tool_rail_buttons:
            self.tool_rail_buttons[key].setChecked(True)

        canvas_mode: CanvasTool = key if key in ("pan", "crop", "select") else "pan"  # type: ignore[assignment]
        self.canvas.set_tool_mode(canvas_mode)

        if key in _TOOL_STACK_INDEX:
            self.tool_props_stack.setCurrentIndex(_TOOL_STACK_INDEX[key])
            if switch_tab:
                self.inspector_tabs.setCurrentIndex(0)
        elif key == "adjust" and switch_tab:
            self.inspector_tabs.setCurrentIndex(1)
        elif key == "ops" and switch_tab:
            self.inspector_tabs.setCurrentIndex(2)
        self._sync_status_strip()

    def _on_inspector_tab_changed(self, idx: int) -> None:
        if idx == 1 and self._active_rail_tool != "adjust":
            self._active_rail_tool = "adjust"
            self.tool_rail_buttons["adjust"].setChecked(True)
            self.canvas.set_tool_mode("pan")
        elif idx == 2 and self._active_rail_tool != "ops":
            self._active_rail_tool = "ops"
            self.tool_rail_buttons["ops"].setChecked(True)
            self.canvas.set_tool_mode("pan")
        self._sync_status_strip()

    def _on_before_after_toggled(self, checked: bool) -> None:
        self.canvas.set_before_after_enabled(checked)

    def _on_canvas_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"{int(round(zoom * 100))}%")
        self._sync_status_strip()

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
        self._on_left_tool_selected("select")

    def _on_canvas_selection_changed(self, sel: SelectionState) -> None:
        clamped = self.document.set_selection(sel)
        self.canvas.set_selection(clamped)
        if not self.current_adjustments().is_identity():
            self._run_adjustment_preview()
        else:
            self._sync_ui_state()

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
        if not self.current_adjustments().is_identity():
            self._run_adjustment_preview()
        else:
            self._sync_ui_state()

    def invert_selection(self) -> None:
        """Invert active selection mask cleanly."""
        sel = self.document.invert_selection()
        self.canvas.set_selection(sel)
        if not self.current_adjustments().is_identity():
            self._run_adjustment_preview()
        else:
            self._sync_ui_state()

    def clear_selection(self) -> None:
        """Remove active selection and revert scope to Entire Image."""
        self.document.clear_selection()
        self.canvas.set_selection(self.document.selection)
        self.scope_full_radio.setChecked(True)
        if not self.current_adjustments().is_identity():
            self._run_adjustment_preview()
        else:
            self._sync_ui_state()

    def _jump_to_selection_ops(self) -> None:
        self.inspector_tabs.setCurrentIndex(2)
        if self.scope_sel_radio.isEnabled():
            self.scope_sel_radio.setChecked(True)

    # ------------------------------------------------------------------
    # Existing 25 PixelLab Operations Browser & Async Execution
    # ------------------------------------------------------------------
    def _on_op_search_changed(self, query: str) -> None:
        q = query.strip()
        if not q:
            self.op_category_combo.setEnabled(True)
            cat = str(self.op_category_combo.currentData())
            self._populate_op_combo(cat, select_tool_id=self._current_tool_id)
            self.op_match_label.setText("25 tools")
            return

        self.op_category_combo.setEnabled(False)
        matches = search_editor_operations(q)
        self.op_match_label.setText(f"{len(matches)} match" + ("" if len(matches) == 1 else "es"))
        self.op_combo.blockSignals(True)
        self.op_combo.clear()
        for spec in matches:
            self.op_combo.addItem(f"{spec.title}", spec.tool_id)
        self.op_combo.blockSignals(False)
        if self.op_combo.count() > 0:
            idx = self.op_combo.findData(self._current_tool_id)
            self.op_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self._on_op_selected()

    def _populate_op_combo(self, category: str, select_tool_id: str | None = None) -> None:
        grouped = list_operations_by_category()
        ops = grouped.get(category, [])
        self.op_combo.blockSignals(True)
        self.op_combo.clear()
        for spec in ops:
            self.op_combo.addItem(spec.title, spec.tool_id)
        if select_tool_id:
            idx = self.op_combo.findData(select_tool_id)
            if idx >= 0:
                self.op_combo.setCurrentIndex(idx)
        self.op_combo.blockSignals(False)
        if self.op_combo.count() > 0:
            self._on_op_selected()

    def _on_op_category_changed(self) -> None:
        if self.op_search_input.text().strip():
            self.op_search_input.blockSignals(True)
            self.op_search_input.clear()
            self.op_search_input.blockSignals(False)
            self.op_match_label.setText("25 tools")
        cat = str(self.op_category_combo.currentData())
        self._populate_op_combo(cat)

    def _on_op_details_toggled(self, expanded: bool) -> None:
        self.btn_toggle_op_details.setText(
            "Formula && Kernel Details ▾" if expanded else "Formula && Kernel Details ▸"
        )
        self.op_details_box.setVisible(expanded)

    def _on_op_selected(self) -> None:
        tid = self.op_combo.currentData()
        if not tid:
            return
        self._current_tool_id = str(tid)
        spec = get_editor_operation(self._current_tool_id)
        if self.op_search_input.text().strip():
            cat_idx = self.op_category_combo.findData(spec.category)
            if cat_idx >= 0:
                self.op_category_combo.blockSignals(True)
                self.op_category_combo.setCurrentIndex(cat_idx)
                self.op_category_combo.blockSignals(False)
        self._populate_operation_params(self._current_tool_id)
        self._sync_op_compatibility_ui()

    def select_operation(self, tool_id: str, *, switch_tab: bool = True) -> None:
        """Programmatically select any of the 25 existing PixelLab operations in the Editor."""
        spec = get_editor_operation(tool_id)
        self.op_search_input.blockSignals(True)
        self.op_search_input.clear()
        self.op_search_input.blockSignals(False)
        self.op_category_combo.setEnabled(True)
        self.op_match_label.setText("25 tools")
        cat_idx = self.op_category_combo.findData(spec.category)
        if cat_idx >= 0:
            self.op_category_combo.blockSignals(True)
            self.op_category_combo.setCurrentIndex(cat_idx)
            self.op_category_combo.blockSignals(False)
        self._populate_op_combo(spec.category, select_tool_id=tool_id)
        if switch_tab:
            self._on_left_tool_selected("ops", switch_tab=True)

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
                    self.op_params_layout.addWidget(chk)
                    self._param_widgets[p.name] = (p, chk)
                elif p.kind == "choice":
                    lbl = QLabel(f"{p.label}:")
                    lbl.setToolTip(p.tooltip)
                    self.op_params_layout.addWidget(lbl)
                    combo = QComboBox()
                    combo.setToolTip(p.tooltip)
                    for text, data in p.choices:
                        combo.addItem(text, data)
                    idx = combo.findData(p.default)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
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
                    rl.addWidget(dspin)
                    self.op_params_layout.addWidget(row)
                    self._param_widgets[p.name] = (p, dspin)

        self._update_op_metadata_and_bounds()
        self._sync_op_compatibility_ui()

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

        # Selection compatibility gating
        has_sel = self.document.selection.is_active
        can_select_scope = spec.supports_selection and has_sel
        self.scope_sel_radio.setEnabled(can_select_scope)
        if not spec.supports_selection:
            self.scope_full_radio.setChecked(True)
            self.op_scope_hint.setText(f"Full Image Only: {spec.selection_disabled_reason}")
        elif not has_sel:
            self.scope_full_radio.setChecked(True)
            self.op_scope_hint.setText(
                "Supports Selected Region: activate Selection (M) on canvas to mask a region."
            )
        else:
            self.op_scope_hint.setText("Selection active: choose Entire Image or Selected Region.")

        has_img = self.document.has_image()
        self.btn_op_preview.setEnabled(has_img and not self._is_processing)
        self.btn_op_apply.setEnabled(has_img and not spec.is_analysis_only and not self._is_processing)
        self.btn_op_cancel.setEnabled(has_img and self.document.has_preview())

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
        self.canvas.set_images(
            self.document.get_display_image(),
            self.document.get_original_image(),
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

        self.inspector_stack.setCurrentIndex(1 if has_img else 0)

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

        for btn in self.tool_rail_buttons.values():
            btn.setEnabled(has_img)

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
