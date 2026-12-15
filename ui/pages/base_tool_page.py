# ============================================================
# PIXELLAB GUI: BASE TOOL WORKSPACE TEMPLATE
# SEARCH TAG: PX:GUI:BASE_TOOL_PAGE
# PURPOSE: 4-region Studio workspace with Auto Run, per-tool result caching & ComparisonCanvas.
# ============================================================
"""Base workspace page shared by all 25 individual PixelLab Studio tools."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.capabilities import get_tool_capability
from core.image_io import save_image
from core.image_state import ImageState
from ui.styles.theme import PALETTE
from ui.widgets.academic_panel import AcademicPanel
from ui.widgets.comparison_canvas import ComparisonCanvas
from ui.widgets.icons import make_icon
from ui.widgets.input_mode_bar import InputModeBar


class BaseToolPage(QWidget):
    """Consistent Studio workstation template for every PixelLab operation."""

    status_message = Signal(str)
    result_changed = Signal(bool)
    upload_requested = Signal()
    open_in_editor_requested = Signal(object, str)

    def __init__(
        self,
        tool_id: str,
        title: str,
        subtitle: str,
        source_file: str,
        image_state: ImageState,
        academic_info: dict[str, str],
        has_parameters: bool = False,
        allow_save: bool = True,
        default_save_name: str = "processed_output.png",
        processed_title: str = "Processed Output",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tool_id = tool_id
        self.title = title
        self._image_state = image_state
        self.capability = get_tool_capability(tool_id)
        self._has_parameters = has_parameters
        self._allow_save = allow_save
        self._default_save_name = default_save_name
        self._auto_run_button_label: str = "Recalculate"
        self._manual_run_button_label: str = "Run Now"
        self._run_button_label: str = self._auto_run_button_label
        self._result_image: np.ndarray | None = None
        self._last_elapsed_ms: float | None = None
        self._last_params_summary: str = academic_info.get("parameters", "Default")

        # Per-tool Auto Run & result cache state (keyed by image revision, mode, tool, params)
        self._is_active_page: bool = False
        self._editor_mode: bool = False
        self._editor_stage_widgets: list[QWidget] = []
        self._image_dirty: bool = self._image_state.has_image()
        self._last_cache_key: tuple[object, ...] | None = None
        self._execution_count: int = 0
        self._auto_run_timer = QTimer(self)
        self._auto_run_timer.setSingleShot(True)
        self._auto_run_timer.timeout.connect(self._on_auto_run_timeout)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        self.scroll_area = scroll

        container = QWidget()
        container.setMinimumWidth(0)
        scroll.setWidget(container)
        self._root = QVBoxLayout(container)
        self._root.setContentsMargins(14, 10, 14, 10)
        self._root.setSpacing(8)

        # ---- Top Tool Action Strip ----
        toolbar = QFrame()
        toolbar.setObjectName("ToolToolbar")
        toolbar.setStyleSheet("QFrame#ToolToolbar { border-radius: 10px; border: 1px solid #242B3A; }")
        header_row = QHBoxLayout(toolbar)
        header_row.setContentsMargins(12, 8, 12, 8)
        header_row.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("PageTitle")
        self._title_label.setWordWrap(True)
        self._title_label.setMinimumWidth(0)
        self._title_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        title_col.addWidget(self._title_label)

        self._source_pill = QLabel(f"Source: {source_file}")
        self._source_pill.setObjectName("SourcePill")
        self._source_pill.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        title_col.addWidget(self._source_pill)

        self._subtitle_label = QLabel(subtitle)
        self._subtitle_label.setObjectName("MutedText")
        self._subtitle_label.setWordWrap(True)
        self._subtitle_label.setMinimumWidth(0)
        self._subtitle_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        title_col.addWidget(self._subtitle_label)
        header_row.addLayout(title_col, stretch=1)

        # GUI STAGE 4: Wire Auto Run toggle, secondary Recalculate/Run Now, Reset, and Save.
        actions_row = QHBoxLayout()
        actions_row.setSpacing(6)
        actions_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.auto_run_checkbox = QCheckBox("Auto Run")
        self.auto_run_checkbox.setChecked(self._image_state.auto_run_enabled)
        self.auto_run_checkbox.setToolTip(
            "Automatically run when opening this tool or modifying inputs/parameters"
        )
        self.auto_run_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_run_checkbox.toggled.connect(self._image_state.set_auto_run_enabled)
        actions_row.addWidget(self.auto_run_checkbox)

        self.run_btn = QPushButton(self._auto_run_button_label)
        self.run_btn.setProperty("variant", "compact")
        self.run_btn.setIcon(make_icon("play", PALETTE["text_primary"], 13))
        self.run_btn.setToolTip("Execute this operation on the active source image (F5)")
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.clicked.connect(lambda: self.run_operation(auto=False))
        actions_row.addWidget(self.run_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setIcon(make_icon("reset", PALETTE["text_primary"], 14))
        self.reset_btn.setToolTip("Restore canonical default parameters")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self.reset_parameters)
        if not has_parameters:
            self.reset_btn.hide()
        actions_row.addWidget(self.reset_btn)

        self.save_btn = QPushButton("Save Result")
        self.save_btn.setIcon(make_icon("save", PALETTE["text_primary"], 14))
        self.save_btn.setToolTip("Export processed output image to disk (Ctrl+S)")
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self.save_result)
        if not allow_save:
            self.save_btn.hide()
        actions_row.addWidget(self.save_btn)

        self.open_in_editor_btn = QPushButton("Open in Editor")
        self.open_in_editor_btn.setProperty("variant", "compact")
        self.open_in_editor_btn.setIcon(make_icon("editor", PALETTE["text_primary"], 13))
        self.open_in_editor_btn.setToolTip("Copy active result (or input) into Editor Studio")
        self.open_in_editor_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_in_editor_btn.clicked.connect(self._emit_open_in_editor)
        actions_row.addWidget(self.open_in_editor_btn)

        header_row.addLayout(actions_row)
        self._root.addWidget(toolbar)

        # ---- Unified RGB / Grayscale Input Selection & Mode Bar ----
        self.input_mode_bar = InputModeBar(image_state, capability=self.capability)
        self.input_mode_bar.upload_requested.connect(self.upload_requested.emit)
        self._root.addWidget(self.input_mode_bar)

        # ---- Main Workspace Splitter: Left Canvas + Right Contextual Inspector ----
        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.setHandleWidth(6)

        # GUI STAGE 5: Build prominent Left Image Comparison Workspace.
        self.visual_container = QWidget()
        self.visual_container.setMinimumWidth(0)
        self.visual_layout = QVBoxLayout(self.visual_container)
        self.visual_layout.setContentsMargins(0, 0, 4, 0)
        self.visual_layout.setSpacing(10)

        self.comparison_canvas = ComparisonCanvas(processed_title=processed_title)
        self.original_viewer = self.comparison_canvas.original_viewer
        self.processed_viewer = self.comparison_canvas.processed_viewer
        self.comparison_canvas.inspector_toggled.connect(self.set_inspector_visible)
        self.visual_layout.addWidget(self.comparison_canvas, stretch=1)

        self.workspace_splitter.addWidget(self.visual_container)

        # GUI STAGE 6: Build Docked Right Contextual Inspector (Parameters / Academic / Diagnostics).
        self.inspector_panel = QFrame()
        self.inspector_panel.setObjectName("InspectorPanel")
        self.inspector_panel.setMinimumWidth(332)
        inspector_outer = QVBoxLayout(self.inspector_panel)
        inspector_outer.setContentsMargins(0, 0, 0, 0)
        inspector_outer.setSpacing(0)

        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName("InspectorTabs")
        self.inspector_tabs.setUsesScrollButtons(False)
        self.inspector_tabs.tabBar().setExpanding(True)

        # Tab 0: Parameters & Kernels
        params_scroll = QScrollArea()
        params_scroll.setWidgetResizable(True)
        params_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.controls_card = QFrame()
        self.controls_card.setObjectName("ControlCard")
        self.controls_card.setStyleSheet(
            "QFrame#ControlCard { border: none; background-color: transparent; }"
        )
        self.controls_card.setMinimumWidth(0)
        self.controls_layout = QVBoxLayout(self.controls_card)
        self.controls_layout.setContentsMargins(10, 10, 10, 10)
        self.controls_layout.setSpacing(8)

        ctrl_title = QLabel("Operation Controls")
        ctrl_title.setObjectName("SectionTitle")
        self.controls_layout.addWidget(ctrl_title)

        self._no_params_label = QLabel(
            "This operation runs directly with its canonical academic formulation."
        )
        self._no_params_label.setObjectName("MutedText")
        self._no_params_label.setWordWrap(True)
        self.controls_layout.addWidget(self._no_params_label)
        params_scroll.setWidget(self.controls_card)
        self.inspector_tabs.addTab(
            params_scroll,
            make_icon("sliders", PALETTE["text_secondary"], 12),
            "Parameters",
        )

        # Tab 1: Academic Concept & Formula
        academic_scroll = QScrollArea()
        academic_scroll.setWidgetResizable(True)
        academic_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.academic_panel = AcademicPanel(
            overview=academic_info["overview"],
            concept=academic_info["concept"],
            formula=academic_info["formula"],
            parameters_text=academic_info["parameters"],
            output_meaning=academic_info["output"],
        )
        self.academic_panel.setMinimumWidth(0)
        academic_scroll.setWidget(self.academic_panel)
        self.inspector_tabs.addTab(
            academic_scroll,
            make_icon("book", PALETTE["text_secondary"], 12),
            "Academic",
        )

        # Tab 2: Live Contextual Diagnostics
        diag_scroll = QScrollArea()
        diag_scroll.setWidgetResizable(True)
        diag_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        diag_widget = QWidget()
        diag_widget.setMinimumWidth(0)
        diag_widget.setStyleSheet("background-color: transparent;")
        self._diag_layout = QVBoxLayout(diag_widget)
        self._diag_layout.setContentsMargins(12, 12, 12, 12)
        self._diag_layout.setSpacing(8)
        diag_title = QLabel("Contextual Diagnostics")
        diag_title.setObjectName("SectionTitle")
        self._diag_layout.addWidget(diag_title)
        self._diag_rows_layout = QVBoxLayout()
        self._diag_rows_layout.setSpacing(6)
        self._diag_layout.addLayout(self._diag_rows_layout)
        self._diag_layout.addStretch(1)
        diag_scroll.setWidget(diag_widget)
        self.inspector_tabs.addTab(
            diag_scroll,
            make_icon("activity", PALETTE["text_secondary"], 12),
            "Diagnostics",
        )

        inspector_outer.addWidget(self.inspector_tabs)
        self.workspace_splitter.addWidget(self.inspector_panel)
        self.workspace_splitter.setStretchFactor(0, 7)
        self.workspace_splitter.setStretchFactor(1, 3)
        self.workspace_splitter.setSizes([720, 340])

        self._root.addWidget(self.workspace_splitter, stretch=1)

        self._image_state.image_changed.connect(self._handle_image_changed)
        self._image_state.auto_run_changed.connect(self._on_global_auto_run_changed)
        self._update_run_button_appearance()
        self._refresh_diagnostics("Waiting for image", include_subclass=False)
        self._sync_button_states()

    def _update_run_button_appearance(self) -> None:
        auto_on = self._image_state.auto_run_enabled
        self._run_button_label = (
            self._auto_run_button_label if auto_on else self._manual_run_button_label
        )
        self.run_btn.setText(self._run_button_label)
        variant = "compact" if auto_on else "primary"
        icon_color = PALETTE["text_primary"] if auto_on else PALETTE["accent_primary_text"]
        self.run_btn.setProperty("variant", variant)
        self.run_btn.setIcon(make_icon("play", icon_color, 13))
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)

    def _on_global_auto_run_changed(self, enabled: bool) -> None:
        if self.auto_run_checkbox.isChecked() != enabled:
            self.auto_run_checkbox.blockSignals(True)
            self.auto_run_checkbox.setChecked(enabled)
            self.auto_run_checkbox.blockSignals(False)
        self._update_run_button_appearance()
        if not enabled:
            self._auto_run_timer.stop()
            if self._image_state.has_image() and not self._has_cached_output():
                self.comparison_canvas.set_status_text("Ready (Manual)")
                self._refresh_diagnostics("Ready for manual execution", include_subclass=False)
                if self._is_active_page:
                    self.status_message.emit(f"{self.title} — Ready (manual)")
        elif self._is_active_page and self._image_state.has_image():
            self.on_page_activated()

    def configure_for_editor(self, *, on_open_image=None) -> list[QWidget]:
        """Adapt this BaseToolPage for single-canvas Editor Studio hosting against an isolated ImageState.

        Returns any operation-specific intermediate stage widgets (e.g. Binary Input,
        DFT spectra, Histogram plots) detached from ``visual_layout`` so Editor Studio
        can host them on demand in the Right Inspector without splitting the central canvas.
        """
        self._editor_mode = True
        self.open_in_editor_btn.hide()
        self.save_btn.hide()
        if on_open_image is not None:
            self.upload_requested.connect(on_open_image)
        if not self._editor_stage_widgets:
            extracted: list[QWidget] = []
            # visual_layout index 0 is comparison_canvas; any later widgets are intermediate stages
            while self.visual_layout.count() > 1:
                item = self.visual_layout.takeAt(1)
                w = item.widget() if item is not None else None
                if w is not None:
                    w.setParent(None)
                    extracted.append(w)
            self._editor_stage_widgets = extracted
        return list(self._editor_stage_widgets)

    @property
    def editor_stage_widgets(self) -> list[QWidget]:
        """Intermediate visualization widgets detached for on-demand Editor Inspector display."""
        return list(self._editor_stage_widgets)

    def set_inspector_visible(self, visible: bool) -> None:
        """Show or collapse the right-hand contextual Inspector panel."""
        self.inspector_panel.setVisible(visible)
        if self.comparison_canvas.inspector_toggle_btn.isChecked() != visible:
            self.comparison_canvas.inspector_toggle_btn.setChecked(visible)

    def clear_no_params_notice(self) -> None:
        """Hide the default no-parameter notice when subclasses add custom controls."""
        self._no_params_label.hide()

    def get_diagnostics(self) -> dict[str, str]:
        """Override in subclasses to expose tool-specific diagnostics in the Inspector."""
        return {}

    def get_parameters_signature(self) -> tuple[object, ...]:
        """Override in subclasses to return a hashable normalized tuple of parameters."""
        return ()

    def has_valid_parameters(self) -> bool:
        """Override in subclasses when intermediate parameters can be invalid (guards Auto Run)."""
        return True

    def _has_cached_output(self) -> bool:
        """Return True when this tool currently holds a valid computed result."""
        return self._result_image is not None

    def _build_cache_key(self) -> tuple[object, ...] | None:
        if not self._image_state.has_image():
            return None
        return (
            self._image_state.revision,
            self._image_state.input_mode,
            self.tool_id,
            self.get_parameters_signature(),
        )

    def is_cache_valid(self) -> bool:
        """Return ``True`` when the stored result matches active image revision, mode, and parameters."""
        key = self._build_cache_key()
        return key is not None and key == self._last_cache_key and self._has_cached_output()

    def schedule_auto_run(self, delay_ms: int = 60) -> None:
        """Schedule debounced automatic execution if active, valid, and cache is stale."""
        if (
            not self._is_active_page
            or not self._image_state.has_image()
            or not self._image_state.auto_run_enabled
        ):
            return
        if self.is_cache_valid():
            self._auto_run_timer.stop()
            return
        self._auto_run_timer.start(max(0, int(delay_ms)))

    def _on_auto_run_timeout(self) -> None:
        if (
            not self._is_active_page
            or not self._image_state.has_image()
            or not self._image_state.auto_run_enabled
            or not self.has_valid_parameters()
        ):
            return
        if not self.is_cache_valid():
            self.run_operation(auto=True)

    def _flush_pending_image_change(self) -> None:
        """Apply deferred image_changed UI refresh when this page becomes active or executes."""
        if not self._image_dirty:
            return
        self._image_dirty = False
        image = self._image_state.get_image()
        self.original_viewer.set_image(image)
        self.processed_viewer.clear()
        self.on_image_changed(image)
        if image is None:
            self.comparison_canvas.set_status_text("No image loaded")
            self._refresh_diagnostics("Waiting for image")
            self._sync_button_states()
            if self._is_active_page:
                self.status_message.emit(f"{self.title} — No image loaded")
            return
        r, c = image.shape[:2]
        self.comparison_canvas.set_status_text(
            f"Ready ({c} × {r})" if self._image_state.auto_run_enabled else f"Ready (Manual · {c} × {r})"
        )
        self._refresh_diagnostics("Ready to run")
        self._sync_button_states()
        if self._is_active_page:
            mode_txt = "ready" if self._image_state.auto_run_enabled else "ready (manual)"
            self.status_message.emit(f"{self.title} ({mode_txt}) · {c} × {r}")

    def on_page_activated(self) -> None:
        """Invoked when user navigates onto this tool page; reuses valid cache or runs once."""
        self._is_active_page = True
        self._flush_pending_image_change()
        if not self._image_state.has_image():
            self.status_message.emit(f"{self.title} — No image loaded")
            return
        if self.is_cache_valid():
            timing = (
                f" in {self._last_elapsed_ms:.1f} ms"
                if self._last_elapsed_ms is not None
                else ""
            )
            if self._image_state.auto_run_enabled:
                self.comparison_canvas.set_status_text("Cached · Auto Applied")
                self._refresh_diagnostics("Cached result reused")
                self.status_message.emit(f"{self.title} (cached · auto applied){timing}")
            else:
                self.comparison_canvas.set_status_text("Cached · Manual")
                self._refresh_diagnostics("Cached result reused")
                self.status_message.emit(f"{self.title} (cached · manual){timing}")
            self._sync_button_states()
            return
        if self._image_state.auto_run_enabled and self.has_valid_parameters():
            self.run_operation(auto=True)
        elif not self._image_state.auto_run_enabled:
            self.status_message.emit(f"{self.title} — Ready (manual)")

    def on_page_deactivated(self) -> None:
        """Invoked when navigating away; cancels pending debounced runs while preserving cache."""
        self._is_active_page = False
        self._auto_run_timer.stop()

    def _refresh_diagnostics(self, status_text: str, include_subclass: bool = True) -> None:
        while self._diag_rows_layout.count():
            item = self._diag_rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        src = self._image_state.get_image()
        src_dims = "—"
        color_mode = "—"
        active_input = "None"
        if src is not None:
            r, c = src.shape[:2]
            ch = 1 if src.ndim == 2 else src.shape[2]
            src_dims = f"{c} × {r} px"
            color_mode = "Grayscale (1 ch)" if ch == 1 else f"RGB / BGR ({ch} ch)"
            active_input = f"{color_mode}  [{self._image_state.source_kind}]"

        out_dims = "—"
        if self._result_image is not None:
            ro, co = self._result_image.shape[:2]
            cho = 1 if self._result_image.ndim == 2 else self._result_image.shape[2]
            out_mode = "GRAY" if cho == 1 else ("RGBA" if cho == 4 else "RGB")
            out_dims = f"{co} × {ro} px ({out_mode})"

        rows: dict[str, str] = {
            "Status": status_text,
            "Execution Mode": "Auto Run (Cached)" if self._image_state.auto_run_enabled else "Manual",
            "Active Input Mode": active_input,
            "Tool Input Support": self.capability.required_input,
            "Conversion Behavior": self.capability.conversion_behavior,
            "Input Dimensions": src_dims,
            "Input Color Mode": color_mode,
            "Output Dimensions": out_dims,
            "Execution Time": (
                f"{self._last_elapsed_ms:.1f} ms" if self._last_elapsed_ms is not None else "—"
            ),
            "Active Parameters": self.academic_panel._params_label.text(),
        }
        if include_subclass:
            rows.update(self.get_diagnostics())

        for key, val in rows.items():
            card = QFrame()
            card.setObjectName("DiagRow")
            v = QVBoxLayout(card)
            v.setContentsMargins(10, 7, 10, 7)
            v.setSpacing(2)
            k_lbl = QLabel(key.upper())
            k_lbl.setObjectName("CategoryHeader")
            k_lbl.setStyleSheet("padding: 0px;")
            v_lbl = QLabel(str(val))
            v_lbl.setObjectName("MonoValue")
            v_lbl.setWordWrap(True)
            v_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            v.addWidget(k_lbl)
            v.addWidget(v_lbl)
            self._diag_rows_layout.addWidget(card)

    def _handle_image_changed(self, image: np.ndarray | None, _path: str) -> None:
        self._auto_run_timer.stop()
        self._last_cache_key = None
        self._result_image = None
        self._last_elapsed_ms = None
        if not self._is_active_page:
            self._image_dirty = True
            return
        self._image_dirty = False
        self.original_viewer.set_image(image)
        self.processed_viewer.clear()
        self.on_image_changed(image)
        if image is None:
            self.comparison_canvas.set_status_text("No image loaded")
            self._refresh_diagnostics("Waiting for image")
            self._sync_button_states()
            return

        r, c = image.shape[:2]
        self.comparison_canvas.set_status_text(
            f"Ready ({c} × {r})" if self._image_state.auto_run_enabled else f"Ready (Manual · {c} × {r})"
        )
        self._refresh_diagnostics("Ready to run")
        self._sync_button_states()
        if (
            self._is_active_page
            and self._image_state.auto_run_enabled
            and self.has_valid_parameters()
        ):
            self.run_operation(auto=True)

    def on_image_changed(self, image: np.ndarray | None) -> None:
        """Hook for subclasses to update dynamic bounds/previews when image changes."""

    def _sync_button_states(self) -> None:
        has_img = self._image_state.has_image()
        has_res = self._result_image is not None
        self.run_btn.setEnabled(has_img)
        self.save_btn.setEnabled((not self._editor_mode) and self._allow_save and has_img and has_res)
        self.open_in_editor_btn.setEnabled((not self._editor_mode) and has_img)
        self.result_changed.emit(has_res)

    def _emit_open_in_editor(self) -> None:
        if self._result_image is not None:
            self.open_in_editor_requested.emit(
                self._result_image.copy(), f"{self.tool_id}_result.png"
            )
            return
        src = self._image_state.get_image()
        if src is not None:
            self.open_in_editor_requested.emit(
                src.copy(), self._image_state.file_path or "toolbox_input.png"
            )

    def execute_operation(self, image: np.ndarray) -> np.ndarray | None:
        """Subclasses implement processing on a copy of ``image`` and return display image."""
        raise NotImplementedError

    def run_operation(self, auto: bool = False) -> bool:
        """Execute the tool operation safely on a defensive copy of the loaded image."""
        self._flush_pending_image_change()
        # STEP 1: Fetch defensive copy of the loaded image (guard if empty).
        src = self._image_state.get_image()
        if src is None:
            if not auto:
                QMessageBox.information(
                    self,
                    "No Image Loaded",
                    "Please load an image before running this operation.",
                )
            return False

        # STEP 2: Enter explicit busy feedback state and run operation.
        self._auto_run_timer.stop()
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Processing…")
        self.comparison_canvas.set_status_text("Processing…")
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

        try:
            t0 = time.perf_counter()
            result = self.execute_operation(src)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            # STEP 2b: Report invalid inputs or runtime failures without crashing GUI.
            self._last_elapsed_ms = None
            self._last_cache_key = None
            self.comparison_canvas.set_status_text("Execution failed")
            self._refresh_diagnostics(f"Error: {exc}")
            self.status_message.emit(f"{self.title} failed: {exc}")
            if not auto:
                QMessageBox.warning(self, f"{self.title} Error", str(exc))
            return False
        finally:
            self._update_run_button_appearance()
            self.run_btn.setEnabled(self._image_state.has_image())

        # STEP 3: Store processed output copy & cache key, then refresh ImageViewer.
        self._execution_count += 1
        self._result_image = result.copy() if result is not None else None
        self._last_elapsed_ms = elapsed_ms
        self._last_cache_key = self._build_cache_key()
        if self._result_image is not None:
            self.processed_viewer.set_image(self._result_image)

        # STEP 4: Update Save button availability, Diagnostics tab, and status bar telemetry.
        status_prefix = "Auto Applied" if auto else "Done"
        self.comparison_canvas.set_status_text(f"{status_prefix} · {elapsed_ms:.1f} ms")
        self._refresh_diagnostics(
            f"{status_prefix} (run #{self._execution_count})"
        )
        self._sync_button_states()
        self.status_message.emit(
            f"{self.title} ({status_prefix.lower()}) in {elapsed_ms:.1f} ms"
        )
        return True

    def reset_parameters(self) -> None:
        """Subclasses override to restore default C++ parameter values."""

    def has_result(self) -> bool:
        """Return ``True`` when a saveable processed image is available."""
        return self._result_image is not None

    def get_result_image(self) -> np.ndarray | None:
        """Return a copy of the latest processed image if present."""
        return None if self._result_image is None else self._result_image.copy()

    def save_result_to_path(self, path: str | Path) -> Path:
        """Save the current processed result to ``path``."""
        if self._result_image is None:
            raise ValueError("No processed image available to save.")
        saved = save_image(self._result_image, path)
        self.status_message.emit(f"Saved result to {saved}")
        return saved

    def save_result(self) -> None:
        """Prompt user for a destination path and save the processed image."""
        if self._result_image is None:
            QMessageBox.information(
                self,
                "Nothing to Save",
                "Run the operation first to generate a processed image.",
            )
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Save {self.title} Result",
            self._default_save_name,
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not file_path:
            return
        try:
            self.save_result_to_path(file_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save Error", str(exc))
