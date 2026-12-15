# ============================================================
# PIXELLAB GUI WORKSPACE: ARABIC VEHICLE PLATE RECOGNITION
# SEARCH TAG: PX:GUI:ANPR:PAGE
# PURPOSE: Isolated desktop workspace for Arabic License Plate Detection,
#          Perspective Correction, Preprocessing Inspection, Arabic OCR,
#          Manual Selection/Correction, and Background ONNX Execution.
# ============================================================
"""Isolated Arabic Vehicle License Plate Recognition workspace page."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QFont, QFontMetrics, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from anpr.input_validator import load_and_validate_image
from anpr.models import BoundingBox, ImageMetadata, PipelineResult, PlateRecognitionResult
from anpr.pipeline import ANPRPipeline
from anpr.validator import VALIDATION_PROFILES, ValidationProfile
from core.image_io import SUPPORTED_EXTENSIONS, save_image
from ui.anpr.plate_canvas import CanvasBoxOverlay, PlateImageCanvas
from ui.styles.theme import PALETTE
from ui.widgets.icons import make_icon
from ui.widgets.image_viewer import ImageViewer


class _ANPRWorkerSignals(QObject):
    """Signals emitted by background ANPR inference and model-download workers."""

    finished = Signal(int, object, str)  # (token, PipelineResult | None, error_message)
    download_progress = Signal(str, int, int)  # (filename, downloaded, total)
    download_finished = Signal(bool, str)  # (ok, message)


class _ANPRRecognitionTask(QRunnable):
    """Execute ANPR pipeline inference off the Qt main GUI thread."""

    def __init__(
        self,
        token: int,
        pipeline: ANPRPipeline,
        image: np.ndarray,
        source_path: str,
        mode: str,
        manual_bbox: BoundingBox | None,
        enable_perspective: bool,
        cancel_event: threading.Event,
        lock: threading.Lock,
        validation_profile: ValidationProfile = "auto",
    ) -> None:
        super().__init__()
        self.signals = _ANPRWorkerSignals()
        self._token = token
        self._pipeline = pipeline
        self._image = image.copy()
        self._source_path = source_path
        self._mode = mode
        self._manual_bbox = manual_bbox
        self._enable_perspective = enable_perspective
        self._cancel_event = cancel_event
        self._lock = lock
        self._validation_profile: ValidationProfile = validation_profile

    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                self.signals.finished.emit(self._token, None, "Recognition cancelled.")
                return
            with self._lock:
                if self._cancel_event.is_set():
                    self.signals.finished.emit(self._token, None, "Recognition cancelled.")
                    return
                if self._mode == "manual" and self._manual_bbox is not None:
                    res = self._pipeline.recognize_manual_region(
                        self._image,
                        self._manual_bbox,
                        enable_perspective=self._enable_perspective,
                        validation_profile=self._validation_profile,
                    )
                elif self._mode == "direct_crop":
                    res = self._pipeline.recognize_plate_crop_directly(
                        self._image,
                        enable_perspective=self._enable_perspective,
                        validation_profile=self._validation_profile,
                    )
                else:
                    res = self._pipeline.recognize_image(
                        self._image,
                        enable_perspective=self._enable_perspective,
                        validation_profile=self._validation_profile,
                    )
                res.source_path = self._source_path
                for plate in res.plates:
                    plate.source_path = self._source_path
                try:
                    self.signals.finished.emit(self._token, res, "")
                except RuntimeError:
                    pass
        except Exception as exc:  # noqa: BLE001
            try:
                self.signals.finished.emit(self._token, None, str(exc))
            except RuntimeError:
                pass


class _ModelDownloadTask(QRunnable):
    """Background worker for user-authorized verified ONNX model installation."""

    def __init__(
        self,
        pipeline: ANPRPipeline,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.signals = _ANPRWorkerSignals()
        self._pipeline = pipeline
        self._cancel_event = cancel_event

    def run(self) -> None:
        try:
            self._pipeline.model_manager.download_missing_models(
                consent=True,
                progress_callback=lambda fn, dl, tot: self.signals.download_progress.emit(
                    fn, dl, tot
                ),
                cancel_event=self._cancel_event,
            )
            self.signals.download_finished.emit(
                True, "Verified ONNX models downloaded and SHA-256 verified."
            )
        except Exception as exc:  # noqa: BLE001
            self.signals.download_finished.emit(False, str(exc))


class PlateRecognitionPage(QWidget):
    """Dedicated PixelLab Studio workspace for Arabic Vehicle License Plate Recognition."""

    status_message = Signal(str)
    document_changed = Signal()
    recognition_completed = Signal(object)

    def __init__(
        self,
        pipeline: ANPRPipeline | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline: ANPRPipeline = pipeline or ANPRPipeline()
        self._inference_lock = threading.Lock()
        self._thread_pool = QThreadPool.globalInstance()

        self._source_image: np.ndarray | None = None
        self._image_meta: ImageMetadata | None = None
        self._pipeline_result: PipelineResult | None = None
        self._selected_plate_idx: int = 0
        self._request_token: int = 0
        self._active_cancel: threading.Event | None = None
        self._download_cancel: threading.Event | None = None
        self._pending_tasks: list[QRunnable] = []
        self._busy: bool = False
        self._updating_edit_field: bool = False
        self._full_image_info: str = "No image loaded"

        self._build_ui()
        self._refresh_model_status()
        self._sync_control_states()

    # ------------------------------------------------------------------
    # Public Properties & API
    # ------------------------------------------------------------------
    @property
    def pipeline(self) -> ANPRPipeline:
        return self._pipeline

    @property
    def current_image(self) -> np.ndarray | None:
        return self._source_image

    @property
    def current_image_path(self) -> str:
        return self._image_meta.source_path if self._image_meta is not None else ""

    @property
    def current_result(self) -> PipelineResult | None:
        return self._pipeline_result

    @property
    def is_busy(self) -> bool:
        return self._busy

    def has_image(self) -> bool:
        return self._source_image is not None

    def has_result(self) -> bool:
        return self._pipeline_result is not None

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll_area)

        container = QWidget()
        container.setMinimumWidth(0)
        self.scroll_area.setWidget(container)
        root = QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_toolbar())

        body_wrap = QWidget()
        body_wrap.setMinimumWidth(0)
        body_layout = QVBoxLayout(body_wrap)
        body_layout.setContentsMargins(14, 12, 14, 14)
        body_layout.setSpacing(10)

        # Inline status / warning / error banner
        self.banner_frame = QFrame()
        self.banner_frame.setObjectName("PlateInfoBanner")
        self.banner_frame.setVisible(False)
        banner_lay = QHBoxLayout(self.banner_frame)
        banner_lay.setContentsMargins(12, 8, 12, 8)
        banner_lay.setSpacing(8)
        self.banner_label = QLabel()
        self.banner_label.setWordWrap(True)
        self.banner_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        banner_lay.addWidget(self.banner_label, stretch=1)
        body_layout.addWidget(self.banner_frame)

        # Progress bar (hidden unless running inference or model download)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        body_layout.addWidget(self.progress_bar)

        # Main responsive splitter: Left (Canvas + Stages) | Right (Inspector)
        # Switches smoothly between Horizontal (wide/intermediate) and Vertical (narrow) viewports.
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setMinimumWidth(0)
        self.left_workspace_panel = self._build_left_workspace()
        self.right_inspector_scroll = self._build_right_inspector()
        self.main_splitter.addWidget(self.left_workspace_panel)
        self.main_splitter.addWidget(self.right_inspector_scroll)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setSizes([600, 360])
        body_layout.addWidget(self.main_splitter, stretch=1)

        root.addWidget(body_wrap, stretch=1)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        avail_w = max(0, self.scroll_area.viewport().width())
        if avail_w <= 0:
            avail_w = max(0, self.width())
        if avail_w <= 0:
            return

        # Wrap toolbar action/option rows cleanly when viewport is narrow (< 820 px)
        if hasattr(self, "_btn_bar_layout"):
            self._btn_bar_layout.setDirection(
                QBoxLayout.Direction.TopToBottom
                if avail_w < 820
                else QBoxLayout.Direction.LeftToRight
            )
        if hasattr(self, "_opts_bar_layout"):
            self._opts_bar_layout.setDirection(
                QBoxLayout.Direction.TopToBottom
                if avail_w < 780
                else QBoxLayout.Direction.LeftToRight
            )

        # Stack preview and results vertically below 820 px content width; otherwise side-by-side
        if avail_w < 820:
            if self.main_splitter.orientation() != Qt.Orientation.Vertical:
                self.main_splitter.setOrientation(Qt.Orientation.Vertical)
                self.left_workspace_panel.layout().setContentsMargins(0, 0, 0, 6)
        else:
            if self.main_splitter.orientation() != Qt.Orientation.Horizontal:
                self.main_splitter.setOrientation(Qt.Orientation.Horizontal)
                self.left_workspace_panel.layout().setContentsMargins(0, 0, 6, 0)
            right_w = max(310, min(460, int(avail_w * 0.37)))
            left_w = max(380, avail_w - right_w - 34)
            self.main_splitter.setSizes([left_w, right_w])

        # Never leave hidden horizontal scroll offset shifting left content under sidebar
        hbar = self.scroll_area.horizontalScrollBar()
        if hbar.value() != 0:
            hbar.setValue(0)
        rhbar = self.right_inspector_scroll.horizontalScrollBar()
        if rhbar.value() != 0:
            rhbar.setValue(0)
        self._sync_image_info_elided()

    def _sync_image_info_elided(self) -> None:
        if not hasattr(self, "image_info_label"):
            return
        full = self._full_image_info
        self.image_info_label.setToolTip(full)
        avail = max(120, self.image_info_label.width())
        elided = QFontMetrics(self.image_info_label.font()).elidedText(
            full, Qt.TextElideMode.ElideMiddle, avail
        )
        self.image_info_label.setText(elided)

    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("ToolToolbar")
        bar.setMinimumWidth(0)
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        # Row 1: Icon + Title + Model readiness badge + Download CTA (when missing)
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        header_icon = QLabel()
        header_icon.setFixedSize(26, 26)
        header_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_icon.setPixmap(make_icon("plate_ocr", PALETTE["accent_primary"], 22).pixmap(22, 22))
        top_row.addWidget(header_icon)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Plate OCR")
        title.setObjectName("PageTitle")
        title.setMinimumWidth(0)
        subtitle = QLabel("Arabic & English Vehicle License Plate Recognition")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        subtitle.setMinimumWidth(0)
        subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        top_row.addLayout(title_col, stretch=1)

        self.model_status_pill = QLabel("Checking models…")
        self.model_status_pill.setObjectName("StatusPill")
        self.model_status_pill.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        top_row.addWidget(self.model_status_pill)

        self.download_models_btn = QPushButton("Download Verified Models")
        self.download_models_btn.setIcon(make_icon("download", PALETTE["text_primary"], 14))
        self.download_models_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_models_btn.setVisible(False)
        self.download_models_btn.clicked.connect(self._on_download_models_clicked)
        top_row.addWidget(self.download_models_btn)
        layout.addLayout(top_row)

        # Row 2: Responsive two-group action strip (wraps to 2 rows below 820 px without clipping)
        self._btn_bar_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self._btn_bar_layout.setContentsMargins(0, 0, 0, 0)
        self._btn_bar_layout.setSpacing(6)

        primary_btns = QHBoxLayout()
        primary_btns.setContentsMargins(0, 0, 0, 0)
        primary_btns.setSpacing(6)

        self.upload_btn = QPushButton("Open Image")
        self.upload_btn.setIcon(make_icon("upload", PALETTE["text_primary"], 14))
        self.upload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.upload_btn.setToolTip("Load a vehicle or cropped plate image (Ctrl+O)")
        self.upload_btn.setMinimumWidth(0)
        self.upload_btn.clicked.connect(self.open_image_dialog)
        primary_btns.addWidget(self.upload_btn)

        self.run_btn = QPushButton("Run Recognition")
        self.run_btn.setProperty("variant", "primary")
        self.run_btn.setIcon(make_icon("play", PALETTE["accent_primary_text"], 14))
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.setToolTip("Detect plates and recognize Arabic & English text locally (F5)")
        self.run_btn.setMinimumWidth(0)
        self.run_btn.clicked.connect(self.run_recognition)
        primary_btns.addWidget(self.run_btn)

        self.manual_select_btn = QPushButton("Manual Select")
        self.manual_select_btn.setCheckable(True)
        self.manual_select_btn.setIcon(make_icon("select_rect", PALETTE["text_primary"], 14))
        self.manual_select_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.manual_select_btn.setToolTip("Drag a rectangle around a plate region manually")
        self.manual_select_btn.setMinimumWidth(0)
        self.manual_select_btn.toggled.connect(self._on_manual_mode_toggled)
        primary_btns.addWidget(self.manual_select_btn)
        primary_btns.addStretch(1)
        self._btn_bar_layout.addLayout(primary_btns, stretch=1)

        utility_btns = QHBoxLayout()
        utility_btns.setContentsMargins(0, 0, 0, 0)
        utility_btns.setSpacing(6)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.setMinimumWidth(0)
        self.cancel_btn.clicked.connect(self.cancel_recognition)
        utility_btns.addWidget(self.cancel_btn)

        self.reprocess_btn = QPushButton("Reprocess")
        self.reprocess_btn.setIcon(make_icon("rotate_cw", PALETTE["text_primary"], 14))
        self.reprocess_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reprocess_btn.setToolTip("Re-run OCR on the active/selected plate box")
        self.reprocess_btn.setMinimumWidth(0)
        self.reprocess_btn.clicked.connect(self.reprocess_selected_plate)
        utility_btns.addWidget(self.reprocess_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setIcon(make_icon("reset", PALETTE["text_primary"], 14))
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setToolTip("Clear recognition results and manual selection")
        self.reset_btn.setMinimumWidth(0)
        self.reset_btn.clicked.connect(self.reset_recognition)
        utility_btns.addWidget(self.reset_btn)

        self.export_btn = QPushButton("Export")
        self.export_btn.setIcon(make_icon("save", PALETTE["text_primary"], 14))
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.setToolTip("Export JSON recognition report and extracted plate crops")
        self.export_btn.setMinimumWidth(0)
        self.export_btn.clicked.connect(self.export_results_dialog)
        utility_btns.addWidget(self.export_btn)
        self._btn_bar_layout.addLayout(utility_btns)

        layout.addLayout(self._btn_bar_layout)

        # Row 3: Responsive pipeline options (wraps onto 2 clean rows below 780 px)
        self._opts_bar_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self._opts_bar_layout.setContentsMargins(0, 0, 0, 0)
        self._opts_bar_layout.setSpacing(10)

        chk_row = QHBoxLayout()
        chk_row.setContentsMargins(0, 0, 0, 0)
        chk_row.setSpacing(12)

        self.direct_crop_checkbox = QCheckBox("Direct Plate Crop (Full-Image Fallback)")
        self.direct_crop_checkbox.setToolTip(
            "Explicit fallback: bypass vehicle plate detector and run OCR on the full uploaded image"
        )
        self.direct_crop_checkbox.setMinimumWidth(0)
        chk_row.addWidget(self.direct_crop_checkbox)

        self.perspective_checkbox = QCheckBox("Perspective Fix")
        self.perspective_checkbox.setChecked(True)
        self.perspective_checkbox.setToolTip(
            "Apply conditional perspective/deskew correction when tilt is detected"
        )
        self.perspective_checkbox.setMinimumWidth(0)
        chk_row.addWidget(self.perspective_checkbox)
        chk_row.addStretch(1)
        self._opts_bar_layout.addLayout(chk_row)

        prof_row = QHBoxLayout()
        prof_row.setContentsMargins(0, 0, 0, 0)
        prof_row.setSpacing(8)
        prof_lbl = QLabel("Validation Profile:")
        prof_lbl.setObjectName("MutedText")
        prof_lbl.setMinimumWidth(0)
        prof_row.addWidget(prof_lbl)
        self.validation_profile_combo = QComboBox()
        self.validation_profile_combo.setMinimumWidth(0)
        self.validation_profile_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.validation_profile_combo.setMinimumContentsLength(14)
        for prof_key, prof_label in VALIDATION_PROFILES:
            self.validation_profile_combo.addItem(prof_label, prof_key)
        self.validation_profile_combo.setToolTip(
            "Choose Automatic script-based rules, Egyptian Arabic rules, International Latin, or None"
        )
        prof_row.addWidget(self.validation_profile_combo)
        prof_row.addStretch(1)
        self._opts_bar_layout.addLayout(prof_row, stretch=1)

        layout.addLayout(self._opts_bar_layout)
        return bar

    def _build_left_workspace(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(0)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        # Vehicle canvas card
        canvas_card = QFrame()
        canvas_card.setObjectName("ViewerCard")
        canvas_card.setMinimumWidth(0)
        c_lay = QVBoxLayout(canvas_card)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        lbl = QLabel("Vehicle / Input Preview & Plate Overlays")
        lbl.setObjectName("SectionTitle")
        lbl.setMinimumWidth(0)
        self.image_info_label = QLabel("No image loaded")
        self.image_info_label.setObjectName("MutedText")
        self.image_info_label.setMinimumWidth(0)
        self.image_info_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.image_info_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        head.addWidget(lbl)
        head.addWidget(self.image_info_label, stretch=1)
        c_lay.addLayout(head)

        self.canvas = PlateImageCanvas()
        self.canvas.setMinimumHeight(240)
        self.canvas.open_requested.connect(self.open_image_dialog)
        self.canvas.plate_selected.connect(self.select_plate)
        self.canvas.manual_bbox_drawn.connect(self._on_manual_bbox_drawn)
        c_lay.addWidget(self.canvas, stretch=1)
        lay.addWidget(canvas_card, stretch=2)

        # 3-stage crop/correction/preprocessed strip
        stages_card = QFrame()
        stages_card.setObjectName("SurfaceCard")
        stages_card.setMinimumWidth(0)
        s_lay = QVBoxLayout(stages_card)
        s_lay.setContentsMargins(10, 8, 10, 8)
        s_lay.setSpacing(6)

        s_head = QVBoxLayout()
        s_head.setSpacing(2)
        s_title = QLabel("Pipeline Stages")
        s_title.setObjectName("SectionTitle")
        s_title.setMinimumWidth(0)
        self.stage_meta_label = QLabel("Run recognition to inspect pipeline stages")
        self.stage_meta_label.setObjectName("MutedText")
        self.stage_meta_label.setWordWrap(True)
        self.stage_meta_label.setMinimumWidth(0)
        self.stage_meta_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
        )
        s_head.addWidget(s_title)
        s_head.addWidget(self.stage_meta_label)
        s_lay.addLayout(s_head)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.crop_viewer = ImageViewer(
            "Crop", "Waiting for plate", show_zoom_pill=False, compact_header=True
        )
        self.corrected_viewer = ImageViewer(
            "Aligned", "Waiting for plate", show_zoom_pill=False, compact_header=True
        )
        self.preprocessed_viewer = ImageViewer(
            "OCR", "Waiting for plate", show_zoom_pill=False, compact_header=True
        )
        for col_idx, v in enumerate((self.crop_viewer, self.corrected_viewer, self.preprocessed_viewer)):
            v.setMinimumWidth(0)
            v.setMinimumHeight(135)
            v.setMaximumHeight(165)
            v.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            grid.setColumnStretch(col_idx, 1)
        grid.addWidget(self.crop_viewer, 0, 0)
        grid.addWidget(self.corrected_viewer, 0, 1)
        grid.addWidget(self.preprocessed_viewer, 0, 2)
        s_lay.addLayout(grid)
        lay.addWidget(stages_card, stretch=1)

        return panel

    def _build_right_inspector(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("PlateRightInspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(0)
        self.right_inspector_scroll = scroll

        panel = QWidget()
        panel.setMinimumWidth(0)
        scroll.setWidget(panel)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 0, 4, 4)
        lay.setSpacing(10)

        # 1. Multiple Plate Selector Card
        plates_card = QFrame()
        plates_card.setObjectName("InspectorPanel")
        plates_card.setMinimumWidth(0)
        p_lay = QVBoxLayout(plates_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(6)

        p_head = QHBoxLayout()
        p_title = QLabel("Detected Plates")
        p_title.setObjectName("SectionTitle")
        p_title.setMinimumWidth(0)
        self.plate_count_pill = QLabel("0 plates")
        self.plate_count_pill.setObjectName("StatusPill")
        p_head.addWidget(p_title)
        p_head.addStretch(1)
        p_head.addWidget(self.plate_count_pill)
        p_lay.addLayout(p_head)

        self.plates_list = QListWidget()
        self.plates_list.setObjectName("PlatesList")
        self.plates_list.setMinimumWidth(0)
        self.plates_list.setMaximumHeight(110)
        self.plates_list.currentRowChanged.connect(self._on_plate_row_changed)
        p_lay.addWidget(self.plates_list)
        lay.addWidget(plates_card)

        # 2. Arabic Result & Manual Correction Card
        result_card = QFrame()
        result_card.setObjectName("InspectorPanel")
        result_card.setMinimumWidth(0)
        r_lay = QVBoxLayout(result_card)
        r_lay.setContentsMargins(12, 12, 12, 12)
        r_lay.setSpacing(8)

        r_title = QLabel("Recognized Plate")
        r_title.setObjectName("SectionTitle")
        r_title.setMinimumWidth(0)
        r_lay.addWidget(r_title)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(4)
        _pill_compact = "padding: 2px 7px; font-size: 10.5px;"
        self.script_badge = QLabel("—")
        self.script_badge.setObjectName("StatusPill")
        self.script_badge.setStyleSheet(_pill_compact)
        self.script_badge.setVisible(False)
        self.rec_status_badge = QLabel("")
        self.rec_status_badge.setObjectName("StatusPill")
        self.rec_status_badge.setStyleSheet(_pill_compact)
        self.rec_status_badge.setVisible(False)
        self.low_conf_badge = QLabel("LOW CONF")
        self.low_conf_badge.setObjectName("StatusPill")
        self.low_conf_badge.setToolTip("Low OCR or detection confidence — verify manually")
        self.low_conf_badge.setStyleSheet(
            f"color: {PALETTE['accent_amber']}; border-color: #7C5318; background-color: #271E0F; {_pill_compact}"
        )
        self.low_conf_badge.setVisible(False)
        badge_row.addWidget(self.script_badge)
        badge_row.addWidget(self.rec_status_badge)
        badge_row.addWidget(self.low_conf_badge)
        badge_row.addStretch(1)
        r_lay.addLayout(badge_row)

        # RTL Arabic display label (no manual string reversal)
        self.arabic_result_label = QLabel("—")
        self.arabic_result_label.setObjectName("PlateResultDisplay")
        self.arabic_result_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.arabic_result_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.arabic_result_label.setWordWrap(True)
        self.arabic_result_label.setMinimumWidth(0)
        self.arabic_result_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
        )
        self.arabic_result_label.setFont(QFont("Tahoma", 20, QFont.Weight.Bold))
        self.arabic_result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        r_lay.addWidget(self.arabic_result_label)

        edit_lbl = QLabel("Manual Correction (editable; preserves raw OCR)")
        edit_lbl.setObjectName("MutedText")
        edit_lbl.setWordWrap(True)
        edit_lbl.setMinimumWidth(0)
        edit_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        r_lay.addWidget(edit_lbl)

        self.edit_result_input = QLineEdit()
        self.edit_result_input.setObjectName("PlateEditInput")
        self.edit_result_input.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.edit_result_input.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.edit_result_input.setMinimumWidth(0)
        self.edit_result_input.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.edit_result_input.setFont(QFont("Tahoma", 14, QFont.Weight.Bold))
        self.edit_result_input.setPlaceholderText("أ ب ج ١٢٣٤  /  ABC 1234")
        self.edit_result_input.textChanged.connect(self._on_manual_text_edited)
        r_lay.addWidget(self.edit_result_input)

        self.edit_diff_label = QLabel("")
        self.edit_diff_label.setObjectName("MutedText")
        self.edit_diff_label.setWordWrap(True)
        self.edit_diff_label.setMinimumWidth(0)
        self.edit_diff_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.edit_diff_label.setVisible(False)
        r_lay.addWidget(self.edit_diff_label)

        # Action row: Copy + Revert
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.copy_btn = QPushButton("Copy Plate Text")
        self.copy_btn.setProperty("variant", "primary")
        self.copy_btn.setIcon(make_icon("copy", PALETTE["accent_primary_text"], 14))
        self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_btn.setMinimumWidth(0)
        self.copy_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.copy_btn.clicked.connect(self.copy_plate_text)
        act_row.addWidget(self.copy_btn, stretch=1)

        self.revert_edit_btn = QPushButton("Revert Edit")
        self.revert_edit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.revert_edit_btn.setMinimumWidth(0)
        self.revert_edit_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.revert_edit_btn.clicked.connect(self._revert_manual_edit)
        act_row.addWidget(self.revert_edit_btn, stretch=1)
        r_lay.addLayout(act_row)

        # Raw vs Normalized read-only telemetry
        self.raw_ocr_value = self._add_kv_row(r_lay, "Raw OCR Output:", "—", rtl=False)
        self.normalized_value = self._add_kv_row(r_lay, "Normalized Text:", "—", rtl=True)
        lay.addWidget(result_card)

        # 3. Confidence & Format Validation Card
        metrics_card = QFrame()
        metrics_card.setObjectName("InspectorPanel")
        metrics_card.setMinimumWidth(0)
        m_lay = QVBoxLayout(metrics_card)
        m_lay.setContentsMargins(12, 12, 12, 12)
        m_lay.setSpacing(6)

        m_title = QLabel("Detection, OCR & Format Validation")
        m_title.setObjectName("SectionTitle")
        m_title.setWordWrap(True)
        m_title.setMinimumWidth(0)
        m_lay.addWidget(m_title)

        self.det_status_value = self._add_kv_row(m_lay, "Detection Status:", "—")
        self.det_conf_value = self._add_kv_row(m_lay, "Detection Confidence:", "—")
        self.ocr_conf_value = self._add_kv_row(m_lay, "OCR Confidence:", "—")
        self.val_profile_value = self._add_kv_row(m_lay, "Validation Profile:", "—")
        self.validation_value = self._add_kv_row(m_lay, "Format Validation:", "—")
        self.rule_hint_value = self._add_kv_row(m_lay, "Matched Rule:", "—")

        char_lbl = QLabel("Character Confidences:")
        char_lbl.setObjectName("MutedText")
        char_lbl.setMinimumWidth(0)
        m_lay.addWidget(char_lbl)
        self.char_conf_label = QLabel("—")
        self.char_conf_label.setObjectName("MonoValue")
        self.char_conf_label.setWordWrap(True)
        self.char_conf_label.setMinimumWidth(0)
        self.char_conf_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        m_lay.addWidget(self.char_conf_label)

        warn_lbl = QLabel("Warnings & Diagnostics:")
        warn_lbl.setObjectName("MutedText")
        warn_lbl.setMinimumWidth(0)
        m_lay.addWidget(warn_lbl)
        self.warnings_label = QLabel("None")
        self.warnings_label.setObjectName("MutedText")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setMinimumWidth(0)
        self.warnings_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        m_lay.addWidget(self.warnings_label)

        lay.addWidget(metrics_card)
        lay.addStretch(1)
        return scroll

    @staticmethod
    def _add_kv_row(
        parent_layout: QVBoxLayout,
        key_text: str,
        initial_val: str,
        *,
        rtl: bool = False,
    ) -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(8)
        k_lbl = QLabel(key_text)
        k_lbl.setObjectName("MutedText")
        k_lbl.setMinimumWidth(0)
        k_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        v_lbl = QLabel(initial_val)
        v_lbl.setObjectName("MonoValue")
        v_lbl.setWordWrap(True)
        v_lbl.setMinimumWidth(0)
        v_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        if rtl:
            v_lbl.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        else:
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(k_lbl)
        row.addWidget(v_lbl, stretch=1)
        parent_layout.addLayout(row)
        return v_lbl

    # ------------------------------------------------------------------
    # Image Loading & Model Status
    # ------------------------------------------------------------------
    def _refresh_model_status(self) -> None:
        ready = self._pipeline.detector.is_ready() and self._pipeline.ocr_engine.is_ready()
        if ready:
            self.model_status_pill.setText("ONNX Models Ready (Offline)")
            self.model_status_pill.setStyleSheet(
                f"color: {PALETTE['accent_success']}; border-color: #1B5E42; background-color: #0E291E;"
            )
            self.download_models_btn.setVisible(False)
        else:
            st = self._pipeline.model_manager.get_status(verify_hash=True)
            any_corrupted = any(
                bool(item["present"]) and not bool(item["integrity_ok"])
                for item in st.values()
            )
            self.model_status_pill.setText(
                "Model Integrity Error" if any_corrupted else "Models Missing"
            )
            self.model_status_pill.setStyleSheet(
                f"color: {PALETTE['accent_amber']}; border-color: #7C5318; background-color: #271E0F;"
            )
            self.download_models_btn.setVisible(True)

    def open_image_dialog(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Vehicle or Plate Image",
            "",
            f"Image Files ({patterns});;All Files (*)",
        )
        if file_path:
            self.load_image_from_path(file_path)

    def load_image_from_path(self, path: str | Path) -> bool:
        try:
            image, meta = load_and_validate_image(path)
        except Exception as exc:  # noqa: BLE001
            self._show_banner(f"Failed to load image: {exc}", kind="error")
            QMessageBox.warning(self, "Image Load Error", str(exc))
            return False
        self._set_loaded_image(image, meta)
        return True

    def load_image_array(self, image: np.ndarray, label: str = "<in-memory>") -> bool:
        try:
            validated, meta = load_and_validate_image(image)
        except Exception as exc:  # noqa: BLE001
            self._show_banner(f"Invalid image buffer: {exc}", kind="error")
            return False
        meta = ImageMetadata(
            source_path=label,
            width=meta.width,
            height=meta.height,
            channels=meta.channels,
            dtype=meta.dtype,
            file_size_bytes=meta.file_size_bytes,
        )
        self._set_loaded_image(validated, meta)
        return True

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Cancel active ANPR inference/downloads and wait for background workers."""
        if self._active_cancel is not None:
            self._active_cancel.set()
        if self._download_cancel is not None:
            self._download_cancel.set()
        self._request_token += 1
        self._busy = False
        self._thread_pool.waitForDone(timeout_ms)

    def _invalidate_pending_recognition(self) -> None:
        if self._active_cancel is not None:
            self._active_cancel.set()
        self._request_token += 1
        self._busy = False
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)

    def _set_loaded_image(self, image: np.ndarray, meta: ImageMetadata) -> None:
        self._invalidate_pending_recognition()
        self._source_image = image
        self._image_meta = meta
        self._pipeline_result = None
        self._selected_plate_idx = 0
        self.manual_select_btn.setChecked(False)
        self.canvas.set_image(image)
        self._clear_result_views()

        size_kb = (
            f" · {meta.file_size_bytes / 1024.0:.1f} KB"
            if meta.file_size_bytes is not None
            else ""
        )
        fname = Path(meta.source_path).name if meta.source_path != "<in-memory>" else "In-Memory"
        info_txt = f"{fname} · {meta.width}×{meta.height} px · {meta.channels} ch{size_kb}"
        self._full_image_info = info_txt
        self._sync_image_info_elided()
        self._hide_banner()
        self._sync_control_states()
        self.document_changed.emit()
        self.status_message.emit(
            f"Plate OCR loaded {fname} ({meta.width}×{meta.height} px). Click Run Recognition."
        )

    # ------------------------------------------------------------------
    # Recognition Execution (Background QThreadPool)
    # ------------------------------------------------------------------
    def run_recognition(self) -> bool:
        """Start automatic detection + Arabic OCR (or direct crop mode) in background."""
        if self._source_image is None or self._image_meta is None:
            self._show_banner("Open a vehicle or license plate image first.", kind="info")
            return False
        if self._busy:
            return False

        if not (self._pipeline.detector.is_ready() and self._pipeline.ocr_engine.is_ready()):
            # Still allow custom injected detectors/OCR engines in tests, or report missing models
            self._refresh_model_status()

        mode = "direct_crop" if self.direct_crop_checkbox.isChecked() else "auto"
        self._start_background_task(mode=mode, manual_bbox=None)
        return True

    def run_manual_region(self, bbox: BoundingBox) -> bool:
        """Run OCR recognition on a user-selected manual plate region."""
        if self._source_image is None or self._image_meta is None:
            return False
        if self._busy:
            return False
        self.canvas.set_manual_bbox(bbox)
        self._start_background_task(mode="manual", manual_bbox=bbox)
        return True

    def reprocess_selected_plate(self) -> bool:
        """Re-run OCR on the currently selected plate box (or manual ROI)."""
        if self._source_image is None:
            return False
        manual = self.canvas.get_manual_bbox()
        if self.manual_select_btn.isChecked() and manual is not None:
            return self.run_manual_region(manual)
        plate = self._active_plate()
        if plate is not None:
            return self.run_manual_region(plate.bbox)
        return self.run_recognition()

    def _start_background_task(self, *, mode: str, manual_bbox: BoundingBox | None) -> None:
        assert self._source_image is not None and self._image_meta is not None
        self._request_token += 1
        token = self._request_token
        cancel_ev = threading.Event()
        self._active_cancel = cancel_ev
        self._busy = True
        self._hide_banner()
        self.progress_bar.setVisible(True)
        self.cancel_btn.setVisible(True)
        self._sync_control_states()

        self.status_message.emit("Running local bilingual plate recognition…")
        selected_profile: ValidationProfile = (
            self.validation_profile_combo.currentData() or "auto"
        )
        task = _ANPRRecognitionTask(
            token=token,
            pipeline=self._pipeline,
            image=self._source_image,
            source_path=self._image_meta.source_path,
            mode=mode,
            manual_bbox=manual_bbox,
            enable_perspective=self.perspective_checkbox.isChecked(),
            cancel_event=cancel_ev,
            lock=self._inference_lock,
            validation_profile=selected_profile,
        )
        task.signals.finished.connect(self._on_worker_finished)
        self._pending_tasks.append(task)
        self._thread_pool.start(task)
        return

    def cancel_recognition(self) -> None:
        if self._active_cancel is not None:
            self._active_cancel.set()
        self._request_token += 1
        self._busy = False
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)
        self._sync_control_states()
        self._show_banner("Recognition cancelled.", kind="info")

    def _on_worker_finished(self, token: int, result_obj: object, error_msg: str) -> None:
        self._pending_tasks = [
            t
            for t in self._pending_tasks
            if not (isinstance(t, _ANPRRecognitionTask) and t._token == token)
        ]
        if token != self._request_token:
            return
        self._busy = False
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)
        self._refresh_model_status()

        if error_msg:
            self._show_banner(error_msg, kind="error")
            self.status_message.emit(f"Plate recognition failed: {error_msg}")
            self._sync_control_states()
            return

        assert isinstance(result_obj, PipelineResult)
        self._pipeline_result = result_obj
        self._selected_plate_idx = 0
        self._populate_results(result_obj)
        self._sync_control_states()
        self.document_changed.emit()
        self.recognition_completed.emit(result_obj)

    def _on_manual_mode_toggled(self, checked: bool) -> None:
        self.canvas.set_manual_mode(checked)
        if checked and self.has_image():
            self._show_banner(
                "Manual Selection active: click and drag a rectangle over the license plate.",
                kind="info",
            )
        elif not checked and self.banner_frame.objectName() == "PlateInfoBanner":
            self._hide_banner()

    def _on_manual_bbox_drawn(self, bbox_obj: object) -> None:
        assert isinstance(bbox_obj, BoundingBox)
        self.manual_select_btn.setChecked(False)
        self.run_manual_region(bbox_obj)

    # ------------------------------------------------------------------
    # Model Download (Explicit User Consent Only)
    # ------------------------------------------------------------------
    def _on_download_models_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Download Verified ONNX Models",
            "Download the verified local ONNX models (~20 MB total) with SHA-256 verification?\n\n"
            "1. YOLOv9-T-384 License Plate Detector (MIT)\n"
            "2. PP-OCRv5 DBNet Text Detector (Apache-2.0)\n"
            "3. PP-OCRv5 Arabic Recognition Model (Apache-2.0)",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._busy = True
        self.progress_bar.setVisible(True)
        self._sync_control_states()
        self._show_banner("Downloading verified ONNX models…", kind="info")

        self._download_cancel = threading.Event()
        task = _ModelDownloadTask(self._pipeline, cancel_event=self._download_cancel)
        task.signals.download_progress.connect(self._on_download_progress)
        task.signals.download_finished.connect(self._on_download_finished)
        self._pending_tasks.append(task)
        self._thread_pool.start(task)

    def _on_download_progress(self, filename: str, downloaded: int, total: int) -> None:
        if total > 0:
            pct = min(100, int(downloaded * 100 / total))
            self.status_message.emit(f"Downloading {filename}: {pct}%")

    def _on_download_finished(self, ok: bool, message: str) -> None:
        self._pending_tasks = [
            t for t in self._pending_tasks if not isinstance(t, _ModelDownloadTask)
        ]
        self._download_cancel = None
        self._busy = False
        self.progress_bar.setVisible(False)
        self._refresh_model_status()
        self._sync_control_states()
        self._show_banner(message, kind="info" if ok else "error")
        self.status_message.emit(message)

    # ------------------------------------------------------------------
    # Result Population & Multi-Plate Selection
    # ------------------------------------------------------------------
    def _populate_results(self, result: PipelineResult) -> None:
        self.plates_list.blockSignals(True)
        self.plates_list.clear()

        overlays: list[CanvasBoxOverlay] = []
        for idx, plate in enumerate(result.plates):
            det_s = (
                f"{plate.detection_confidence * 100:.0f}%"
                if plate.detection_confidence is not None
                else plate.detection_source
            )
            ocr_s = (
                f"{plate.ocr_confidence * 100:.0f}%"
                if plate.ocr_confidence is not None
                else "N/A"
            )
            txt = plate.effective_text or "(empty)"
            item = QListWidgetItem(f"#{idx + 1} · {txt}  [Det: {det_s}, OCR: {ocr_s}]")
            self.plates_list.addItem(item)
            overlays.append(
                CanvasBoxOverlay(
                    index=idx,
                    bbox=plate.bbox,
                    confidence=plate.detection_confidence,
                    low_confidence=plate.low_confidence,
                    source=plate.detection_source,
                    preview_text=txt,
                )
            )

        self.plates_list.blockSignals(False)
        n = len(result.plates)
        self.plate_count_pill.setText(f"{n} plate" if n == 1 else f"{n} plates")
        self.canvas.set_overlays(overlays, selected_index=0)

        if n == 0:
            self._clear_result_views(keep_list=False)
            self.det_status_value.setText(result.detection_status)
            msg = result.warnings[0] if result.warnings else "No license plate detected."
            self._show_banner(msg, kind="warning")
            self.status_message.emit(msg)
            return

        self.plates_list.setCurrentRow(0)
        self._display_plate(0)

        total_ms = result.timings_ms.get("total_ms", 0.0)
        self.status_message.emit(
            f"Recognized {n} plate(s) in {total_ms:.0f} ms."
        )

    def select_plate(self, index: int) -> None:
        if self._pipeline_result is None:
            return
        if 0 <= index < len(self._pipeline_result.plates):
            self._selected_plate_idx = index
            self.plates_list.blockSignals(True)
            self.plates_list.setCurrentRow(index)
            self.plates_list.blockSignals(False)
            self.canvas.set_selected_index(index)
            self._display_plate(index)

    def _on_plate_row_changed(self, row: int) -> None:
        if row >= 0:
            self.select_plate(row)

    def _active_plate(self) -> PlateRecognitionResult | None:
        if self._pipeline_result is None:
            return None
        if 0 <= self._selected_plate_idx < len(self._pipeline_result.plates):
            return self._pipeline_result.plates[self._selected_plate_idx]
        return None

    def _display_plate(self, index: int) -> None:
        assert self._pipeline_result is not None
        plate = self._pipeline_result.plates[index]

        self.crop_viewer.set_image(plate.original_crop)
        self.corrected_viewer.set_image(plate.corrected_crop)
        self.preprocessed_viewer.set_image(plate.preprocessed_image)

        persp_tag = (
            f"{plate.perspective_method} ({plate.rotation_angle_deg:+.1f}°)"
            if plate.perspective_applied
            else "Aligned (unchanged)"
        )
        self.stage_meta_label.setText(
            f"Plate #{index + 1} · {persp_tag} · OCR variant: {plate.selected_preprocess_variant}"
        )

        # Script-aware layout direction (never manually reverse Unicode strings)
        is_rtl_script = plate.script_type == "ARABIC"
        if is_rtl_script:
            self.arabic_result_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            self.arabic_result_label.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.edit_result_input.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            self.edit_result_input.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.edit_result_input.setPlaceholderText("أ ب ج ١٢٣٤")
            self.normalized_value.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            self.normalized_value.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
        else:
            self.arabic_result_label.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.arabic_result_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            self.edit_result_input.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.edit_result_input.setAlignment(Qt.AlignmentFlag.AlignLeft)
            self.edit_result_input.setPlaceholderText(
                "DXB 4521 أ ب ج" if plate.script_type == "MIXED" else "M EV 332E"
            )
            self.normalized_value.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.normalized_value.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )

        self.script_badge.setText(plate.script_type)
        self.script_badge.setVisible(True)

        self.rec_status_badge.setText(plate.recognition_status.replace("_", " "))
        rec_color = (
            PALETTE["accent_success"]
            if plate.recognition_status == "RECOGNIZED"
            else (
                PALETTE["accent_error"]
                if plate.recognition_status in ("ABSTAINED", "UNREADABLE")
                else PALETTE["accent_amber"]
            )
        )
        self.rec_status_badge.setStyleSheet(
            f"color: {rec_color}; padding: 2px 7px; font-size: 10.5px;"
        )
        self.rec_status_badge.setVisible(True)

        # Display + Editable Field (preserving raw_ocr_text separately)
        display_txt = plate.effective_text or ("— (Abstained)" if plate.abstained else "—")
        self.arabic_result_label.setText(display_txt)

        self._updating_edit_field = True
        self.edit_result_input.setText(plate.effective_text)
        self._updating_edit_field = False
        self._update_edit_diff_label(plate)

        self.raw_ocr_value.setText(plate.raw_ocr_text or "—")
        self.normalized_value.setText(plate.normalized_text or "—")

        # Separate detection status & confidence metrics
        self.det_status_value.setText(plate.detection_status)
        if plate.detection_confidence is not None:
            self.det_conf_value.setText(f"{plate.detection_confidence * 100:.1f}%")
        elif plate.detection_status == "FULL_IMAGE_FALLBACK":
            self.det_conf_value.setText("Unavailable (Full-Image Fallback)")
        elif plate.detection_status == "MANUAL_ROI":
            self.det_conf_value.setText("Unavailable (Manual ROI)")
        else:
            self.det_conf_value.setText(f"Unavailable ({plate.detection_source})")

        if plate.ocr_confidence is not None:
            self.ocr_conf_value.setText(f"{plate.ocr_confidence * 100:.1f}%")
        else:
            self.ocr_conf_value.setText("N/A")

        self.low_conf_badge.setVisible(plate.low_confidence)

        val = plate.validation
        self.val_profile_value.setText(val.profile)
        val_color = (
            PALETTE["accent_success"]
            if val.status == "valid"
            else (
                PALETTE["accent_error"]
                if val.status == "invalid"
                else (PALETTE["accent_primary"] if val.status == "unverified" else PALETTE["accent_amber"])
            )
        )
        self.validation_value.setText(val.status.upper())
        self.validation_value.setStyleSheet(f"color: {val_color}; font-weight: 700;")
        self.rule_hint_value.setText(val.governorate_hint or val.matched_rule or "Unmatched")

        if plate.char_confidences:
            char_chips = [
                f"\u2066{c.char}: {c.confidence * 100:.0f}%\u2069"
                for c in plate.char_confidences
                if not c.char.isspace()
            ]
            self.char_conf_label.setText("  ".join(char_chips) if char_chips else "—")
        else:
            self.char_conf_label.setText("Not available")

        if plate.warnings:
            self.warnings_label.setText("\n".join(f"• {w}" for w in plate.warnings))
            if plate.low_confidence or plate.detection_status == "FULL_IMAGE_FALLBACK":
                self._show_banner(plate.warnings[0], kind="warning")
            else:
                self._hide_banner()
        else:
            self.warnings_label.setText("None")
            self._hide_banner()

    def _on_manual_text_edited(self, text: str) -> None:
        if self._updating_edit_field:
            return
        plate = self._active_plate()
        if plate is None:
            return
        original_auto = plate.recognized_text or plate.display_arabic_text or plate.normalized_text
        plate.edited_text = text if text != original_auto else None
        self.arabic_result_label.setText(plate.effective_text or "—")
        self._sync_active_plate_list_item(plate)
        self._update_edit_diff_label(plate)

    def _sync_active_plate_list_item(self, plate: PlateRecognitionResult) -> None:
        row = self._selected_plate_idx
        item = self.plates_list.item(row)
        if item is None:
            return
        det_s = (
            f"{plate.detection_confidence * 100:.0f}%"
            if plate.detection_confidence is not None
            else plate.detection_source
        )
        ocr_s = (
            f"{plate.ocr_confidence * 100:.0f}%"
            if plate.ocr_confidence is not None
            else "N/A"
        )
        txt = plate.effective_text or "(empty)"
        item.setText(f"#{row + 1} · {txt}  [Det: {det_s}, OCR: {ocr_s}]")

    def _update_edit_diff_label(self, plate: PlateRecognitionResult) -> None:
        original_auto = plate.recognized_text or plate.display_arabic_text or plate.normalized_text
        if plate.edited_text is not None and plate.edited_text != original_auto:
            self.edit_diff_label.setText(
                f"Edited manually · Original OCR kept intact: {original_auto or '—'}"
            )
            self.edit_diff_label.setVisible(True)
            self.revert_edit_btn.setEnabled(True)
        else:
            self.edit_diff_label.setVisible(False)
            self.revert_edit_btn.setEnabled(False)

    def _revert_manual_edit(self) -> None:
        plate = self._active_plate()
        if plate is None:
            return
        plate.edited_text = None
        self._display_plate(self._selected_plate_idx)

    def copy_plate_text(self) -> None:
        plate = self._active_plate()
        text = plate.effective_text if plate is not None else self.edit_result_input.text().strip()
        if not text:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.status_message.emit(f"Copied recognized plate text: {text}")

    def reset_recognition(self) -> None:
        """Clear recognition results and manual ROI while preserving or clearing workspace cleanly."""
        self._invalidate_pending_recognition()
        self._pipeline_result = None
        self._selected_plate_idx = 0
        self.manual_select_btn.setChecked(False)
        self.canvas.set_overlays([])
        self.canvas.set_manual_bbox(None)
        self._clear_result_views()
        self._hide_banner()
        self._sync_control_states()
        self.document_changed.emit()
        self.status_message.emit("Plate recognition results cleared.")

    def _clear_result_views(self, *, keep_list: bool = False) -> None:
        if not keep_list:
            self.plates_list.clear()
            self.plate_count_pill.setText("0 plates")
        self.crop_viewer.set_image(None)
        self.corrected_viewer.set_image(None)
        self.preprocessed_viewer.set_image(None)
        self.stage_meta_label.setText("Run recognition to inspect pipeline stages")
        self.script_badge.setText("—")
        self.script_badge.setVisible(False)
        self.rec_status_badge.setText("")
        self.rec_status_badge.setVisible(False)
        self.arabic_result_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.arabic_result_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.arabic_result_label.setText("—")
        self._updating_edit_field = True
        self.edit_result_input.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.edit_result_input.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.edit_result_input.setPlaceholderText("أ ب ج ١٢٣٤")
        self.edit_result_input.clear()
        self._updating_edit_field = False
        self.edit_diff_label.setVisible(False)
        self.raw_ocr_value.setText("—")
        self.normalized_value.setText("—")
        self.det_status_value.setText("—")
        self.det_conf_value.setText("—")
        self.ocr_conf_value.setText("—")
        self.val_profile_value.setText("—")
        self.validation_value.setText("—")
        self.validation_value.setStyleSheet("")
        self.rule_hint_value.setText("—")
        self.char_conf_label.setText("—")
        self.warnings_label.setText("None")
        self.low_conf_badge.setVisible(False)

    def export_results_dialog(self) -> Path | None:
        if self._pipeline_result is None:
            return None
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Plate OCR Results",
            "plate_recognition_result.json",
            "JSON Report (*.json);;All Files (*)",
        )
        if not out_path:
            return None
        try:
            saved = self.export_results_to_path(out_path)
        except Exception as exc:  # noqa: BLE001
            self._show_banner(f"Export failed: {exc}", kind="error")
            QMessageBox.warning(self, "Export Failed", str(exc))
            return None
        self.status_message.emit(f"Exported recognition results to {saved.name}")
        return saved

    def export_results_to_path(self, path: str | Path) -> Path:
        if self._pipeline_result is None:
            raise ValueError("No recognition results available to export.")
        out = Path(path)
        if out.suffix.lower() != ".json":
            out = out.with_suffix(".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self._pipeline_result.to_serializable_dict()
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Also save extracted original & preprocessed plate crops alongside report
        for plate in self._pipeline_result.plates:
            stem = f"{out.stem}_plate_{plate.plate_index + 1}"
            save_image(plate.original_crop, out.parent / f"{stem}_crop.png")
            save_image(plate.preprocessed_image, out.parent / f"{stem}_ocr.png")

        self.status_message.emit(f"Exported ANPR report to {out.name}")
        return out

    # ------------------------------------------------------------------
    # Banner & Control State Helpers
    # ------------------------------------------------------------------
    def _show_banner(self, text: str, *, kind: str = "info") -> None:
        obj_name = {
            "error": "InlineErrorBar",
            "warning": "PlateWarningBanner",
            "info": "PlateInfoBanner",
        }.get(kind, "PlateInfoBanner")
        self.banner_frame.setObjectName(obj_name)
        self.banner_frame.style().unpolish(self.banner_frame)
        self.banner_frame.style().polish(self.banner_frame)
        self.banner_label.setText(text)
        self.banner_frame.setVisible(True)

    def _hide_banner(self) -> None:
        self.banner_frame.setVisible(False)

    def _sync_control_states(self) -> None:
        has_img = self.has_image()
        has_res = self.has_result()
        has_plates = bool(self._pipeline_result and self._pipeline_result.plates)
        idle = not self._busy

        self.upload_btn.setEnabled(idle)
        self.download_models_btn.setEnabled(idle)
        self.run_btn.setEnabled(idle and has_img)
        self.manual_select_btn.setEnabled(idle and has_img)
        self.direct_crop_checkbox.setEnabled(idle)
        self.perspective_checkbox.setEnabled(idle)
        self.validation_profile_combo.setEnabled(idle)
        self.reprocess_btn.setEnabled(idle and has_img and (has_plates or self.canvas.get_manual_bbox() is not None))
        self.reset_btn.setEnabled(idle and (has_res or self.canvas.get_manual_bbox() is not None))
        self.export_btn.setEnabled(idle and has_res)
        self.copy_btn.setEnabled(idle and (has_plates or bool(self.edit_result_input.text().strip())))
        self.edit_result_input.setEnabled(idle and has_plates)
        self.revert_edit_btn.setEnabled(
            idle and self._active_plate() is not None and self._active_plate().edited_text is not None  # type: ignore[union-attr]
        )
