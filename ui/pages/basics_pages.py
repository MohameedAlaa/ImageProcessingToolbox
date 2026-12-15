"""Dedicated GUI tool pages for Image Basics (3 operations)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.image_state import ImageState
from operations.basics import (
    connectivity_analysis,
    grayscale_conversion,
    image_info,
    min_max_intensity,
)
from ui.pages.base_tool_page import BaseToolPage
from ui.styles.theme import PALETTE


# ============================================================
# PIXELLAB GUI TOOL: IMAGE INFORMATION & PIXEL INSPECTOR
# SEARCH TAG: PX:GUI:BASICS:IMAGE_INFO
# CONNECTED OPERATION: PX:BASICS:IMAGE_INFO
# PURPOSE: Provide (row, col) coordinate controls and display image metadata/pixel values.
# ============================================================
class ImageInfoPage(BaseToolPage):
    """Inspect image dimensions, depth, channels, and pixel values at (row, col)."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        # GUI STAGE 1: Initialize BaseToolPage shell (saving disabled for metadata view).
        super().__init__(
            tool_id="image_info",
            title="Image Information & Pixel Inspector",
            subtitle="Inspect image shape, channels, bit depth, total pixels, and coordinates (row, col).",
            source_file="main (1).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Reads structural matrix metadata and inspects exact pixel values at a chosen coordinate (default (0, 0)).",
                "concept": "Digital images are 2D (grayscale) or 3D (BGR color) NumPy matrices. For BGR images, each pixel holds 3 separate Blue, Green, and Red channel intensities.",
                "formula": "total_pixels = rows × cols\npixel(r, c) = Gray[r, c]  or  (B, G, R) at [r, c]",
                "parameters": "Row = 0, Col = 0",
                "output": "Displays structural properties and exact channel intensities without reading BGR pixels as a single scalar.",
            },
            has_parameters=True,
            allow_save=False,
            parent=parent,
        )
        self.clear_no_params_notice()
        self.comparison_canvas.set_single_mode(True)
        self._last_info: dict[str, object] | None = None

        # Coordinate Controls
        coord_row = QHBoxLayout()
        coord_row.setSpacing(10)
        coord_row.addWidget(QLabel("Row:"))
        self.row_spin = QSpinBox()
        self.row_spin.setRange(0, 0)
        self.row_spin.setValue(0)
        self.row_spin.valueChanged.connect(self._on_coords_changed)
        coord_row.addWidget(self.row_spin)

        coord_row.addWidget(QLabel("Col:"))
        self.col_spin = QSpinBox()
        self.col_spin.setRange(0, 0)
        self.col_spin.setValue(0)
        self.col_spin.valueChanged.connect(self._on_coords_changed)
        coord_row.addWidget(self.col_spin)
        coord_row.addStretch(1)
        self.controls_layout.addLayout(coord_row)

        # Metadata Cards Grid
        grid = QGridLayout()
        grid.setSpacing(8)
        self._meta_fields: dict[str, QLabel] = {}
        keys = [
            ("width_height", "Width × Height", False),
            ("rows_cols", "Rows × Cols", False),
            ("total_pixels", "Total Pixels", False),
            ("channels", "Channels / Space", False),
            ("dtype_depth", "Data Type / Depth", True),
            ("storage_depth", "Storage / OpenCV Depth", True),
            ("intensity_range", "Intensity / Dynamic Range", True),
            ("origin_pixel", "Pixel at (0, 0)", True),
            ("inspected_pixel", "Selected Pixel", True),
        ]
        grid_row = 0
        grid_col = 0
        for key, label_text, full_span in keys:
            card = QFrame()
            card.setObjectName("MatrixCell")
            card.setMinimumWidth(0)
            card_grid = QGridLayout(card)
            card_grid.setContentsMargins(10, 7, 10, 7)
            lbl = QLabel(label_text)
            lbl.setObjectName("MutedText")
            val = QLabel("—")
            val.setObjectName("MonoValue")
            val.setWordWrap(True)
            card_grid.addWidget(lbl, 0, 0)
            card_grid.addWidget(val, 1, 0)
            if full_span:
                if grid_col != 0:
                    grid_row += 1
                    grid_col = 0
                grid.addWidget(card, grid_row, 0, 1, 2)
                grid_row += 1
            else:
                grid.addWidget(card, grid_row, grid_col)
                grid_col += 1
                if grid_col >= 2:
                    grid_col = 0
                    grid_row += 1
            self._meta_fields[key] = val

        self.controls_layout.addLayout(grid)
        self.controls_layout.addStretch(1)
        self.comparison_canvas.original_viewer.pixel_clicked.connect(self._on_viewer_pixel_clicked)

    def _on_viewer_pixel_clicked(self, row: int, col: int) -> None:
        self.row_spin.blockSignals(True)
        self.col_spin.blockSignals(True)
        try:
            self.row_spin.setValue(max(self.row_spin.minimum(), min(row, self.row_spin.maximum())))
            self.col_spin.setValue(max(self.col_spin.minimum(), min(col, self.col_spin.maximum())))
        finally:
            self.row_spin.blockSignals(False)
            self.col_spin.blockSignals(False)
        self._on_coords_changed()

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (self.row_spin.value(), self.col_spin.value())

    def _has_cached_output(self) -> bool:
        return self._last_info is not None

    def _on_coords_changed(self) -> None:
        self.academic_panel.set_parameters(
            f"Row = {self.row_spin.value()}, Col = {self.col_spin.value()}"
        )
        self.schedule_auto_run()

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_info = None
        for lbl in self._meta_fields.values():
            lbl.setText("—")
        self.row_spin.blockSignals(True)
        self.col_spin.blockSignals(True)
        try:
            if image is None:
                self.row_spin.setRange(0, 0)
                self.col_spin.setRange(0, 0)
                return
            rows, cols = image.shape[:2]
            self.row_spin.setRange(0, rows - 1)
            self.col_spin.setRange(0, cols - 1)
            self.row_spin.setValue(0)
            self.col_spin.setValue(0)
        finally:
            self.row_spin.blockSignals(False)
            self.col_spin.blockSignals(False)

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_info:
            return {"Pixel Inspector": "Run operation to inspect selected coordinates"}
        return {
            "Total Pixels": f"{int(self._last_info['total_pixels']):,}",
            "Data Type / Depth": f"{self._last_info['dtype']} ({self._last_info['bit_depth']}-bit)",
            "Storage / OpenCV Depth": f"{int(self._last_info['size_bytes']):,} bytes, {self._last_info['opencv_depth_label']} (depth {self._last_info['opencv_depth']})",
            "Intensity / Dynamic Range": f"[{self._last_info['intensity_min']}, {self._last_info['intensity_max']}] (dynamic = {self._last_info['dynamic_range']})",
            "Pixel at (0, 0)": self._fmt_pixel(self._last_info["pixel_at_origin"]),  # type: ignore[arg-type]
            "Selected Pixel": self._meta_fields["inspected_pixel"].text(),
        }

    def reset_parameters(self) -> None:
        self.row_spin.blockSignals(True)
        self.col_spin.blockSignals(True)
        try:
            self.row_spin.setValue(0)
            self.col_spin.setValue(0)
        finally:
            self.row_spin.blockSignals(False)
            self.col_spin.blockSignals(False)
        self.academic_panel.set_parameters("Row = 0, Col = 0")
        self.schedule_auto_run(10)

    @staticmethod
    def _fmt_pixel(val: int | dict[str, int]) -> str:
        if isinstance(val, int):
            return f"Gray = {val}"
        return "  ".join(f"{k}={v}" for k, v in val.items())

    def execute_operation(self, image: np.ndarray) -> np.ndarray | None:
        """Collect (row, col) coordinates, invoke image_info.apply, and populate cards."""
        # GUI STAGE 2: Collect coordinates and update AcademicPanel active parameters.
        r = self.row_spin.value()
        c = self.col_spin.value()
        self.academic_panel.set_parameters(f"Row = {r}, Col = {c}")

        # GUI STAGE 3: Invoke PX:BASICS:IMAGE_INFO algorithm module.
        info = image_info.apply(image, row=r, col=c)
        self._last_info = info

        # GUI STAGE 4: Render metadata and explicit B/G/R or Gray pixel readout in cards.
        self._meta_fields["width_height"].setText(f"{info['width']} × {info['height']} px")
        self._meta_fields["rows_cols"].setText(f"{info['rows']} × {info['cols']}")
        self._meta_fields["total_pixels"].setText(f"{info['total_pixels']:,}")
        self._meta_fields["channels"].setText(f"{info['channels']} ({info['color_space']})")
        self._meta_fields["dtype_depth"].setText(f"{info['dtype']} ({info['bit_depth']}-bit)")
        self._meta_fields["storage_depth"].setText(
            f"{int(info['size_bytes']):,} bytes · {info['opencv_depth_label']} (depth {info['opencv_depth']})"
        )
        self._meta_fields["intensity_range"].setText(
            f"[{info['intensity_min']}, {info['intensity_max']}]  ·  Dynamic Range = {info['dynamic_range']}"
        )
        self._meta_fields["origin_pixel"].setText(self._fmt_pixel(info["pixel_at_origin"]))
        self._meta_fields["inspected_pixel"].setText(
            f"({r}, {c}): {self._fmt_pixel(info['pixel_value'])}"
        )
        return None


# ============================================================
# PIXELLAB GUI TOOL: BGR TO GRAYSCALE CONVERSION
# SEARCH TAG: PX:GUI:BASICS:GRAYSCALE
# CONNECTED OPERATION: PX:BASICS:GRAYSCALE
# PURPOSE: Convert loaded image to grayscale and default save dialog to gray_image.jpg.
# ============================================================
class GrayscaleConversionPage(BaseToolPage):
    """Convert BGR images to single-channel grayscale and save as gray_image.jpg."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="grayscale_conversion",
            title="BGR to Grayscale Conversion",
            subtitle="Convert color BGR images to 8-bit grayscale luminance and export as gray_image.jpg.",
            source_file="main.cpp (BGR2GRAY)",
            image_state=image_state,
            academic_info={
                "overview": "Converts a 3-channel BGR image into a single-channel 8-bit grayscale intensity image.",
                "concept": "Human vision is most sensitive to green light and least sensitive to blue, so luminance conversion uses perceptual channel weights.",
                "formula": "Y = 0.299·R + 0.587·G + 0.114·B\n(cv2.COLOR_BGR2GRAY)",
                "parameters": f"Default output filename: {grayscale_conversion.DEFAULT_OUTPUT_FILENAME}",
                "output": "Single-channel grayscale image preserving luminance structure while dropping color channels.",
            },
            has_parameters=False,
            allow_save=True,
            default_save_name=grayscale_conversion.DEFAULT_OUTPUT_FILENAME,
            processed_title="Grayscale Image",
            parent=parent,
        )
        self.controls_layout.addStretch(1)

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:BASICS:GRAYSCALE and return 2D grayscale image for viewer display."""
        return grayscale_conversion.apply(image)


# ============================================================
# PIXELLAB GUI TOOL: MINIMUM & MAXIMUM INTENSITY
# SEARCH TAG: PX:GUI:BASICS:MIN_MAX_INTENSITY
# CONNECTED OPERATION: PX:BASICS:MIN_MAX_INTENSITY
# PURPOSE: Display grayscale view plus min/max intensity cards and pixel coordinates.
# ============================================================
class MinMaxIntensityPage(BaseToolPage):
    """Convert to grayscale and compute minimum and maximum pixel intensities."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        super().__init__(
            tool_id="min_max_intensity",
            title="Minimum & Maximum Intensity",
            subtitle="Convert to grayscale and locate the darkest and brightest pixel intensities.",
            source_file="main (2).cpp",
            image_state=image_state,
            academic_info={
                "overview": "Converts the image to grayscale and scans all pixels to find the global minimum and maximum intensities.",
                "concept": "Min/max bounds define an image's dynamic range within [0, 255] before contrast stretching or thresholding.",
                "formula": "min_val = min(Gray[i, j])\nmax_val = max(Gray[i, j])",
                "parameters": "Automatic grayscale conversion prior to scan",
                "output": "Displays the grayscale image along with exact minimum and maximum intensities and coordinates.",
            },
            has_parameters=False,
            allow_save=True,
            default_save_name="grayscale_minmax.png",
            processed_title="Grayscale View",
            parent=parent,
        )
        self.clear_no_params_notice()

        self._last_stats: dict[str, object] | None = None
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)

        self._min_val_label = self._make_stat_box(stats_row, "Minimum Intensity", PALETTE["accent_primary"])
        self._max_val_label = self._make_stat_box(stats_row, "Maximum Intensity", PALETTE["accent_secondary"])
        self.controls_layout.addLayout(stats_row)

        self._coords_label = QLabel("Run operation to inspect min/max pixel coordinates.")
        self._coords_label.setObjectName("MutedText")
        self._coords_label.setWordWrap(True)
        self.controls_layout.addWidget(self._coords_label)
        self.controls_layout.addStretch(1)

    @staticmethod
    def _make_stat_box(parent_layout: QHBoxLayout, caption: str, accent: str) -> QLabel:
        box = QFrame()
        box.setObjectName("MatrixCell")
        v = QGridLayout(box)
        v.setContentsMargins(12, 10, 12, 10)
        cap = QLabel(caption)
        cap.setObjectName("MutedText")
        val = QLabel("—")
        val.setStyleSheet(
            f"font-family: 'Cascadia Mono', Consolas, monospace; font-size: 22px; font-weight: 700; color: {accent};"
        )
        v.addWidget(cap, 0, 0)
        v.addWidget(val, 1, 0)
        parent_layout.addWidget(box, stretch=1)
        return val

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_stats = None
        self._min_val_label.setText("—")
        self._max_val_label.setText("—")
        self._coords_label.setText("Run operation to inspect min/max pixel coordinates.")

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_stats:
            return {}
        return {
            "Min Intensity": f"{self._last_stats['min_intensity']} at {self._last_stats['min_coords']}",
            "Max Intensity": f"{self._last_stats['max_intensity']} at {self._last_stats['max_coords']}",
            "Dynamic Range": f"{self._last_stats['dynamic_range']} (max − min)",
            "Origin Gray (0, 0)": str(self._last_stats["pixel_at_origin_gray"]),
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        """Invoke PX:BASICS:MIN_MAX_INTENSITY, update min/max stat boxes, and return grayscale."""
        stats = min_max_intensity.apply(image)
        self._last_stats = stats
        self._min_val_label.setText(str(stats["min_intensity"]))
        self._max_val_label.setText(str(stats["max_intensity"]))
        self._coords_label.setText(
            f"Dynamic range = {stats['dynamic_range']} (max − min)  ·  "
            f"Min at (row={stats['min_coords'][0]}, col={stats['min_coords'][1]})  ·  "
            f"Max at (row={stats['max_coords'][0]}, col={stats['max_coords'][1]})  ·  "
            f"Origin gray (0, 0) = {stats['pixel_at_origin_gray']}"
        )
        return stats["gray_image"]


# ============================================================
# PIXELLAB GUI TOOL: CONNECTIVITY, DISTANCES, M-PATH & CCL (W4/W5)
# SEARCH TAG: PX:GUI:BASICS:CONNECTIVITY_ANALYSIS
# CONNECTED OPERATION: PX:BASICS:CONNECTIVITY_ANALYSIS
# PURPOSE: 4/8/m-adjacency, D4/D8/De distances, shortest m-path, and Connected Component Labeling.
# ============================================================
class ConnectivityAnalysisPage(BaseToolPage):
    """W4/W5 Connectivity, Distance Measures, Shortest m-Path, and Connected Component Labeling."""

    def __init__(self, image_state: ImageState, parent: QWidget | None = None) -> None:
        self._last_result: dict[str, object] | None = None
        super().__init__(
            tool_id="connectivity_analysis",
            title="Connectivity & Labeling (W4)",
            subtitle="Evaluate 4/8/m-adjacency, De/D4/D8 distances, shortest m-path, and Connected Component Labeling.",
            source_file="Lecture W4 & W5",
            image_state=image_state,
            academic_info={
                "overview": (
                    "Implements Lecture W4/W5 pixel relationships: 4-adjacency, 8-adjacency, strict m-adjacency, "
                    "Euclidean/City-Block/Chessboard distances, shortest m-path (with explicit 'Not Possible' status), "
                    "and Connected Component Labeling (4-connectivity default)."
                ),
                "concept": (
                    "Diagonal neighbors p and q are m-adjacent ONLY when their common 4-neighbors N4(p) ∩ N4(q) "
                    "contain NO pixel belonging to the selected connectivity set V."
                ),
                "formula": (
                    "De(p, q) = sqrt((r1 - r2)^2 + (c1 - c2)^2)\n"
                    "D4(p, q) = |r1 - r2| + |c1 - c2|\n"
                    "D8(p, q) = max(|r1 - r2|, |c1 - c2|)\n"
                    "m-adj(p, q): q in N4(p), OR (q in ND(p) and N4(p) ∩ N4(q) ∩ V = ∅)"
                ),
                "parameters": "Connectivity = 4 (Lecture Default), V = [128, 255]",
                "output": "Colorized Connected Component Label map (optional shortest m-path overlay in white) plus full distance/adjacency metrics.",
            },
            has_parameters=True,
            allow_save=True,
            default_save_name="connectivity_labels.png",
            processed_title="Connected Components (CCL)",
            parent=parent,
        )
        self.clear_no_params_notice()

        # Connectivity & V-set controls
        cfg_card = QFrame()
        cfg_card.setObjectName("MatrixCell")
        cfg_card.setMinimumWidth(0)
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(8, 8, 8, 8)
        cfg_lay.setSpacing(6)

        conn_row = QHBoxLayout()
        conn_row.addWidget(QLabel("Connectivity:"))
        self.conn_combo = QComboBox()
        self.conn_combo.setMinimumWidth(0)
        self.conn_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.conn_combo.setMinimumContentsLength(10)
        self.conn_combo.addItem("4-Connectivity (Lecture Default)", "4")
        self.conn_combo.addItem("8-Connectivity", "8")
        self.conn_combo.addItem("m-Connectivity", "m")
        conn_row.addWidget(self.conn_combo, stretch=1)
        cfg_lay.addLayout(conn_row)

        v_row = QHBoxLayout()
        v_row.addWidget(QLabel("V Min:"))
        self.v_min_spin = QSpinBox()
        self.v_min_spin.setRange(0, 255)
        self.v_min_spin.setValue(connectivity_analysis.DEFAULT_V_MIN)
        v_row.addWidget(self.v_min_spin)
        v_row.addWidget(QLabel("V Max:"))
        self.v_max_spin = QSpinBox()
        self.v_max_spin.setRange(0, 255)
        self.v_max_spin.setValue(connectivity_analysis.DEFAULT_V_MAX)
        v_row.addWidget(self.v_max_spin)
        cfg_lay.addLayout(v_row)

        vset_row = QHBoxLayout()
        vset_row.addWidget(QLabel("Discrete V (opt):"))
        self.v_set_edit = QLineEdit()
        self.v_set_edit.setPlaceholderText("e.g. 26,31,56,58,87,89")
        self.v_set_edit.setToolTip("Optional comma-separated discrete connectivity set V (overrides V Min/Max when valid)")
        vset_row.addWidget(self.v_set_edit, stretch=1)
        cfg_lay.addLayout(vset_row)

        pq_grid = QGridLayout()
        pq_grid.addWidget(QLabel("p (row, col):"), 0, 0)
        self.p_row_spin = QSpinBox()
        self.p_row_spin.setRange(0, 0)
        self.p_col_spin = QSpinBox()
        self.p_col_spin.setRange(0, 0)
        pq_grid.addWidget(self.p_row_spin, 0, 1)
        pq_grid.addWidget(self.p_col_spin, 0, 2)

        pq_grid.addWidget(QLabel("q (row, col):"), 1, 0)
        self.q_row_spin = QSpinBox()
        self.q_row_spin.setRange(0, 0)
        self.q_col_spin = QSpinBox()
        self.q_col_spin.setRange(0, 0)
        pq_grid.addWidget(self.q_row_spin, 1, 1)
        pq_grid.addWidget(self.q_col_spin, 1, 2)
        cfg_lay.addLayout(pq_grid)

        self.m_path_check = QCheckBox("Compute Shortest m-Path between p and q")
        self.m_path_check.setChecked(False)
        cfg_lay.addWidget(self.m_path_check)

        self.lecture_preset_btn = QPushButton("Verify W5 Example (5×8, V={26..89})")
        self.lecture_preset_btn.setToolTip("Verify Lecture W5 Example (5×8, V={26..89})")
        self.lecture_preset_btn.setMinimumWidth(0)
        self.lecture_preset_btn.clicked.connect(self._show_lecture_example)
        cfg_lay.addWidget(self.lecture_preset_btn)

        self.controls_layout.addWidget(cfg_card)

        self._summary_label = QLabel("Run operation to compute CCL, distances, adjacency, and m-path.")
        self._summary_label.setObjectName("MonoValue")
        self._summary_label.setWordWrap(True)
        self._summary_label.setMinimumWidth(0)
        self._summary_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls_layout.addWidget(self._summary_label)
        self.controls_layout.addStretch(1)

        self.conn_combo.currentIndexChanged.connect(lambda _i: self._on_param_changed())
        self.v_min_spin.valueChanged.connect(self._on_v_changed)
        self.v_max_spin.valueChanged.connect(self._on_v_changed)
        self.p_row_spin.valueChanged.connect(lambda _v: self._on_param_changed())
        self.p_col_spin.valueChanged.connect(lambda _v: self._on_param_changed())
        self.q_row_spin.valueChanged.connect(lambda _v: self._on_param_changed())
        self.q_col_spin.valueChanged.connect(lambda _v: self._on_param_changed())
        self.m_path_check.toggled.connect(lambda _c: self._on_param_changed())
        self.v_set_edit.textChanged.connect(lambda _t: self._on_param_changed())

    def _parse_v_set(self) -> set[int] | None:
        raw = self.v_set_edit.text().strip()
        if not raw:
            return None
        parsed: set[int] = set()
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            try:
                val = int(tok)
            except ValueError:
                return None
            if 0 <= val <= 255:
                parsed.add(val)
        return parsed or None

    def _on_v_changed(self) -> None:
        if self.v_min_spin.value() > self.v_max_spin.value():
            self.v_max_spin.blockSignals(True)
            self.v_max_spin.setValue(self.v_min_spin.value())
            self.v_max_spin.blockSignals(False)
        self._on_param_changed()

    def _on_param_changed(self) -> None:
        self.academic_panel.set_parameters(
            f"Connectivity = {self.conn_combo.currentData()}, V = [{self.v_min_spin.value()}, {self.v_max_spin.value()}]"
        )
        self.schedule_auto_run()

    def _show_lecture_example(self) -> None:
        g = connectivity_analysis.LECTURE_W5_SUBIMAGE
        v = connectivity_analysis.LECTURE_W5_V_SET
        ccl = connectivity_analysis.connected_components(g, connectivity="4", v_set=v)
        d8 = connectivity_analysis.compute_distances((2, 0), (0, 2))["chessboard"]
        d4 = connectivity_analysis.compute_distances((1, 2), (3, 3))["city_block"]
        de = connectivity_analysis.compute_distances((3, 2), (2, 5))["euclidean"]
        mp1 = connectivity_analysis.shortest_m_path(g, (2, 0), (0, 2), v_set=v)
        mp2 = connectivity_analysis.shortest_m_path(g, (1, 1), (2, 3), v_set=v)
        self._summary_label.setText(
            f"Lecture W5 (5×8, V={{26,31,56,58,87,89}}):\n"
            f"4-CCL Components = {ccl['num_components']} (L1=13 px)\n"
            f"D8(2,0)-(0,2) = {d8:.0f} · D4(1,2)-(3,3) = {d4:.0f} · De(3,2)-(2,5) = {de:.2f}\n"
            f"Dm(2,0)-(0,2) = {mp1['status']} · Dm(1,1)-(2,3) = {mp2['length']} {mp2['path']}"
        )

    def get_parameters_signature(self) -> tuple[object, ...]:
        return (
            self.conn_combo.currentData(),
            self.v_min_spin.value(),
            self.v_max_spin.value(),
            self.v_set_edit.text().strip(),
            self.p_row_spin.value(),
            self.p_col_spin.value(),
            self.q_row_spin.value(),
            self.q_col_spin.value(),
            self.m_path_check.isChecked(),
        )

    def on_image_changed(self, image: np.ndarray | None) -> None:
        self._last_result = None
        for sp in (self.p_row_spin, self.p_col_spin, self.q_row_spin, self.q_col_spin):
            sp.blockSignals(True)
        try:
            if image is None:
                for sp in (self.p_row_spin, self.p_col_spin, self.q_row_spin, self.q_col_spin):
                    sp.setRange(0, 0)
            else:
                rows, cols = image.shape[:2]
                self.p_row_spin.setRange(0, rows - 1)
                self.q_row_spin.setRange(0, rows - 1)
                self.p_col_spin.setRange(0, cols - 1)
                self.q_col_spin.setRange(0, cols - 1)
                self.p_row_spin.setValue(0)
                self.p_col_spin.setValue(0)
                self.q_row_spin.setValue(min(1, rows - 1))
                self.q_col_spin.setValue(min(1, cols - 1))
        finally:
            for sp in (self.p_row_spin, self.p_col_spin, self.q_row_spin, self.q_col_spin):
                sp.blockSignals(False)

    def reset_parameters(self) -> None:
        self.conn_combo.setCurrentIndex(0)
        self.v_min_spin.setValue(connectivity_analysis.DEFAULT_V_MIN)
        self.v_max_spin.setValue(connectivity_analysis.DEFAULT_V_MAX)
        self.v_set_edit.clear()
        self.m_path_check.setChecked(False)
        self.schedule_auto_run(10)

    def get_diagnostics(self) -> dict[str, str]:
        if not self._last_result:
            return {}
        r = self._last_result
        d = r["distances"]  # type: ignore[index]
        adj = r["adjacency"]  # type: ignore[index]
        mp = r["m_path"]  # type: ignore[index]
        return {
            "Connectivity": f"{r['connectivity']}-connectivity",
            "Components (CCL)": str(r["num_components"]),
            "Distances (De / D4 / D8)": f"{d['euclidean']:.2f} / {d['city_block']:.0f} / {d['chessboard']:.0f}",
            "Adjacency (4 / 8 / m)": f"{adj['adjacent_4']} / {adj['adjacent_8']} / {adj['adjacent_m']}",
            "Shortest m-Path": str(mp["status"]) if not mp["possible"] else f"Length {mp['length']}",
        }

    def execute_operation(self, image: np.ndarray) -> np.ndarray:
        res = connectivity_analysis.apply_detailed(
            image,
            connectivity=str(self.conn_combo.currentData()),
            v_min=self.v_min_spin.value(),
            v_max=self.v_max_spin.value(),
            p_row=self.p_row_spin.value(),
            p_col=self.p_col_spin.value(),
            q_row=self.q_row_spin.value(),
            q_col=self.q_col_spin.value(),
            compute_m_path=self.m_path_check.isChecked(),
            v_set=self._parse_v_set(),
        )
        self._last_result = res
        d = res["distances"]
        adj = res["adjacency"]
        mp = res["m_path"]
        mp_txt = f"Length {mp['length']}" if mp["possible"] else str(mp["status"])
        self._summary_label.setText(
            f"CCL ({res['connectivity']}-conn): {res['num_components']} components · FG: {res['foreground_pixels']:,} px\n"
            f"De={d['euclidean']:.2f} · D4={d['city_block']:.0f} · D8={d['chessboard']:.0f}\n"
            f"Adj(p,q): 4={adj['adjacent_4']}, 8={adj['adjacent_8']}, m={adj['adjacent_m']} · m-Path: {mp_txt}"
        )
        return res["output_image"]
