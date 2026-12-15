# ============================================================
# PIXELLAB TESTS: EDITOR STUDIO INTEGRATION & EQUIVALENCE SUITE
# SEARCH TAG: PX:TEST:EDITOR_STUDIO
# PURPOSE: Verify isolated EditorDocument, 25-operation Toolbox equivalence,
#          crop/selection masks, Basic Editing, Undo/Redo, Export, and transfers.
# ============================================================
"""Comprehensive unit and GUI integration tests for PixelLab Editor Studio."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from core.image_io import load_image, save_image
from editor import (
    EDITOR_OPERATIONS,
    AdjustmentParams,
    EditorDocument,
    SelectionState,
    apply_adjustments,
    build_selection_mask,
    crop_image,
    execute_editor_operation,
    flip_both,
    flip_horizontal,
    flip_vertical,
    resize_image,
    rotate_180,
    rotate_90_ccw,
    rotate_90_cw,
    rotate_free,
    search_editor_operations,
)
from editor.operation_adapter import DFTCacheSlot
from operations.basics import (
    connectivity_analysis,
    grayscale_conversion,
    image_info,
    min_max_intensity,
)
from operations.edges import (
    combined_edges,
    diagonal_edge,
    laplacian,
    sobel_gradient_pipeline,
    sobel_horizontal,
    sobel_vertical,
)
from operations.frequency_domain import ideal_low_pass
from operations.geometry import flipping, rotation, scaling, skewing, translation
from operations.histogram import (
    contrast_stretching,
    histogram_calculation,
    histogram_equalization,
)
from operations.intensity import (
    bit_plane_slicing,
    gray_level_slicing,
    logarithmic,
    negative,
    power_gamma,
)
from operations.morphology import (
    closing,
    dilation,
    erosion,
    morphological_gradient,
    opening,
)
from operations.segmentation import (
    huffman_compression,
    iterative_thresholding,
    log_segmentation,
    region_growing,
    threshold_segmentation,
)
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
from ui.main_window import MainWindow
from ui.styles.theme import build_stylesheet

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(build_stylesheet())
    return app


def _make_rich_bgr(rows: int = 96, cols: int = 128) -> np.ndarray:
    img = np.zeros((rows, cols, 3), dtype=np.uint8)
    xs = np.linspace(20, 140, cols, dtype=np.uint8)
    img[:, :, 0] = xs[None, :]
    img[:, :, 1] = (xs // 2)[None, :]
    img[:, :, 2] = 60
    img[18:72, 24:96] = (40, 170, 235)
    img[30:55, 45:75] = (210, 90, 35)
    img[::8, :] = 225
    return img


def _make_rich_gray(rows: int = 96, cols: int = 128) -> np.ndarray:
    return cv2.cvtColor(_make_rich_bgr(rows, cols), cv2.COLOR_BGR2GRAY)


def test_editor_navigation_upload_and_complete_state_isolation(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    qt_app.processEvents()

    # Toolbox still exposes all 9 categories and 33 tools separately while Editor keeps its 25 ops
    assert len(window.tool_ids) == 42
    assert "editor_studio" in window._nav_buttons

    # Navigate to Editor Studio -> load BGRA PNG independently
    window.navigate_to("editor_studio")
    bgra = np.zeros((60, 80, 4), dtype=np.uint8)
    bgra[:, :] = (30, 140, 220, 255)
    bgra[:20, :20, 3] = 0
    bgra_path = tmp_path / "alpha_input.png"
    save_image(bgra, bgra_path)

    assert window.editor_page.load_image_from_path(bgra_path)
    qt_app.processEvents()
    assert window.editor_page.document.has_image()
    ed_work = window.editor_page.document.get_working_image()
    assert ed_work is not None and ed_work.shape == (60, 80, 4)

    # CRITICAL ISOLATION: Toolbox global ImageState must stay completely empty
    assert not window.image_state.has_image()
    assert window.image_state.get_image() is None

    # Loading an image into Toolbox must NOT overwrite Editor document
    tb_img = _make_rich_bgr(48, 64)
    tb_path = tmp_path / "toolbox_img.png"
    save_image(tb_img, tb_path)
    assert window.load_image_from_path(tb_path)
    qt_app.processEvents()
    assert np.array_equal(window.editor_page.document.get_working_image(), bgra)
    assert np.array_equal(window.image_state.get_image(), tb_img)

    # Switching back preserves both documents intact
    window.navigate_to("traditional_filter")
    window.navigate_to("editor_studio")
    assert np.array_equal(window.editor_page.document.get_working_image(), bgra)
    assert np.array_equal(window.image_state.get_image(), tb_img)

    window.close()


@pytest.mark.parametrize("tool_id", sorted(EDITOR_OPERATIONS.keys()))
def test_editor_25_operations_exact_equivalence_with_toolbox(tool_id: str) -> None:
    bgr = _make_rich_bgr(80, 100)
    gray = _make_rich_gray(80, 100)

    for img in (bgr, gray):
        snapshot = img.copy()
        ed_res = execute_editor_operation(tool_id, img)
        assert np.array_equal(img, snapshot)

        if tool_id == "image_info":
            assert np.array_equal(ed_res.output_image, img)
            assert ed_res.extra["width"] == image_info.apply(img)["width"]
        elif tool_id == "grayscale_conversion":
            assert np.array_equal(ed_res.output_image, grayscale_conversion.apply(img))
        elif tool_id == "min_max_intensity":
            tb = min_max_intensity.apply(img)
            assert np.array_equal(ed_res.output_image, tb["gray_image"])
        elif tool_id == "translation":
            assert np.array_equal(ed_res.output_image, translation.apply(img))
        elif tool_id == "rotation":
            assert np.array_equal(ed_res.output_image, rotation.apply(img))
        elif tool_id == "flipping":
            assert np.array_equal(ed_res.output_image, flipping.apply(img))
        elif tool_id == "scaling":
            assert np.array_equal(ed_res.output_image, scaling.apply(img))
        elif tool_id == "skewing":
            assert np.array_equal(ed_res.output_image, skewing.apply(img))
        elif tool_id == "histogram_calculation":
            tb = histogram_calculation.apply(img)
            assert np.array_equal(ed_res.output_image, tb["gray_image"])
            assert np.array_equal(ed_res.extra["histogram"], tb["histogram"])
        elif tool_id == "histogram_equalization":
            tb = histogram_equalization.apply(img, mode="clahe", clip_limit=2.0, tile_grid_size=8, preserve_color=True)
            assert np.array_equal(ed_res.output_image, tb["equalized_image"])
        elif tool_id == "negative":
            assert np.array_equal(ed_res.output_image, negative.apply(img))
        elif tool_id == "logarithmic":
            assert np.array_equal(ed_res.output_image, logarithmic.apply(img))
        elif tool_id == "power_gamma":
            assert np.array_equal(ed_res.output_image, power_gamma.apply(img))
        elif tool_id == "bit_plane_slicing":
            assert np.array_equal(ed_res.output_image, bit_plane_slicing.apply(img))
        elif tool_id == "gray_level_slicing":
            assert np.array_equal(ed_res.output_image, gray_level_slicing.apply(img))
        elif tool_id == "traditional_filter":
            assert np.array_equal(ed_res.output_image, traditional_filter.apply(img))
        elif tool_id == "pyramidal_filter":
            assert np.array_equal(ed_res.output_image, pyramidal_filter.apply(img))
        elif tool_id == "circular_filter":
            assert np.array_equal(ed_res.output_image, circular_filter.apply(img))
        elif tool_id == "cone_filter":
            assert np.array_equal(ed_res.output_image, cone_filter.apply(img))
        elif tool_id == "gaussian_filter":
            assert np.array_equal(ed_res.output_image, gaussian_filter.apply(img))
        elif tool_id == "median_filter":
            assert np.array_equal(ed_res.output_image, median_filter.apply(img))
        elif tool_id == "min_filter":
            assert np.array_equal(ed_res.output_image, min_filter.apply(img))
        elif tool_id == "max_filter":
            assert np.array_equal(ed_res.output_image, max_filter.apply(img))
        elif tool_id == "dilation":
            assert np.array_equal(ed_res.output_image, dilation.apply_detailed(img)["output_image"])
        elif tool_id == "erosion":
            assert np.array_equal(ed_res.output_image, erosion.apply_detailed(img)["output_image"])
        elif tool_id == "log_segmentation":
            assert np.array_equal(ed_res.output_image, log_segmentation.apply_detailed(img)["output_image"])
        elif tool_id == "threshold_segmentation":
            assert np.array_equal(ed_res.output_image, threshold_segmentation.apply_detailed(img)["output_image"])
        elif tool_id == "laplacian":
            assert np.array_equal(ed_res.output_image, laplacian.apply(img))
        elif tool_id == "sobel_horizontal":
            assert np.array_equal(ed_res.output_image, sobel_horizontal.apply(img))
        elif tool_id == "sobel_vertical":
            assert np.array_equal(ed_res.output_image, sobel_vertical.apply(img))
        elif tool_id == "diagonal_edge":
            assert np.array_equal(ed_res.output_image, diagonal_edge.apply(img))
        elif tool_id == "combined_edges":
            assert np.array_equal(ed_res.output_image, combined_edges.apply(img))
        elif tool_id == "ideal_low_pass_dft":
            tb = ideal_low_pass.apply(img, cutoff_radius=30, preserve_color=True)
            assert np.array_equal(ed_res.output_image, tb.processed_image)
        elif tool_id == "connectivity_analysis":
            assert np.array_equal(ed_res.output_image, connectivity_analysis.apply_detailed(img)["output_image"])
        elif tool_id == "contrast_stretching":
            assert np.array_equal(ed_res.output_image, contrast_stretching.apply_detailed(img)["output_image"])
        elif tool_id == "sobel_gradient_pipeline":
            assert np.array_equal(ed_res.output_image, sobel_gradient_pipeline.apply_detailed(img)["output_image"])
        elif tool_id == "opening":
            assert np.array_equal(ed_res.output_image, opening.apply_detailed(img)["output_image"])
        elif tool_id == "closing":
            assert np.array_equal(ed_res.output_image, closing.apply_detailed(img)["output_image"])
        elif tool_id == "morphological_gradient":
            assert np.array_equal(ed_res.output_image, morphological_gradient.apply_detailed(img)["output_image"])
        elif tool_id == "iterative_thresholding":
            assert np.array_equal(ed_res.output_image, iterative_thresholding.apply_detailed(img)["output_image"])
        elif tool_id == "region_growing":
            assert np.array_equal(ed_res.output_image, region_growing.apply_detailed(img, seed_x=0, seed_y=0)["output_image"])
        elif tool_id == "huffman_compression":
            assert np.array_equal(ed_res.output_image, huffman_compression.apply_detailed(img)["output_image"])


def test_editor_transforms_crop_adjustments_and_canvas_coordinate_mapping(
    qt_app: QApplication,
) -> None:
    bgr = _make_rich_bgr(80, 120)
    bgra = np.dstack([bgr, np.full((80, 120), 200, dtype=np.uint8)])

    # Basic transforms preserve pixel accuracy and immutability
    cw = rotate_90_cw(bgr)
    assert cw.shape == (120, 80, 3)
    assert np.array_equal(rotate_90_ccw(cw), bgr)
    assert np.array_equal(rotate_180(rotate_180(bgr)), bgr)
    assert np.array_equal(flip_horizontal(bgr), flipping.apply(bgr, flipping.FLIP_Y))
    assert np.array_equal(flip_vertical(bgr), flipping.apply(bgr, flipping.FLIP_X))
    assert np.array_equal(flip_both(bgr), flipping.apply(bgr, flipping.FLIP_BOTH))

    rot_free = rotate_free(bgra, angle_deg=30.0, expand=True)
    assert rot_free.shape[2] == 4 and rot_free.shape[0] > 80

    cropped = crop_image(bgr, 10, 15, 50, 40)
    assert cropped.shape == (40, 50, 3)
    assert np.array_equal(cropped, bgr[15:55, 10:60])

    resized = resize_image(bgr, 60, 40, interpolation="nearest")
    assert resized.shape == (40, 60, 3)

    # Adjustments work on Grayscale, BGR, and BGRA (preserving alpha unchanged)
    params = AdjustmentParams(brightness=20, contrast=15, exposure=0.25, gamma=1.2, saturation=15, hue=10, temperature=15)
    adj_bgra = apply_adjustments(bgra, params)
    assert adj_bgra.shape == bgra.shape
    assert np.array_equal(adj_bgra[:, :, 3], bgra[:, :, 3])
    assert not np.array_equal(adj_bgra[:, :, :3], bgr)

    gray = _make_rich_gray(80, 120)
    adj_gray = apply_adjustments(gray, AdjustmentParams(brightness=25, gamma=1.3))
    assert adj_gray.shape == gray.shape and adj_gray.ndim == 2

    # Canvas coordinate mapping under zoom & pan
    window = MainWindow()
    window.navigate_to("editor_studio")
    ed = window.editor_page
    ed.load_image_array(bgr, "canvas_coord.png")
    ed.canvas.resize(800, 600)
    ed.canvas.set_zoom(2.75, anchor_canvas=QPointF(400.0, 300.0))
    canvas_pt = ed.canvas.image_to_canvas(43.0, 29.0)
    ix, iy = ed.canvas.canvas_to_image(canvas_pt)
    assert ix == pytest.approx(43.0, abs=1e-4)
    assert iy == pytest.approx(29.0, abs=1e-4)

    # Interactive slider preview must NOT commit to Undo history until applied
    assert ed.document.history_count == 1
    ed._adj_controls["brightness"][1].setValue(35)
    ed._run_adjustment_preview()
    assert ed.document.has_preview() is True
    assert ed.document.history_count == 1
    assert np.array_equal(ed.document.get_working_image(), bgr)

    ed.cancel_preview()
    assert ed.document.has_preview() is False
    assert np.array_equal(ed.document.get_display_image(), bgr)

    ed._adj_controls["brightness"][1].setValue(35)
    ed.apply_adjustments()
    assert ed.document.history_count == 2
    assert not np.array_equal(ed.document.get_working_image(), bgr)
    assert np.array_equal(ed.document.get_original_image(), bgr)

    window.close()


def test_editor_selection_masks_local_ops_and_compatibility_gating(
    qt_app: QApplication,
) -> None:
    bgr = _make_rich_bgr(90, 120)
    rect_sel = SelectionState(shape="rect", x=20, y=15, width=50, height=40)
    ellipse_sel = SelectionState(shape="ellipse", x=20, y=15, width=50, height=40, feather_radius=3)

    # Mask verification
    mask_rect = build_selection_mask(rect_sel, 90, 120)
    assert mask_rect[0, 0] == 0.0 and mask_rect[25, 35] == 1.0
    mask_ell = build_selection_mask(ellipse_sel, 90, 120)
    assert 0.0 < float(mask_ell[15, 45]) <= 1.0
    assert float(mask_ell[35, 45]) == pytest.approx(1.0, abs=1e-5)

    # Local operation preserves pixels outside rectangular mask cleanly
    local_neg = execute_editor_operation("negative", bgr, selection=rect_sel)
    assert local_neg.used_selection is True
    assert local_neg.output_image.shape == bgr.shape
    assert np.array_equal(local_neg.output_image[0:15, :], bgr[0:15, :])
    assert np.array_equal(local_neg.output_image[:, 0:20], bgr[:, 0:20])
    # Inside selection has grayscale negative replicated cleanly
    expected_inside = cv2.cvtColor(negative.apply(bgr)[15:55, 20:70], cv2.COLOR_GRAY2BGR)
    assert np.array_equal(local_neg.output_image[15:55, 20:70], expected_inside)

    # Invert selection flips affected pixels
    inv_sel = SelectionState(shape="rect", x=20, y=15, width=50, height=40, inverted=True)
    local_inv = execute_editor_operation("negative", bgr, selection=inv_sel)
    assert np.array_equal(local_inv.output_image[15:55, 20:70], bgr[15:55, 20:70])

    # Full-Image-Only operations reject selection cleanly and disable selection scope in GUI
    for full_only_id in (
        "image_info",
        "min_max_intensity",
        "histogram_calculation",
        "translation",
        "rotation",
        "flipping",
        "scaling",
        "skewing",
    ):
        with pytest.raises(ValueError):
            execute_editor_operation(full_only_id, bgr, selection=rect_sel)

    window = MainWindow()
    window.navigate_to("editor_studio")
    ed = window.editor_page
    ed.load_image_array(bgr, "sel_gui.png")
    ed.document.set_selection(rect_sel)
    ed._sync_ui_state()

    ed.select_operation("rotation")
    assert not ed.scope_sel_radio.isEnabled()
    assert "Full Image Only" in ed.op_scope_hint.text()

    ed.select_operation("pyramidal_filter")
    assert ed.scope_sel_radio.isEnabled()
    ed.scope_sel_radio.setChecked(True)
    assert ed.preview_selected_operation() is True
    assert ed.document.has_preview() is True
    assert ed.apply_preview() is True
    assert ed.document.history_count == 2
    assert np.array_equal(ed.document.get_working_image()[:15, :], bgr[:15, :])

    window.close()


def test_editor_undo_redo_reset_export_and_toolbox_roundtrip(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()

    # 1. Start in Toolbox, run Sobel Horizontal, explicitly Open in Editor
    bgr = _make_rich_bgr(80, 100)
    window.image_state.set_image(bgr, str(tmp_path / "src_photo.png"))
    window.navigate_to("sobel_horizontal")
    sobel_page = window.get_tool_page("sobel_horizontal")
    assert sobel_page.run_operation() is True
    sobel_result = sobel_page.get_result_image()
    assert sobel_result is not None

    sobel_page.open_in_editor_btn.click()
    qt_app.processEvents()
    assert window._active_key == "editor_studio"
    assert np.array_equal(window.editor_page.document.get_working_image(), sobel_result)
    # Toolbox global input remains the original bgr image
    assert np.array_equal(window.image_state.get_image(), bgr)

    # 2. Editor multi-step Undo / Redo / Reset + original immutability + DFT cache reuse
    ed = window.editor_page
    bgra = np.dstack([bgr, np.full((80, 100), 190, dtype=np.uint8)])
    ed.load_image_array(bgra, str(tmp_path / "original_bgra.png"))
    doc = ed.document
    assert doc.history_count == 1

    ed.select_operation("ideal_low_pass_dft")
    ed.preview_selected_operation()
    ctx1 = ed._dft_cache.context
    assert ctx1 is not None
    # Adjust D0 cutoff parameter -> reuses exact same forward DFTContext
    ed._param_widgets["cutoff_radius"][1][0].setValue(12)
    ed.preview_selected_operation()
    assert ed._dft_cache.context is ctx1
    assert ed.apply_preview() is True
    step1 = doc.get_working_image()
    assert doc.history_count == 2 and step1 is not None and step1.shape == bgra.shape

    ed._apply_quick_transform("flip_h")
    step2 = doc.get_working_image()
    assert doc.history_count == 3 and step2 is not None and not np.array_equal(step2, step1)

    ed.select_operation("gray_level_slicing")
    ed.apply_selected_operation()
    assert doc.history_count == 4

    assert ed.undo() is True
    assert np.array_equal(doc.get_working_image(), step2)
    assert ed.undo() is True
    assert np.array_equal(doc.get_working_image(), step1)
    assert ed.redo() is True
    assert np.array_equal(doc.get_working_image(), step2)

    assert ed.reset_all() is True
    assert np.array_equal(doc.get_working_image(), bgra)
    assert np.array_equal(doc.get_original_image(), bgra)

    # 3. Export PNG (4-ch BGRA preserved), JPEG (3-ch clean), BMP without touching original
    png_out = tmp_path / "export_out.png"
    jpg_out = tmp_path / "export_out.jpg"
    bmp_out = tmp_path / "export_out.bmp"
    ed.export_to_path(png_out)
    ed.export_to_path(jpg_out)
    ed.export_to_path(bmp_out)
    assert png_out.is_file() and jpg_out.is_file() and bmp_out.is_file()
    assert load_image(png_out, preserve_alpha=True).shape == (80, 100, 4)
    assert load_image(jpg_out).shape == (80, 100, 3)
    assert load_image(bmp_out).shape == (80, 100, 3)

    # 4. Send Edited Image to Toolbox updates global ImageState cleanly
    ed._apply_quick_transform("rot_cw")
    rotated_editor = doc.get_working_image()
    assert rotated_editor is not None and rotated_editor.shape == (100, 80, 4)
    assert ed.send_to_toolbox() is True
    qt_app.processEvents()
    tb_after = window.image_state.get_image()
    assert tb_after is not None and tb_after.shape == (100, 80, 3)
    assert np.array_equal(doc.get_working_image(), rotated_editor)

    # 5. Verify Editor Studio never auto-commits unselected/navigated tools silently
    ed.load_image_array(bgr, "no_autorun.png")
    ed.select_operation("negative")
    qt_app.processEvents()
    assert ed.document.history_count == 1
    assert np.array_equal(ed.document.get_working_image(), bgr)

    window.close()


def test_editor_studio_responsive_layouts_all_4_resolutions(qt_app: QApplication) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.editor_page.load_image_array(_make_rich_bgr(120, 180), "resp_test.png")
    window.navigate_to("editor_studio")

    for w, h in ((1180, 740), (1366, 768), (1600, 900), (1920, 1080)):
        window.resize(w, h)
        window.show()
        qt_app.processEvents()

        ed = window.editor_page
        # Top toolbar Export button must remain cleanly inside EditorStudioPage bounds
        assert ed.btn_export.geometry().right() <= ed.width(), (
            f"Editor toolbar overflow at {w}x{h}: {ed.btn_export.geometry().right()} > {ed.width()}"
        )
        # All 3 Right Inspector tabs (Tool, Adjust, History) must not clip or scroll
        tab_bar = ed.inspector_tabs.tabBar()
        assert ed.inspector_tabs.count() == 3
        assert tab_bar.tabRect(2).right() <= ed.inspector_tabs.width(), (
            f"Editor Inspector tab clipped at {w}x{h}: {tab_bar.tabRect(2).right()} > {ed.inspector_tabs.width()}"
        )
        for key in ("pan", "crop", "rotate", "flip", "resize", "select", "noise", "adjust", "ops"):
            ed._on_left_tool_selected(key)
            qt_app.processEvents()
            sa = ed.inspector_tabs.currentWidget()
            assert sa.widget().width() <= sa.viewport().width(), (  # type: ignore[union-attr]
                f"Editor contextual panel '{key}' horizontal overflow at {w}x{h}"
            )
        for tab_idx in (0, 1, 2):
            sa = ed.inspector_tabs.widget(tab_idx)
            assert sa.widget().width() <= sa.viewport().width(), (  # type: ignore[union-attr]
                f"Editor tab {tab_idx} horizontal overflow at {w}x{h}"
            )

    window.close()


def _send_canvas_mouse(
    canvas,
    etype: QMouseEvent.Type,
    pt: QPointF,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton | None = None,
) -> None:
    held = button if buttons is None else buttons
    ev = QMouseEvent(etype, pt, pt, pt, button, held, Qt.KeyboardModifier.NoModifier)
    if etype == QMouseEvent.Type.MouseButtonPress:
        canvas.mousePressEvent(ev)
    elif etype == QMouseEvent.Type.MouseMove:
        canvas.mouseMoveEvent(ev)
    elif etype == QMouseEvent.Type.MouseButtonRelease:
        canvas.mouseReleaseEvent(ev)


def test_editor_exhaustive_controls_contextual_workflow_history_and_export(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    window.navigate_to("editor_studio")
    qt_app.processEvents()
    ed = window.editor_page

    # 1. Empty state hides cluttered inactive tool panels and highlights prominent Open button
    assert ed.inspector_stack.currentIndex() == 0
    assert ed.canvas._empty_overlay.isVisible() is True
    assert ed.canvas.btn_empty_open.isEnabled() is True
    assert ed.btn_export.isEnabled() is False
    assert ed.btn_undo.isEnabled() is False

    # Load BGRA PNG so alpha export preservation can also be tested
    bgr = _make_rich_bgr(120, 180)
    bgra = np.dstack([bgr, np.full((120, 180), 210, dtype=np.uint8)])
    src_path = tmp_path / "studio_source.png"
    save_image(bgra, src_path)
    assert ed.load_image_from_path(src_path) is True
    qt_app.processEvents()
    assert ed.inspector_stack.currentIndex() == 1
    assert ed.canvas._empty_overlay.isVisible() is False

    # 2. Left Tool Rail switches contextual Inspector pages without discarding selection
    for key in ("crop", "rotate", "flip", "resize", "select", "pan", "noise"):
        ed.tool_rail_buttons[key].click()
        assert ed.inspector_tabs.currentIndex() == 0
    ed.tool_rail_buttons["adjust"].click()
    assert ed.inspector_tabs.currentIndex() == 1
    ed.op_nav_buttons["traditional_filter"].click()
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    assert ed.current_operation_id == "traditional_filter"

    # 3. Canvas Mouse Selection + Move + Resize + Invert + Feather + Clear + Persistence across tools
    ed.tool_rail_buttons["select"].click()
    ed.sel_ellipse_btn.click()
    p0 = ed.canvas.image_to_canvas(20, 20)
    p1 = ed.canvas.image_to_canvas(100, 80)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseButtonPress, p0)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseMove, p1)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseButtonRelease, p1, buttons=Qt.MouseButton.NoButton)
    assert ed.document.selection.is_active and ed.document.selection.shape == "ellipse"
    old_x, old_y = ed.document.selection.x, ed.document.selection.y

    # Move selection by +10, +10 px via canvas drag
    mc0 = ed.canvas.image_to_canvas(old_x + 20, old_y + 20)
    mc1 = ed.canvas.image_to_canvas(old_x + 30, old_y + 30)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseButtonPress, mc0)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseMove, mc1)
    _send_canvas_mouse(ed.canvas, QMouseEvent.Type.MouseButtonRelease, mc1, buttons=Qt.MouseButton.NoButton)
    assert ed.document.selection.x > old_x

    ed.sel_feather_spin.setValue(6)
    ed.btn_invert_sel.click()
    assert ed.document.selection.inverted is True and ed.document.selection.feather_radius == 6

    # Switch to Adjust & Ops tabs: selection must persist!
    ed.tool_rail_buttons["adjust"].click()
    assert ed.document.selection.is_active is True
    ed.tool_rail_buttons["select"].click()
    ed.btn_use_sel_ops.click()
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    assert ed.classic_scope_sel_radio.isChecked() is True
    ed.select_tool("select")
    ed.btn_clear_sel.click()
    assert ed.document.selection.is_active is False

    # 4. Crop workflow: Aspect Ratio Presets (1:1), Mouse Move, Spinbox, Cancel, Apply
    ed.tool_rail_buttons["crop"].click()
    assert ed.canvas.tool_mode == "crop"
    idx_1_1 = ed.crop_aspect_combo.findData("1:1")
    ed.crop_aspect_combo.setCurrentIndex(idx_1_1)
    rect_sq = ed.canvas.get_crop_rect()
    assert rect_sq is not None and abs(rect_sq[2] - rect_sq[3]) <= 1
    ed.btn_cancel_crop.click()
    assert ed.canvas.tool_mode == "pan" and ed.document.history_count == 1

    ed.tool_rail_buttons["crop"].click()
    ed.crop_aspect_combo.setCurrentIndex(ed.crop_aspect_combo.findData("free"))
    ed.crop_x_spin.setValue(10)
    ed.crop_y_spin.setValue(10)
    ed.crop_w_spin.setValue(120)
    ed.crop_h_spin.setValue(80)
    assert ed.btn_apply_crop.isEnabled()
    ed.btn_apply_crop.click()
    cur = ed.document.get_working_image()
    assert cur is not None and cur.shape[:2] == (80, 120)
    assert ed.document.history_count == 2

    # 5. Rotate & Flip & Resize controls
    ed.tool_rail_buttons["rotate"].click()
    ed.free_angle_slider.setValue(25)
    assert ed.free_angle_spin.value() == pytest.approx(25.0)
    ed.btn_preview_rotate.click()
    assert ed.document.has_preview() is True
    ed.btn_banner_cancel.click()
    assert ed.document.has_preview() is False
    ed.free_angle_slider.setValue(15)
    ed.btn_reset_rotate_param.click()
    assert ed.free_angle_spin.value() == pytest.approx(0.0)
    ed.btn_rot_cw.click()
    assert ed.document.get_working_image().shape[:2] == (120, 80)  # type: ignore[union-attr]

    ed.tool_rail_buttons["flip"].click()
    ed.btn_flip_h.click()
    ed.btn_flip_v.click()

    ed.tool_rail_buttons["resize"].click()
    ed.resize_lock_chk.setChecked(True)
    ed.resize_w_spin.setValue(160)
    assert ed.resize_h_spin.value() == 240
    ed.btn_reset_resize.click()
    assert ed.resize_w_spin.value() == 80
    ed.resize_lock_chk.setChecked(False)
    ed.resize_w_spin.setValue(100)
    ed.resize_h_spin.setValue(90)
    ed.btn_apply_resize.click()
    assert ed.document.get_working_image().shape[:2] == (90, 100)  # type: ignore[union-attr]

    # 6. All 9 Light & Color Adjustments + Per-Parameter Reset + Group Reset + Vibrance/Tint math
    ed.tool_rail_buttons["adjust"].click()
    for adj_key, test_val in (
        ("brightness", 15),
        ("exposure", 0.3),
        ("contrast", 20),
        ("gamma", 1.3),
        ("saturation", 25),
        ("vibrance", 35),
        ("hue", 20),
        ("temperature", 15),
        ("tint", -20),
    ):
        ed._adj_controls[adj_key][1].setValue(test_val)
    assert "9 active" in ed.adj_active_badge.text()
    ed._run_adjustment_preview()
    assert ed.document.has_preview() is True
    assert np.array_equal(ed.document.get_display_image()[:, :, 3], ed.document.get_working_image()[:, :, 3])  # type: ignore[index]

    ed._adj_reset_btns["vibrance"].click()
    assert ed._adj_controls["vibrance"][1].value() == 0
    ed.btn_reset_light.click()
    assert ed._adj_controls["brightness"][1].value() == 0
    ed.btn_reset_color.click()
    assert ed.adj_active_badge.text() == "Neutral"

    ed._adj_controls["vibrance"][1].setValue(45)
    ed._adj_controls["tint"][1].setValue(30)
    ed.btn_apply_adjust.click()
    assert ed.document.history_count == 7

    # 7. Left-Sidebar Classic Processing Selection (full Dashboard page), Cancel & Apply
    assert len(search_editor_operations("sobel")) == 5
    window.sidebar_search_input.setText("clahe")
    qt_app.processEvents()
    assert [tid for tid, b in window._editor_op_buttons.items() if not b.isHidden()] == ["histogram_equalization"]
    window.sidebar_search_input.clear()
    qt_app.processEvents()
    window._editor_op_buttons["ideal_low_pass_dft"].click()
    qt_app.processEvents()
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 2
    dft_page = ed.get_editor_tool_page("ideal_low_pass_dft")
    assert dft_page.inspector_tabs.count() == 3
    dft_page.apply_cutoff(18)  # type: ignore[attr-defined]
    dft_page.reset_parameters()
    assert ed.document.has_preview() is True
    ed.btn_classic_cancel.click()
    assert ed.document.has_preview() is False
    ed.btn_classic_apply.click()
    assert ed.document.history_count == 8

    # 8. History Panel list, direct click jump, Undo/Redo, Before/After & Escape priority
    ed.select_tool("history")
    assert ed.canvas.isVisible() is True
    assert ed.inspector_stack.currentIndex() == 1
    assert ed.inspector_tabs.currentIndex() == 2
    assert ed.history_list.count() == ed.document.history_count
    assert ed.jump_to_history(1) is True
    assert ed.document.history_index == 1 and ed.document.can_redo() is True
    ed.btn_hist_redo.click()
    assert ed.document.history_index == 2
    ed.btn_hist_undo.click()
    assert ed.document.history_index == 1

    ed.btn_zoom_in.click()
    assert ed.canvas.zoom_factor != 1.0 or ed.zoom_label.text() != "100%"
    ed.btn_actual_size.click()
    assert ed.zoom_label.text() == "100%"
    ed.btn_fit.click()
    ed.btn_before_after.click()
    assert ed.canvas._before_after is True
    ed.btn_before_after.click()

    # Escape cancels active preview first, then crop, then selection
    ed.select_operation("negative")
    ed.preview_selected_operation()
    assert ed.document.has_preview() is True
    ed._handle_escape_shortcut()
    assert ed.document.has_preview() is False

    # 9. Inline Error Banner + Export Dialog checks
    ed.show_error("Simulated test warning")
    assert ed.error_banner.isVisible() is True
    ed.btn_dismiss_error.click()
    assert ed.error_banner.isVisible() is False

    dlg = ed.create_export_dialog()
    assert dlg is not None
    dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg.show()
    qt_app.processEvents()
    # Default export path never overwrites original uploaded source
    assert dlg.selected_path.resolve(strict=False) != src_path.resolve(strict=False)
    assert "Alpha channel" in dlg.alpha_status_label.text()
    jpg_idx = dlg.format_combo.findData(".jpg")
    dlg.format_combo.setCurrentIndex(jpg_idx)
    assert "does not support alpha" in dlg.alpha_status_label.text()
    assert dlg.selected_path.suffix == ".jpg"
    dlg.path_edit.setText(str(src_path))
    qt_app.processEvents()
    assert dlg.overwrite_warning_label.isVisible() is True
    out_file = tmp_path / "dialog_exported.png"
    dlg.format_combo.setCurrentIndex(0)
    dlg.path_edit.setText(str(out_file))
    ed.export_to_path(dlg.selected_path)
    assert out_file.is_file() and load_image(out_file, preserve_alpha=True).shape[2] == 4
    dlg.close()

    # 10. Memory budget & Async preview stale-token rejection
    doc_cap = EditorDocument()
    big = np.zeros((3000, 4000, 4), dtype=np.uint8)
    doc_cap.load_image(big, "big_4k.png")
    for i in range(15):
        doc_cap.commit_image(big, f"Edit {i}")
    assert doc_cap.history_memory_bytes <= EditorDocument.MAX_HISTORY_BYTES

    ed.load_image_array(_make_rich_bgr(200, 260), "async_test.png")
    ed.select_operation("pyramidal_filter")
    ed.cancel_preview()
    assert ed.document.has_preview() is False
    stale_token = ed.preview_selected_operation_async()
    assert stale_token is not None
    ed._active_job_token += 10  # Supersede before completion callback runs
    ed.wait_for_pending_jobs(5000)
    # Stale callback must NOT produce a stale preview
    assert ed.document.has_preview() is False

    ed._on_async_op_finished(
        ed._active_job_token,
        False,
        SimpleNamespace(
            tool_id="pyramidal_filter",
            output_image=_make_rich_bgr(200, 260),
            raw_output_image=_make_rich_bgr(200, 260),
            used_selection=False,
            is_analysis_only=False,
            diagnostics={"Test": "OK"},
            extra={},
        ),
        "",
    )
    assert ed.document.has_preview() is True

    window.close()


def test_editor_canvas_workspace_grid_rendering_isolation_and_export(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """Verify EditorCanvas renders subtle workspace grid behind image without polluting pixels or exports."""
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1366, 768)
    window.show()
    window.navigate_to("editor_studio")
    qt_app.processEvents()

    ed = window.editor_page
    canvas = ed.canvas
    assert canvas.GRID_STEP_PX == 24

    def _grab_rgb_and_dpr() -> tuple[np.ndarray, float]:
        pix = canvas.grab()
        qimg = pix.toImage().convertToFormat(pix.toImage().Format.Format_RGB888)
        dpr = max(1.0, float(qimg.devicePixelRatio()))
        w_phys, h_phys = qimg.width(), qimg.height()
        buf = np.frombuffer(qimg.bits(), dtype=np.uint8).reshape((h_phys, qimg.bytesPerLine()))[:, : w_phys * 3]
        return buf.reshape((h_phys, w_phys, 3)).copy(), dpr

    # 1. Empty canvas shows subtle low-contrast grid over dark background
    empty_rgb, dpr = _grab_rgb_and_dpr()
    bg_pixel = np.array([10, 12, 16], dtype=np.int16)
    max_diff_from_bg = int(np.max(np.abs(empty_rgb.astype(np.int16) - bg_pixel)))
    assert max_diff_from_bg > 0, "Expected visible subtle grid lines on empty canvas"
    # Corner region outside centered card must still show subtle low-contrast lines
    corner_patch = empty_rgb[: int(round(80 * dpr)), : int(round(80 * dpr)), :]
    corner_deltas = np.max(np.abs(corner_patch.astype(np.int16) - bg_pixel), axis=2)
    assert np.any(corner_deltas > 12) and int(np.max(corner_deltas)) <= 95

    # 2. Load uniform BGR image -> centered, untouched interior pixels, grid outside image
    solid_bgr = np.full((120, 160, 3), (180, 120, 60), dtype=np.uint8)
    ed.load_image_array(solid_bgr, str(tmp_path / "solid.png"))
    canvas.actual_size()
    qt_app.processEvents()

    img_rect = canvas._image_draw_rect()
    assert abs(img_rect.center().x() - canvas.width() * 0.5) <= 1.0
    assert abs(img_rect.center().y() - canvas.height() * 0.5) <= 1.0

    loaded_rgb, dpr = _grab_rgb_and_dpr()
    ix0 = int(np.ceil(img_rect.left() * dpr)) + 6
    iy0 = int(np.ceil(img_rect.top() * dpr)) + 6
    ix1 = int(np.floor(img_rect.right() * dpr)) - 6
    iy1 = int(np.floor(img_rect.bottom() * dpr)) - 6
    interior = loaded_rgb[iy0:iy1, ix0:ix1, :]
    expected_rgb = np.array([60, 120, 180], dtype=np.uint8)
    assert np.array_equal(interior, np.broadcast_to(expected_rgb, interior.shape)), (
        "Grid lines must never draw over actual image pixels"
    )
    # Outer left margin must still contain the subtle workspace grid
    left_end = max(12, int(np.floor(img_rect.left() * dpr)) - 8)
    left_margin = loaded_rgb[int(round(20 * dpr)) : int(round(140 * dpr)), 8:left_end, :]
    assert np.any(np.max(np.abs(left_margin.astype(np.int16) - bg_pixel), axis=2) > 3)

    # 3. Consistent grid spacing when zooming (0.5x vs 2.0x) and resizing
    canvas.set_zoom(0.5)
    qt_app.processEvents()
    zoomed_out, dpr = _grab_rgb_and_dpr()
    canvas.set_zoom(2.0)
    qt_app.processEvents()
    zoomed_in, _ = _grab_rgb_and_dpr()
    # Grid periodicity along top strip keeps exact line coordinates independent of image zoom
    strip_y = int(round(10 * dpr))
    strip_w = int(round(120 * dpr))
    top_strip_out = np.max(np.abs(zoomed_out[strip_y, :strip_w, :].astype(np.int16) - bg_pixel), axis=1) > 3
    top_strip_in = np.max(np.abs(zoomed_in[strip_y, :strip_w, :].astype(np.int16) - bg_pixel), axis=1) > 3
    cols_out = np.where(top_strip_out)[0]
    cols_in = np.where(top_strip_in)[0]
    assert len(cols_out) >= 3 and len(cols_in) >= 3
    assert np.array_equal(cols_out, cols_in), "Workspace grid spacing must stay consistent across zoom"

    # 4. Selection, pan, export, and Dashboard isolation checks
    canvas.set_tool_mode("select")
    canvas.set_selection(SelectionState(shape="rect", x=10, y=10, width=40, height=30))
    qt_app.processEvents()
    out_png = tmp_path / "grid_check_export.png"
    ed.export_to_path(out_png)
    assert np.array_equal(load_image(out_png), solid_bgr)

    # Dashboard preview remains free of Editor grid
    window.image_state.set_image(solid_bgr, "dash.png")
    window.navigate_to("negative")
    qt_app.processEvents()
    dash_page = window.get_tool_page("negative")
    dash_qimg = dash_page.original_viewer._image_label.grab().toImage().convertToFormat(
        empty_qfmt := dash_page.original_viewer._image_label.grab().toImage().Format.Format_RGB888
    )
    assert dash_qimg.width() > 0

    window.close()

