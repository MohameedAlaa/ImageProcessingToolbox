# ============================================================
# PIXELLAB TESTS: PDF-VERIFIED ACADEMIC LECTURE COMPLETION SUITE (W1-W12)
# SEARCH TAG: PX:TEST:ACADEMIC_LECTURE_COMPLETION
# PURPOSE: Deterministic numerical tests for every new algorithm, lecture PDF example,
#          border mode, non-centered anchor, Huffman bitstream/corruption, and zoom/pan mapping.
# ============================================================
"""Deterministic numerical & edge-case tests verifying all 11 CMPn332 lecture PDFs (W1&2-W12)."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from operations.basics import connectivity_analysis, image_info
from operations.edges import laplacian, sobel_gradient_pipeline, sobel_horizontal, sobel_vertical
from operations.frequency_domain import ideal_low_pass
from operations.histogram import contrast_stretching, histogram_calculation, histogram_equalization
from operations.intensity import bit_plane_slicing, gray_level_slicing, logarithmic, negative, power_gamma
from operations.morphology import closing, dilation, erosion, morphological_gradient, opening, structuring_element
from operations.segmentation import huffman_compression, iterative_thresholding, region_growing
from operations.smoothing import (
    border_handling,
    circular_filter,
    cone_filter,
    gaussian_filter,
    max_filter,
    median_filter,
    min_filter,
    pyramidal_filter,
    traditional_filter,
)
from ui.editor.editor_canvas import EditorCanvas
from ui.styles.theme import build_stylesheet

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---------------------------------------------------------------------------
# W1&2 / W3: Image Information, Dynamic Range & Zoom/Pan Pixel Mapping
# ---------------------------------------------------------------------------
def test_w3_image_info_includes_intensity_and_dynamic_range() -> None:
    img = np.array([[10, 50, 200], [30, 120, 240]], dtype=np.uint8)
    info = image_info.apply(img, row=1, col=2)
    assert info["width"] == 3
    assert info["height"] == 2
    assert info["total_pixels"] == 6
    assert info["channels"] == 1
    assert info["dtype"] == "uint8"
    assert info["intensity_min"] == 10
    assert info["intensity_max"] == 240
    assert info["intensity_range"] == (10, 240)
    assert info["dynamic_range"] == 230
    assert info["pixel_value"] == 240


def test_w3_editor_canvas_pixel_mapping_under_zoom_and_pan() -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet())
    canvas = EditorCanvas()
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    canvas.resize(400, 300)
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    canvas.set_images(img, img, reset_view=True)
    canvas.set_zoom(2.0)
    canvas._pan = QPointF(25.0, -15.0)

    # Round-trip image pixel center (row=37, col=64) -> canvas -> pixel
    pt = canvas.image_to_canvas(64.5, 37.5)
    assert canvas.canvas_to_pixel(pt) == (37, 64)
    # Out-of-bounds returns None
    oob = canvas.image_to_canvas(-5.0, -5.0)
    assert canvas.canvas_to_pixel(oob) is None


# ---------------------------------------------------------------------------
# W4 & W5: Adjacency, Distances, Shortest m-Path, and CCL (Exact PDF Examples)
# ---------------------------------------------------------------------------
def test_w4_pdf_page1_adjacency_and_ccl() -> None:
    grid = connectivity_analysis.LECTURE_W4_MATRIX
    v_set = connectivity_analysis.LECTURE_W4_V_SET
    # W4 p.1: f(2,2)=1 -> 4-adjacent to (1,2), (3,2), (2,3); diagonal (1,3) & (3,3) NOT m-adjacent
    assert connectivity_analysis.check_adjacency(grid, (2, 2), (1, 2), v_set=v_set)["adjacent_4"] is True
    assert connectivity_analysis.check_adjacency(grid, (2, 2), (1, 3), v_set=v_set) == {
        "adjacent_4": False,
        "adjacent_8": True,
        "adjacent_m": False,
    }
    assert connectivity_analysis.check_adjacency(grid, (2, 2), (3, 3), v_set=v_set)["adjacent_m"] is False
    # 4-adjacency CCL merges L1=L2 into 1 connected component
    ccl = connectivity_analysis.connected_components(grid, connectivity="4", v_set=v_set)
    assert ccl["num_components"] == 1


def test_w5_pdf_page1_2_distances_m_path_and_ccl() -> None:
    grid = connectivity_analysis.LECTURE_W5_SUBIMAGE
    v_set = connectivity_analysis.LECTURE_W5_V_SET
    # 1. 4-adjacency CCL -> 1 merged component of 13 pixels
    ccl = connectivity_analysis.connected_components(grid, connectivity="4", v_set=v_set)
    assert ccl["num_components"] == 1
    assert ccl["foreground_pixels"] == 13
    # 2. Chessboard D8((2,0), (0,2)) = 2
    assert connectivity_analysis.compute_distances((2, 0), (0, 2))["chessboard"] == 2.0
    # 3. City Block D4((1,2), (3,3)) = 3
    assert connectivity_analysis.compute_distances((1, 2), (3, 3))["city_block"] == 3.0
    # 4. Euclidean De((3,2), (2,5)) = sqrt(10) ≈ 3.1623
    assert math.isclose(connectivity_analysis.compute_distances((3, 2), (2, 5))["euclidean"], math.sqrt(10), rel_tol=1e-6)
    # 5 & 6. Dm((2,0),(0,2)) and Dm((1,2),(3,3)) -> Not Possible
    mp5 = connectivity_analysis.shortest_m_path(grid, (2, 0), (0, 2), v_set=v_set)
    assert mp5["possible"] is False and mp5["status"] == "Not Possible"
    mp6 = connectivity_analysis.shortest_m_path(grid, (1, 2), (3, 3), v_set=v_set)
    assert mp6["possible"] is False and mp6["status"] == "Not Possible"
    # 7. Dm((1,1), (2,3)) -> path [(1,1), (2,1), (2,2), (2,3)], length 3
    mp7 = connectivity_analysis.shortest_m_path(grid, (1, 1), (2, 3), v_set=v_set)
    assert mp7["possible"] is True
    assert mp7["length"] == 3
    assert mp7["path"] == [(1, 1), (2, 1), (2, 2), (2, 3)]


def test_w4_strict_m_adjacency_diagonal_allowed_when_common_n4_empty() -> None:
    grid = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    adj = connectivity_analysis.check_adjacency(grid, (0, 0), (1, 1), v_set={1})
    assert adj == {"adjacent_4": False, "adjacent_8": True, "adjacent_m": True}
    mp = connectivity_analysis.shortest_m_path(grid, (0, 0), (1, 1), v_set={1})
    assert mp["possible"] is True and mp["length"] == 1


# ---------------------------------------------------------------------------
# W6: Histogram, Histogram Equalization & Piecewise Contrast Stretching
# ---------------------------------------------------------------------------
def test_w6_pdf_page1_histogram_example() -> None:
    mat = np.array(
        [[0, 50, 2, 3], [5, 5, 2, 2], [5, 2, 3, 5], [10, 50, 3, 0]],
        dtype=np.uint8,
    )
    res = histogram_calculation.apply(mat)
    assert res["non_zero_counts"] == {0: 2, 2: 4, 3: 3, 5: 4, 10: 1, 50: 2}


def test_w6_pdf_page2_6bit_histogram_equalization_formula() -> None:
    # W6 p.2: 6-bit (L=64), 50x80=4000 pixels: 15:100, 22:500, 29:1500, 30:1000, 42:900
    counts = {15: 100, 22: 500, 29: 1500, 30: 1000, 42: 900}
    total = 4000
    cdf = 0.0
    mapped: dict[int, int] = {}
    for rk in sorted(counts):
        cdf += counts[rk] / total
        mapped[rk] = int(round(63.0 * cdf))
    assert mapped == {15: 2, 22: 9, 29: 33, 30: 49, 42: 63}


def test_w6_pdf_page2_3_contrast_stretching_exact_matrix() -> None:
    # Exact 3-bit (L=8) 4x4 matrix from W6 pp. 2-3 with r1=3, r2=5, s1=2, s2=6
    src = np.array(
        [[4, 3, 5, 2], [3, 6, 4, 6], [2, 2, 6, 5], [7, 6, 4, 1]],
        dtype=np.uint8,
    )
    expected = np.array(
        [[4, 2, 6, 1], [2, 7, 4, 7], [1, 1, 7, 6], [7, 7, 4, 1]],
        dtype=np.uint8,
    )
    tf = contrast_stretching.compute_transfer_function(3, 5, 2, 6, levels=8)
    assert math.isclose(tf["alpha"], 2.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(tf["beta"], 2.0, rel_tol=1e-6)
    assert math.isclose(tf["gamma"], 0.5, rel_tol=1e-6)
    out = contrast_stretching.apply_discrete(src, 3, 5, 2, 6, levels=8)
    np.testing.assert_array_equal(out, expected)


def test_w6_contrast_stretching_zero_division_and_validation() -> None:
    # Degenerate breakpoints r1==0, r1==r2, r2==L-1 must not raise ZeroDivisionError
    tf = contrast_stretching.compute_transfer_function(0, 0, 0, 255, levels=256)
    assert tf["lut"].shape == (256,)
    tf2 = contrast_stretching.compute_transfer_function(128, 255, 100, 255, levels=256)
    assert tf2["gamma"] == 0.0
    with pytest.raises(ValueError):
        contrast_stretching.compute_transfer_function(100, 50, 10, 200, levels=256)
    with pytest.raises(ValueError):
        contrast_stretching.compute_transfer_function(10, 20, 200, 100, levels=256)


# ---------------------------------------------------------------------------
# W7: Intensity Transformations & Bit-Plane Reconstruction
# ---------------------------------------------------------------------------
def test_w7_bit_plane_extraction_and_reconstruction() -> None:
    img = np.array([[205, 99, 67], [156, 55, 43], [234, 12, 89], [100, 200, 55]], dtype=np.uint8)
    # W7 p.5: Negative at (3,1): 255 - 200 = 55
    assert int(negative.apply(img)[3, 1]) == 55
    # W7 p.5: Bit plane 7 (mask 128) at (1,1) where r=55 -> 0
    assert int(bit_plane_slicing.apply(img, mask=128)[1, 1]) == 0
    # Reconstruct from all 8 bit planes equals exact original
    all_planes = bit_plane_slicing.reconstruct_planes(img, list(range(8)))
    np.testing.assert_array_equal(all_planes, img)
    # Reconstruct from top 4 MSBs equals img & 0xF0
    msb4 = bit_plane_slicing.reconstruct_planes(img, [4, 5, 6, 7])
    np.testing.assert_array_equal(msb4, (img & 0xF0).astype(np.uint8))
    # Gray-level slicing both variants
    sliced_suppress = gray_level_slicing.apply(img, lower=20, upper=80, mode="suppress", outside_value=10)
    assert int(sliced_suppress[3, 2]) == 255  # r=55 in (20,80)
    assert int(sliced_suppress[0, 0]) == 10   # r=205 outside -> C=10
    sliced_preserve = gray_level_slicing.apply(img, lower=20, upper=80, mode="preserve")
    assert int(sliced_preserve[0, 0]) == 205


# ---------------------------------------------------------------------------
# W8 & W11: Exact Low-Pass Kernels & Border Handling (Ignore, Reflection, Null)
# ---------------------------------------------------------------------------
def test_w8_pdf_page1_2_averaging_border_modes() -> None:
    # Exact 5x5 matrix from W8 pp. 1-2
    mat = np.array(
        [
            [255, 255, 255, 0, 0],
            [255, 50, 255, 0, 0],
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
        ],
        dtype=np.uint8,
    )
    # 1. Ignore: border preserved, interior (1,1) = round((50 + 8*255)/9) = 232
    out_ign = traditional_filter.apply(mat, border_mode=border_handling.BORDER_IGNORE)
    np.testing.assert_array_equal(out_ign[0, :], mat[0, :])
    np.testing.assert_array_equal(out_ign[:, 0], mat[:, 0])
    assert int(out_ign[1, 1]) == 232
    # 2. Null (zero padding): corner (0,0) = round((255+255+255+50)/9) = 91
    out_null = traditional_filter.apply(mat, border_mode=border_handling.BORDER_NULL)
    assert int(out_null[0, 0]) == 91
    assert int(out_null[1, 1]) == 232
    # 3. Reflection (BORDER_REFLECT_101): exact W8 p.2 values (0,0)=164, (0,1)=209, (0,2)=124, (0,3)=85, (0,4)=0
    out_refl = traditional_filter.apply(mat, border_mode=border_handling.BORDER_REFLECTION)
    assert [int(out_refl[0, c]) for c in range(5)] == [164, 209, 124, 85, 0]
    assert int(out_refl[1, 1]) == 232


def test_w8_all_five_kernels_and_order_stats_border_modes() -> None:
    img = np.full((9, 9), 200, dtype=np.uint8)
    for mod in (traditional_filter, gaussian_filter, circular_filter, pyramidal_filter, cone_filter):
        for bm in border_handling.VALID_BORDER_MODES:
            out = mod.apply(img, border_mode=bm)
            assert out.shape == img.shape and out.dtype == np.uint8
        # Null padding darkens corner pixels compared to constant interior
        assert int(mod.apply(img, border_mode="null")[0, 0]) < 200
    for mod in (median_filter, min_filter, max_filter):
        for bm in border_handling.VALID_BORDER_MODES:
            out = mod.apply(img, border_mode=bm)
            assert out.shape == img.shape and out.dtype == np.uint8
        assert int(min_filter.apply(img, border_mode="null")[0, 0]) == 0


# ---------------------------------------------------------------------------
# W9: Complete 6-Stage Sobel Pipeline (Exact PDF p.1 Example)
# ---------------------------------------------------------------------------
def test_w9_pdf_page1_sobel_pipeline_signed_derivatives() -> None:
    # Exact 5x5 step-edge matrix from W9 p.1
    mat = np.array(
        [
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
            [255, 255, 255, 0, 0],
        ],
        dtype=np.uint8,
    )
    det = sobel_gradient_pipeline.apply_detailed(mat, threshold=128)
    # Signed CV_32F preserved: pixel(1,2)_Gx == -1020, Gy == 0, mag == 1020
    assert det["gx_signed"].dtype == np.float32
    assert math.isclose(float(det["gx_signed"][1, 2]), -1020.0, abs_tol=1e-3)
    assert math.isclose(float(det["gy_signed"][1, 2]), 0.0, abs_tol=1e-3)
    assert math.isclose(float(det["gradient_magnitude"][1, 2]), 1020.0, abs_tol=1e-3)
    assert int(det["normalized_output"][1, 2]) == 255
    assert int(det["thresholded_output"][1, 2]) == 255
    assert int(det["thresholded_output"][1, 1]) == 0


# ---------------------------------------------------------------------------
# W10: Frequency Domain DFT Exposes Padded Input Stage
# ---------------------------------------------------------------------------
def test_w10_dft_exposes_padded_input_stage() -> None:
    img = np.random.default_rng(42).integers(0, 256, size=(37, 43), dtype=np.uint8)
    res = ideal_low_pass.apply(img, cutoff_radius=12, preserve_color=False)
    assert res.padded_input is not None
    assert res.padded_input.shape == res.padded_shape
    assert res.padded_input.dtype == np.uint8
    assert res.processed_image.shape == img.shape


# ---------------------------------------------------------------------------
# W11: Morphology Anchor, Opening, Closing, Morphological Gradient
# ---------------------------------------------------------------------------
def test_w11_morphology_anchor_opening_closing_gradient() -> None:
    # Small binary image with a bright speck and a larger square with an interior hole
    img = np.zeros((31, 31), dtype=np.uint8)
    img[10:21, 10:21] = 255
    img[15, 15] = 0  # interior dark hole
    img[2, 2] = 255  # isolated bright speck

    # Opening removes isolated speck
    op = opening.apply_detailed(img, threshold=128, kernel_width=3, kernel_height=3, shape="rect")
    assert int(op["output_image"][2, 2]) == 0
    assert op["eroded_image"] is not None

    # Closing fills interior hole
    cl = closing.apply_detailed(img, threshold=128, kernel_width=3, kernel_height=3, shape="rect")
    assert int(cl["output_image"][15, 15]) == 255
    assert cl["dilated_image"] is not None

    # Morphological gradient isolates boundary, interior center of solid block is 0
    solid = np.zeros((31, 31), dtype=np.uint8)
    solid[10:21, 10:21] = 255
    grad = morphological_gradient.apply_detailed(solid, threshold=128, kernel_width=3, kernel_height=3)
    assert int(grad["output_image"][15, 15]) == 0
    assert int(grad["output_image"][10, 15]) == 255

    # Non-centered anchor shifts dilation asymmetrically compared to centered anchor
    dot = np.zeros((15, 15), dtype=np.uint8)
    dot[7, 7] = 255
    dil_center = dilation.apply(dot, threshold=128, kernel_width=3, kernel_height=3, anchor_x=-1, anchor_y=-1)
    dil_tl = dilation.apply(dot, threshold=128, kernel_width=3, kernel_height=3, anchor_x=0, anchor_y=0)
    assert not np.array_equal(dil_center, dil_tl)
    with pytest.raises(ValueError):
        structuring_element.validate_anchor(5, 0, 3, 3)


# ---------------------------------------------------------------------------
# W12: Iterative Thresholding, Region Growing, and Real Huffman Compression
# ---------------------------------------------------------------------------
def test_w12_pdf_page1_iterative_thresholding_and_empty_group() -> None:
    mat = region_growing.LECTURE_W12_MATRIX
    det = iterative_thresholding.apply_detailed(mat, initial_threshold=None, delta_t=0.5)
    assert det["converged"] is True
    assert math.isclose(det["final_threshold"], 145.5, abs_tol=1.0)
    assert det["iterations"] >= 1
    assert det["output_image"].shape == mat.shape
    # Empty-group safety on constant image
    flat = np.full((10, 10), 120, dtype=np.uint8)
    det_flat = iterative_thresholding.apply_detailed(flat)
    assert det_flat["converged"] is True
    assert det_flat["stop_reason"] == "empty_group"


def test_w12_pdf_page2_region_growing_seed_and_neighbor() -> None:
    mat = region_growing.LECTURE_W12_MATRIX
    # Default lecture prompt rule: |candidate - seed(87)| <= 10 -> 7 pixels (excludes 100 since |100-87|=13)
    det_seed = region_growing.apply_detailed(mat, seed_x=2, seed_y=2, tolerance=10, connectivity="4", criterion="seed")
    assert det_seed["seed_intensity"] == 87
    assert det_seed["region_size"] == 7
    assert int(det_seed["output_image"][2, 2]) == 255
    assert int(det_seed["output_image"][3, 3]) == 0
    # W12 p.2 neighbor rule: |candidate - neighbor| <= 10 -> 8 pixels (includes (3,3)=100 via 95/97)
    det_nb = region_growing.apply_detailed(mat, seed_x=2, seed_y=2, tolerance=10, connectivity="4", criterion="neighbor")
    assert det_nb["region_size"] == 8
    assert int(det_nb["output_image"][3, 3]) == 255


def test_w12_pdf_page5_huffman_exact_example_and_corruption() -> None:
    # Exact Lecture W12 p.5 example: 10:36, 50:90, 75:54, 100:270, 180:90, 200:360
    ex = huffman_compression.run_lecture_huffman_example()
    assert math.isclose(ex["l_avg"], 2.2, abs_tol=1e-9)
    assert math.isclose(ex["cr_theoretical"], 8.0 / 2.2, abs_tol=1e-6)
    assert ex["metrics"]["rmse"] == 0.0
    assert math.isinf(ex["metrics"]["psnr"])
    np.testing.assert_array_equal(ex["image"], ex["reconstructed"])

    # Real bitstream encode/decode on arbitrary image + single-symbol flat image
    rng_img = np.random.default_rng(7).integers(0, 256, size=(32, 40), dtype=np.uint8)
    enc = huffman_compression.encode_huffman(rng_img)
    dec = huffman_compression.decode_huffman(enc["artifact"])
    np.testing.assert_array_equal(dec, rng_img)

    flat = np.full((12, 12), 77, dtype=np.uint8)
    enc_flat = huffman_compression.encode_huffman(flat)
    np.testing.assert_array_equal(huffman_compression.decode_huffman(enc_flat["artifact"]), flat)

    # Corrupt stream validation (flipped byte, bad magic, truncated)
    bad_crc = bytearray(enc["artifact"])
    bad_crc[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        huffman_compression.decode_huffman(bytes(bad_crc))
    with pytest.raises(ValueError, match="short"):
        huffman_compression.decode_huffman(b"PXHF")

    # Optional clearly labeled Quantization Extension produces non-zero RMSE & finite PSNR
    ext = huffman_compression.apply_detailed(
        rng_img,
        mode=huffman_compression.MODE_QUANTIZATION_EXT,
        quantization_step=32,
    )
    assert ext["rmse"] > 0.0
    assert math.isfinite(ext["psnr"])


# ---------------------------------------------------------------------------
# UI / Visual QA Regression: Status Bar Sync, Inspector Fit, Preview Scaling
# ---------------------------------------------------------------------------
def test_status_bar_sync_across_tool_and_workspace_switches() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from core.sample_images import create_rgb_test_image
    from ui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        img = create_rgb_test_image()
        win.image_state.set_image(img, "sample.png")
        win.editor_page.load_image_array(img, "editor.png")

        # Initial run + switch from Histogram Equalization -> Sobel Gradient Pipeline
        win.navigate_to("histogram_equalization")
        _app.processEvents()
        assert "Histogram Equalization" in win.statusBar().currentMessage()

        win.navigate_to("sobel_gradient_pipeline")
        _app.processEvents()
        assert "Sobel Gradient Pipeline" in win.statusBar().currentMessage()
        assert "Histogram Equalization" not in win.statusBar().currentMessage()

        # Revisit Histogram Equalization, then revisit cached Sobel Gradient Pipeline
        win.navigate_to("histogram_equalization")
        _app.processEvents()
        assert "Histogram Equalization" in win.statusBar().currentMessage()

        win.navigate_to("sobel_gradient_pipeline")
        _app.processEvents()
        msg = win.statusBar().currentMessage()
        assert "Sobel Gradient Pipeline" in msg
        assert "Histogram Equalization" not in msg

        # Switch to Manual mode and revisit a fresh page -> status must update to Ready (manual)
        win.image_state.set_auto_run_enabled(False)
        win.navigate_to("contrast_stretching")
        _app.processEvents()
        assert "Contrast Stretching" in win.statusBar().currentMessage()
        assert "Sobel" not in win.statusBar().currentMessage()

        # Switch across top-level workspaces -> status must update immediately
        win.navigate_to("dashboard")
        _app.processEvents()
        assert win.statusBar().currentMessage().startswith("Dashboard")

        win.navigate_to("editor_studio")
        _app.processEvents()
        assert win.statusBar().currentMessage().startswith("Editor Studio")
    finally:
        win.close()


def test_inspector_controls_fit_without_horizontal_overflow_and_preview_scaled() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QScrollArea
    from core.sample_images import create_rgb_test_image
    from ui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win.resize(1180, 740)
        win.show()
        img = create_rgb_test_image()
        win.image_state.set_image(img, "sample.png")
        win.editor_page.load_image_array(img, "editor.png")

        # 1. Sobel Gradient Pipeline in Dashboard (minimum 1180x740 resolution)
        win.navigate_to("sobel_gradient_pipeline")
        sobel_page = win.get_tool_page("sobel_gradient_pipeline")
        sobel_page.run_operation()
        _app.processEvents()

        scroll = sobel_page.inspector_tabs.widget(0)
        assert isinstance(scroll, QScrollArea)
        vp_w = scroll.viewport().width()
        for w in (
            sobel_page.stage_combo,
            sobel_page.threshold_spin,
            sobel_page.threshold_slider,
            sobel_page._stats_label,
        ):
            right_in_vp = w.mapTo(scroll.viewport(), w.rect().topRight()).x()
            assert right_in_vp <= vp_w + 2, f"{w} overflowed Inspector viewport ({right_in_vp} > {vp_w})"

        # Preview area gets dominant stretch over stage tabs & single zoom readout (no duplicate %)
        assert sobel_page.comparison_canvas.height() >= sobel_page.stage_tabs.height() - 10
        assert sobel_page.stage_tabs.tabText(0) == "Gx && Gy Derivatives"
        assert sobel_page.stage_tabs.tabText(1) == "Magnitude && Thresholded"
        assert sobel_page.original_viewer._meta_label.text().count("%") <= 1
        assert sobel_page.processed_viewer._meta_label.text().count("%") <= 1

        # 2. Huffman Compression in Dashboard at 1180x740
        win.navigate_to("huffman_compression")
        huff_page = win.get_tool_page("huffman_compression")
        huff_page.run_operation()
        _app.processEvents()
        h_scroll = huff_page.inspector_tabs.widget(0)
        assert isinstance(h_scroll, QScrollArea)
        h_vp_w = h_scroll.viewport().width()
        for w in (huff_page.mode_combo, huff_page.lecture_btn, huff_page._metrics_label):
            right_in_vp = w.mapTo(h_scroll.viewport(), w.rect().topRight()).x()
            assert right_in_vp <= h_vp_w + 2

        # 3. Sobel Gradient Pipeline inside Editor Studio Right Inspector
        win.navigate_to("editor_op:sobel_gradient_pipeline")
        _app.processEvents()
        ed_sobel = win.editor_page.get_editor_tool_page("sobel_gradient_pipeline")
        ed_scroll = ed_sobel.inspector_tabs.widget(0)
        assert isinstance(ed_scroll, QScrollArea)
        ed_vp_w = ed_scroll.viewport().width()
        for w in (ed_sobel.stage_combo, ed_sobel.threshold_spin, ed_sobel.threshold_slider):
            right_in_vp = w.mapTo(ed_scroll.viewport(), w.rect().topRight()).x()
            assert right_in_vp <= ed_vp_w + 2
    finally:
        win.close()
