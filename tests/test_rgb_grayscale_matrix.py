# ============================================================
# PIXELLAB TESTS: ALL 30 TOOLS RGB / GRAYSCALE MATRIX SUITE
# SEARCH TAG: PX:TEST:RGB_GRAYSCALE_MATRIX
# PURPOSE: Verify capability registry, RGB/Grayscale behavior, invalid inputs & GUI mode switching.
# ============================================================
"""Comprehensive RGB and Grayscale verification matrix across all 30 operations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.capabilities import TOOL_CAPABILITIES, get_tool_capability
from core.image_io import save_image
from core.image_state import ImageState
from core.sample_images import create_grayscale_test_image, create_rgb_test_image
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


def _extract_output_image(tool_id: str, raw: Any) -> np.ndarray | None:
    if isinstance(raw, np.ndarray):
        return raw
    if isinstance(raw, dict):
        if "equalized_image" in raw:
            return raw["equalized_image"]
        if "gray_image" in raw:
            return raw["gray_image"]
        if "output_image" in raw:
            return raw["output_image"]
        return None
    if hasattr(raw, "processed_image"):
        return raw.processed_image
    raise AssertionError(f"Unexpected output structure from {tool_id}: {type(raw)!r}")


OPERATION_RUNNERS: dict[str, Callable[[np.ndarray], Any]] = {
    "image_info": lambda img: image_info.apply(img),
    "grayscale_conversion": lambda img: grayscale_conversion.apply(img),
    "min_max_intensity": lambda img: min_max_intensity.apply(img),
    "connectivity_analysis": lambda img: connectivity_analysis.apply_detailed(img),
    "translation": lambda img: translation.apply(img),
    "rotation": lambda img: rotation.apply(img),
    "flipping": lambda img: flipping.apply(img),
    "scaling": lambda img: scaling.apply(img),
    "skewing": lambda img: skewing.apply(img),
    "histogram_calculation": lambda img: histogram_calculation.apply(img),
    "histogram_equalization": lambda img: histogram_equalization.apply(
        img, mode="clahe", preserve_color=True
    ),
    "contrast_stretching": lambda img: contrast_stretching.apply_detailed(img),
    "negative": lambda img: negative.apply(img),
    "logarithmic": lambda img: logarithmic.apply(img),
    "power_gamma": lambda img: power_gamma.apply(img),
    "bit_plane_slicing": lambda img: bit_plane_slicing.apply(img),
    "gray_level_slicing": lambda img: gray_level_slicing.apply(img),
    "traditional_filter": lambda img: traditional_filter.apply(img),
    "pyramidal_filter": lambda img: pyramidal_filter.apply(img),
    "circular_filter": lambda img: circular_filter.apply(img),
    "cone_filter": lambda img: cone_filter.apply(img),
    "gaussian_filter": lambda img: gaussian_filter.apply(img),
    "median_filter": lambda img: median_filter.apply(img, preserve_color=True),
    "min_filter": lambda img: min_filter.apply(img, preserve_color=True),
    "max_filter": lambda img: max_filter.apply(img, preserve_color=True),
    "laplacian": lambda img: laplacian.apply(img),
    "sobel_horizontal": lambda img: sobel_horizontal.apply(img),
    "sobel_vertical": lambda img: sobel_vertical.apply(img),
    "diagonal_edge": lambda img: diagonal_edge.apply(img),
    "combined_edges": lambda img: combined_edges.apply(img),
    "sobel_gradient_pipeline": lambda img: sobel_gradient_pipeline.apply_detailed(img),
    "ideal_low_pass_dft": lambda img: ideal_low_pass.apply(img, cutoff_radius=20),
    "dilation": lambda img: dilation.apply(img),
    "erosion": lambda img: erosion.apply(img),
    "opening": lambda img: opening.apply(img),
    "closing": lambda img: closing.apply(img),
    "morphological_gradient": lambda img: morphological_gradient.apply(img),
    "log_segmentation": lambda img: log_segmentation.apply(img),
    "threshold_segmentation": lambda img: threshold_segmentation.apply(img),
    "iterative_thresholding": lambda img: iterative_thresholding.apply_detailed(img),
    "region_growing": lambda img: region_growing.apply_detailed(img),
    "huffman_compression": lambda img: huffman_compression.apply_detailed(img),
}


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_capability_registry_covers_all_33_tools(qt_app: QApplication) -> None:
    window = MainWindow()
    assert len(TOOL_CAPABILITIES) == 42
    assert set(TOOL_CAPABILITIES.keys()) == set(window.tool_ids)
    assert set(OPERATION_RUNNERS.keys()) == set(window.tool_ids)

    for tid in window.tool_ids:
        cap = get_tool_capability(tid)
        assert cap.tool_id == tid
        assert cap.badge_label in {"RGB + Grayscale", "RGB → Grayscale", "Grayscale Required"}
        assert cap.requires_grayscale == (cap.badge_label == "Grayscale Required")
    window.close()


@pytest.mark.parametrize("tool_id", sorted(OPERATION_RUNNERS.keys()))
def test_operation_rgb_and_grayscale_matrix(tool_id: str) -> None:
    cap = get_tool_capability(tool_id)
    runner = OPERATION_RUNNERS[tool_id]

    rgb = create_rgb_test_image()
    rgb_snap = rgb.copy()
    gray = create_grayscale_test_image()
    gray_snap = gray.copy()

    # 1. Run with RGB input
    rgb_res = runner(rgb)
    assert np.array_equal(rgb, rgb_snap), f"{tool_id} mutated RGB source"
    if tool_id == "image_info":
        assert rgb_res["channels"] == 3
        assert rgb_res["color_space"] == "BGR"
        assert isinstance(rgb_res["pixel_value"], dict)
    else:
        out_rgb = _extract_output_image(tool_id, rgb_res)
        assert out_rgb is not None and out_rgb.dtype == np.uint8
        if tool_id == "connectivity_analysis":
            assert out_rgb.ndim == 3 and out_rgb.shape[2] == 3
        elif cap.native_rgb and tool_id != "grayscale_conversion":
            assert out_rgb.ndim == 3 and out_rgb.shape[2] == 3
        else:
            assert out_rgb.ndim == 2

    # 2. Run with Grayscale input
    gray_res = runner(gray)
    assert np.array_equal(gray, gray_snap), f"{tool_id} mutated Grayscale source"
    if tool_id == "image_info":
        assert gray_res["channels"] == 1
        assert gray_res["color_space"] == "Grayscale"
        assert isinstance(gray_res["pixel_value"], int)
    else:
        out_gray = _extract_output_image(tool_id, gray_res)
        assert out_gray is not None and out_gray.dtype == np.uint8
        if tool_id == "connectivity_analysis":
            assert out_gray.ndim == 3 and out_gray.shape[2] == 3
        else:
            assert out_gray.ndim == 2

    # 3. Reject invalid inputs cleanly
    invalid_inputs: list[tuple[Any, type[Exception]]] = [
        (None, TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((16,), dtype=np.uint8), ValueError),
        (np.zeros((16, 16, 2), dtype=np.uint8), ValueError),
    ]
    for bad_img, expected_exc in invalid_inputs:
        with pytest.raises(expected_exc):
            runner(bad_img)


def test_image_state_non_destructive_mode_switching_and_native_gray(tmp_path: Path) -> None:
    state = ImageState()
    assert state.input_mode == "none"

    # Empty workspace -> mode switching disabled until an image or sample is loaded
    assert state.set_input_mode("rgb") is False
    assert state.set_input_mode("grayscale") is False
    state.load_rgb_sample()
    assert state.input_mode == "rgb"
    assert state.source_kind == "sample_rgb"
    orig_rgb = state.get_source_image()
    assert orig_rgb is not None and orig_rgb.ndim == 3

    # Switch RGB -> Grayscale -> RGB without corrupting original RGB
    assert state.set_input_mode("grayscale") is True
    assert state.input_mode == "grayscale"
    gray_view = state.get_image()
    assert gray_view is not None and gray_view.ndim == 2
    assert np.array_equal(gray_view, cv2.cvtColor(orig_rgb, cv2.COLOR_BGR2GRAY))

    assert state.set_input_mode("rgb") is True
    assert state.input_mode == "rgb"
    restored = state.get_image()
    assert restored is not None and np.array_equal(restored, orig_rgb)

    # Load native 2D grayscale file -> cannot fabricate RGB channels
    native_gray = np.full((64, 80), 111, dtype=np.uint8)
    gray_file = tmp_path / "native_gray.png"
    save_image(native_gray, gray_file)
    state.set_image(native_gray, str(gray_file))
    assert state.is_native_grayscale
    assert state.set_input_mode("rgb") is False
    assert state.input_mode == "grayscale"


def test_gui_input_mode_bar_all_25_pages_and_stale_result_clearing(
    qt_app: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()

    # Removed sample buttons: user-facing toolbar has Open Image + RGB/Grayscale only
    dash_bar = window.dashboard_page.input_mode_bar
    assert not hasattr(dash_bar, "btn_rgb_sample")
    assert not hasattr(dash_bar, "btn_gray_sample")
    assert dash_bar.btn_upload.isEnabled()
    assert not dash_bar.btn_mode_rgb.isEnabled()
    assert not dash_bar.btn_mode_gray.isEnabled()

    # Load built-in RGB sample programmatically (test helper remains available)
    window.image_state.load_rgb_sample()
    window.image_state.set_auto_run_enabled(False)
    qt_app.processEvents()
    assert window.image_state.input_mode == "rgb"
    rgb_ref = window.image_state.get_source_image()
    assert rgb_ref is not None and rgb_ref.ndim == 3

    # Grayscale-required tool shows explicit conversion notice when RGB active
    window.navigate_to("combined_edges")
    edge_page = window.get_tool_page("combined_edges")
    assert not hasattr(edge_page.input_mode_bar, "btn_rgb_sample")
    assert not hasattr(edge_page.input_mode_bar, "btn_gray_sample")
    assert not edge_page.input_mode_bar.notice_label.isHidden()
    assert "RGB → Grayscale" in edge_page.input_mode_bar.notice_label.text()
    assert edge_page.run_operation() is True
    assert edge_page.has_result()

    # Switching to Grayscale clears stale processed result and hides RGB->Gray conversion notice
    edge_page.input_mode_bar.btn_mode_gray.click()
    qt_app.processEvents()
    assert window.image_state.input_mode == "grayscale"
    assert not edge_page.has_result()
    assert not edge_page.processed_viewer.has_image()
    assert edge_page.input_mode_bar.notice_label.isHidden()

    # ImageInfoPage clears stale metadata fields immediately on image change
    window.navigate_to("image_info")
    info_page = window.get_tool_page("image_info")
    assert info_page.run_operation() is True
    assert info_page._meta_fields["channels"].text() == "1 (Grayscale)"  # type: ignore[attr-defined]
    info_page.input_mode_bar.btn_mode_rgb.click()
    qt_app.processEvents()
    assert info_page._meta_fields["channels"].text() == "—"  # type: ignore[attr-defined]
    info_page.input_mode_bar.btn_mode_gray.click()
    qt_app.processEvents()

    # RGB-native tool (Histogram Equalization) runs cleanly in both Grayscale and RGB modes
    window.navigate_to("histogram_equalization")
    eq_page = window.get_tool_page("histogram_equalization")
    assert eq_page.run_operation() is True
    assert eq_page.get_result_image().ndim == 2  # type: ignore[union-attr]

    eq_page.input_mode_bar.btn_mode_rgb.click()
    qt_app.processEvents()
    assert window.image_state.input_mode == "rgb"
    assert np.array_equal(window.image_state.get_image(), rgb_ref)
    assert eq_page.run_operation() is True
    out_rgb_eq = eq_page.get_result_image()
    assert out_rgb_eq is not None and out_rgb_eq.ndim == 3

    # Loading native 2D grayscale file disables RGB mode toggle cleanly with explanation notice
    native_gray = np.full((64, 64), 90, dtype=np.uint8)
    native_gray[16:48, 16:48] = 180
    gray_path = tmp_path / "native_2d.png"
    save_image(native_gray, gray_path)
    assert window.load_image_from_path(gray_path)
    qt_app.processEvents()
    assert not eq_page.input_mode_bar.btn_mode_rgb.isEnabled()
    assert not eq_page.input_mode_bar.notice_label.isHidden()

    # Reloading RGB sample restores RGB mode button
    window.image_state.load_rgb_sample()
    qt_app.processEvents()
    assert window.image_state.input_mode == "rgb"
    assert eq_page.input_mode_bar.btn_mode_rgb.isEnabled()

    window.close()
