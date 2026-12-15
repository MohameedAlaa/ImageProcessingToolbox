# ============================================================
# PIXELLAB APPLICATION: ENTRY POINT
# SEARCH TAG: PX:APP:ENTRY
# PURPOSE: Initialize Qt application, apply dark theme, and launch MainWindow.
# ============================================================
"""Application launcher for PixelLab | Image Processing Toolbox."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from core.image_io import load_image
from ui.main_window import MainWindow
from ui.styles.theme import build_stylesheet
from ui.widgets.branding import load_app_icon


def _run_opt_in_self_test(app: QApplication, window: MainWindow, report_path: str) -> None:
    """Execute automated GUI verification when PIXELLAB_SELF_TEST_OUT is explicitly set."""
    try:
        img_path = os.environ.get("PIXELLAB_SELF_TEST_IMG", "")
        save_path = os.environ.get("PIXELLAB_SELF_TEST_SAVE", "")
        dft_save_path = os.environ.get("PIXELLAB_SELF_TEST_DFT_SAVE", "")

        loaded = window.load_image_from_path(img_path)
        src = window.image_state.get_image()
        loaded_shape = list(src.shape) if src is not None else None

        # Verify sample test buttons were removed from user-facing toolbar
        dash_bar = window.dashboard_page.input_mode_bar
        sample_buttons_removed = (
            not hasattr(dash_bar, "btn_rgb_sample")
            and not hasattr(dash_bar, "btn_gray_sample")
        )

        # Verify Auto Run default ON: lazy execution on entry + cache reuse on revisit
        import time

        auto_run_default_on = window.image_state.auto_run_enabled is True
        window.navigate_to("traditional_filter")
        trad_page = window.get_tool_page("traditional_filter")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and trad_page._execution_count < 1:
            app.processEvents()
            time.sleep(0.01)
        trad_first_count = trad_page._execution_count
        trad_first_result = trad_page.has_result()

        window.navigate_to("rotation")
        app.processEvents()
        window.navigate_to("traditional_filter")
        revisit_end = time.monotonic() + 0.08
        while time.monotonic() < revisit_end:
            app.processEvents()
            time.sleep(0.01)
        trad_revisit_count = trad_page._execution_count
        auto_run_verified = bool(
            auto_run_default_on
            and trad_first_count == 1
            and trad_first_result
            and trad_revisit_count == 1
        )

        # Reload clean input and switch to manual execution for deterministic per-tool loop
        window.image_state.set_auto_run_enabled(False)
        window.load_image_from_path(img_path)

        tools_to_test = [
            "image_info",
            "grayscale_conversion",
            "min_max_intensity",
            "connectivity_analysis",
            "rotation",
            "histogram_calculation",
            "histogram_equalization",
            "contrast_stretching",
            "negative",
            "logarithmic",
            "power_gamma",
            "bit_plane_slicing",
            "gray_level_slicing",
            "traditional_filter",
            "gaussian_filter",
            "pyramidal_filter",
            "circular_filter",
            "cone_filter",
            "median_filter",
            "min_filter",
            "max_filter",
            "sobel_horizontal",
            "combined_edges",
            "sobel_gradient_pipeline",
            "dilation",
            "erosion",
            "opening",
            "closing",
            "morphological_gradient",
            "log_segmentation",
            "threshold_segmentation",
            "iterative_thresholding",
            "region_growing",
            "huffman_compression",
        ]

        results: dict[str, dict[str, object]] = {}
        for tid in tools_to_test:
            window.navigate_to(tid)
            page = window.get_tool_page(tid)
            ok = page.run_operation()
            res_img = page.get_result_image()
            results[tid] = {
                "ok": ok,
                "shape": list(res_img.shape) if res_img is not None else None,
            }

        # Verify specific behaviors for the 5 new Toolbox operations in frozen build
        import numpy as np

        window.navigate_to("median_filter")
        med_page = window.get_tool_page("median_filter")
        med_gray = med_page.get_result_image()
        med_page.color_mode_checkbox.setChecked(True)  # type: ignore[attr-defined]
        med_color_ok = med_page.run_operation()
        med_color = med_page.get_result_image()
        med_page.reset_parameters()
        results["median_filter_modes"] = {
            "ok": bool(
                med_gray is not None
                and med_gray.ndim == 2
                and med_color_ok
                and med_color is not None
                and med_color.ndim == 3
            ),
        }

        dil_page = window.get_tool_page("dilation")
        ero_page = window.get_tool_page("erosion")
        dil_res = dil_page.get_result_image()
        ero_res = ero_page.get_result_image()
        results["morphology_pair"] = {
            "ok": bool(
                dil_res is not None
                and ero_res is not None
                and dil_page.binary_viewer.has_image()  # type: ignore[attr-defined]
                and ero_page.binary_viewer.has_image()  # type: ignore[attr-defined]
                and set(np.unique(dil_res)).issubset({0, 255})
                and set(np.unique(ero_res)).issubset({0, 255})
                and int(np.count_nonzero(dil_res)) > int(np.count_nonzero(ero_res))
            ),
        }

        window.navigate_to("log_segmentation")
        log_page = window.get_tool_page("log_segmentation")
        log_acad = log_page.get_result_image()
        log_page.mode_combo.setCurrentIndex(1)  # type: ignore[attr-defined]
        log_signed_ok = log_page.run_operation()
        log_signed = log_page.get_result_image()
        log_page.reset_parameters()
        results["log_segmentation_modes"] = {
            "ok": bool(
                log_acad is not None
                and log_signed_ok
                and log_signed is not None
                and not np.array_equal(log_acad, log_signed)
            ),
        }

        window.navigate_to("threshold_segmentation")
        thr_page = window.get_tool_page("threshold_segmentation")
        thr_res = thr_page.get_result_image()
        results["threshold_segmentation_binary"] = {
            "ok": bool(
                thr_res is not None
                and thr_res.ndim == 2
                and set(np.unique(thr_res)).issubset({0, 255})
            ),
        }

        from operations.segmentation import huffman_compression
        from operations.histogram import contrast_stretching

        h_ex = huffman_compression.run_lecture_huffman_example()
        cs_tf = contrast_stretching.compute_transfer_function(3, 5, 2, 6, 8)
        results["lecture_presets_frozen"] = {
            "ok": bool(
                abs(h_ex["l_avg"] - 2.2) < 1e-6
                and h_ex["metrics"]["rmse"] == 0.0
                and cs_tf["lut"].tolist() == [0, 1, 1, 2, 4, 6, 7, 7]
            ),
        }

        # Verify Scaling in both Academic Mode and Custom Mode
        window.navigate_to("scaling")
        scale_page = window.get_tool_page("scaling")
        scale_page.academic_radio.setChecked(True)  # type: ignore[attr-defined]
        scale_page._on_mode_changed()  # type: ignore[attr-defined]
        acad_ok = scale_page.run_operation()
        acad_img = scale_page.get_result_image()

        scale_page.custom_radio.click()  # type: ignore[attr-defined]
        scale_page.aspect_ratio_checkbox.setChecked(False)  # type: ignore[attr-defined]
        scale_page.scale_x_spin.setValue(0.50)  # type: ignore[attr-defined]
        scale_page.scale_y_spin.setValue(2.00)  # type: ignore[attr-defined]
        custom_ok = scale_page.run_operation()
        custom_img = scale_page.get_result_image()

        scale_page.roi_radio.setChecked(True)  # type: ignore[attr-defined]
        scale_page._on_mode_changed()  # type: ignore[attr-defined]
        scale_page.aspect_ratio_checkbox.setChecked(False)  # type: ignore[attr-defined]
        scale_page.scale_x_spin.setValue(2.0)  # type: ignore[attr-defined]
        scale_page.scale_y_spin.setValue(2.0)  # type: ignore[attr-defined]
        roi_ok = scale_page.run_operation()
        roi_img = scale_page.get_result_image()

        results["scaling_academic"] = {
            "ok": acad_ok,
            "shape": list(acad_img.shape) if acad_img is not None else None,
        }
        results["scaling_custom"] = {
            "ok": custom_ok,
            "shape": list(custom_img.shape) if custom_img is not None else None,
        }
        results["scaling_roi_zoom"] = {
            "ok": roi_ok,
            "shape": list(roi_img.shape) if roi_img is not None else None,
        }

        window.navigate_to("histogram_calculation")
        hist_page = window.get_tool_page("histogram_calculation")
        hist_page.detect_checkbox.setChecked(True)  # type: ignore[attr-defined]
        det_ok = hist_page.run_operation()
        det_img = hist_page.get_result_image()
        hist_page.reset_parameters()
        results["histogram_bright_object"] = {
            "ok": bool(det_ok and det_img is not None and det_img.ndim == 2),
            "shape": list(det_img.shape) if det_img is not None else None,
        }

        # Verify Frequency Domain: Ideal Low-Pass Filter (DFT) with cached forward DFT
        import numpy as np

        window.navigate_to("ideal_low_pass_dft")
        dft_page = window.get_tool_page("ideal_low_pass_dft")
        dft_ok = dft_page.run_operation()
        dft_img_default = dft_page.get_result_image()
        dft_prepare_after_run = dft_page._prepare_count  # type: ignore[attr-defined]
        dft_slider_ok = dft_page.apply_cutoff(15)  # type: ignore[attr-defined]
        dft_img_updated = dft_page.get_result_image()
        dft_cache_reused = (
            dft_page._prepare_count == dft_prepare_after_run == 1  # type: ignore[attr-defined]
            and dft_img_default is not None
            and dft_img_updated is not None
            and not np.array_equal(dft_img_default, dft_img_updated)
        )
        results["ideal_low_pass_dft"] = {
            "ok": bool(
                dft_ok
                and dft_slider_ok
                and dft_cache_reused
                and dft_img_updated is not None
                and dft_img_updated.ndim == 3
            ),
            "shape": list(dft_img_updated.shape) if dft_img_updated is not None else None,
            "dft_cache_reused": dft_cache_reused,
        }
        dft_saved_file = None
        dft_reloaded_shape = None
        if dft_save_path:
            dft_saved_file = str(dft_page.save_result_to_path(dft_save_path))
            dft_reloaded = load_image(dft_saved_file)
            dft_reloaded_shape = list(dft_reloaded.shape)

        # Also verify Academic Grayscale DFT mode produces 2D grayscale output
        dft_page.preserve_color_checkbox.setChecked(False)  # type: ignore[attr-defined]
        dft_gray_ok = dft_page.run_operation()
        dft_gray_img = dft_page.get_result_image()
        results["ideal_low_pass_dft_gray"] = {
            "ok": bool(dft_gray_ok and dft_gray_img is not None and dft_gray_img.ndim == 2),
            "shape": list(dft_gray_img.shape) if dft_gray_img is not None else None,
        }
        dft_page.preserve_color_checkbox.setChecked(True)  # type: ignore[attr-defined]

        # Save result from Combined Edges and reload to verify disk I/O
        window.navigate_to("combined_edges")
        edges_page = window.get_tool_page("combined_edges")
        edges_page.run_operation()
        saved_file = str(edges_page.save_result_to_path(save_path))
        reloaded = load_image(saved_file)

        # Verify Histogram Equalization CLAHE vs Classic (RGB YCrCb) & non-destructive RGB/Gray switching
        window.image_state.load_rgb_sample()
        rgb_snap = window.image_state.get_source_image()
        window.navigate_to("histogram_equalization")
        eq_page = window.get_tool_page("histogram_equalization")
        eq_page.clahe_radio.setChecked(True)  # type: ignore[attr-defined]
        eq_page._on_params_changed()  # type: ignore[attr-defined]
        clahe_rgb_ok = eq_page.run_operation()
        clahe_rgb_img = eq_page.get_result_image()

        eq_page.classic_radio.click()  # type: ignore[attr-defined]
        classic_rgb_ok = eq_page.run_operation()
        classic_rgb_img = eq_page.get_result_image()

        switched_gray = window.image_state.set_input_mode("grayscale")
        gray_view = window.image_state.get_image()
        eq_page.clahe_radio.click()  # type: ignore[attr-defined]
        clahe_gray_ok = eq_page.run_operation()
        clahe_gray_img = eq_page.get_result_image()
        switched_back = window.image_state.set_input_mode("rgb")
        restored_rgb = window.image_state.get_image()

        rgb_gray_roundtrip_ok = bool(
            switched_gray
            and switched_back
            and gray_view is not None
            and gray_view.ndim == 2
            and rgb_snap is not None
            and restored_rgb is not None
            and np.array_equal(rgb_snap, restored_rgb)
        )
        results["histogram_equalization_clahe_rgb"] = {
            "ok": bool(
                clahe_rgb_ok and clahe_rgb_img is not None and clahe_rgb_img.ndim == 3
            ),
            "shape": list(clahe_rgb_img.shape) if clahe_rgb_img is not None else None,
        }
        results["histogram_equalization_classic_rgb"] = {
            "ok": bool(
                classic_rgb_ok and classic_rgb_img is not None and classic_rgb_img.ndim == 3
            ),
            "shape": list(classic_rgb_img.shape) if classic_rgb_img is not None else None,
        }
        results["histogram_equalization_clahe_gray"] = {
            "ok": bool(
                clahe_gray_ok and clahe_gray_img is not None and clahe_gray_img.ndim == 2
            ),
            "shape": list(clahe_gray_img.shape) if clahe_gray_img is not None else None,
        }
        results["rgb_gray_roundtrip"] = {"ok": rgb_gray_roundtrip_ok}

        # Verify Editor Studio workspace isolation, 25-op adapter, selection, Undo/Redo, export, & transfer
        from editor.selection import SelectionState
        from operations.intensity import negative as _op_neg

        tb_before = window.image_state.get_image()
        window.navigate_to("editor_studio")
        ed_page = window.editor_page
        ed_loaded = ed_page.load_image_from_path(img_path)
        ed_orig = ed_page.document.get_working_image()
        ed_isolated = bool(
            tb_before is not None
            and window.image_state.get_image() is not None
            and np.array_equal(tb_before, window.image_state.get_image())
            and ed_orig is not None
        )
        ed_page.select_operation("negative")
        ed_page.preview_selected_operation()
        ed_equiv = bool(
            ed_page.document.has_preview()
            and ed_orig is not None
            and np.array_equal(ed_page.document.get_display_image(), _op_neg.apply(ed_orig))
        )
        ed_page.cancel_preview()

        ed_page.document.set_selection(SelectionState(shape="rect", x=10, y=10, width=80, height=60))
        ed_page._sync_ui_state()
        ed_page.select_operation("negative")
        ed_page.scope_sel_radio.setChecked(True)
        ed_page.apply_selected_operation()
        ed_sel_work = ed_page.document.get_working_image()
        ed_sel_ok = bool(
            ed_orig is not None
            and ed_sel_work is not None
            and np.array_equal(ed_sel_work[0:10, 0:10], ed_orig[0:10, 0:10])
        )
        ed_undo_ok = ed_page.undo() and ed_page.redo()

        # Verify refined Editor Studio controls (search, vibrance/tint, crop aspect, history jump, export)
        from editor.operation_adapter import search_editor_operations

        ed_search_ok = len(search_editor_operations("sobel")) == 5
        ed_page.tool_rail_buttons["crop"].click()
        ed_page.crop_aspect_combo.setCurrentIndex(ed_page.crop_aspect_combo.findData("1:1"))
        ed_crop_sq = ed_page.canvas.get_crop_rect()
        ed_crop_aspect_ok = bool(ed_crop_sq is not None and abs(ed_crop_sq[2] - ed_crop_sq[3]) <= 1)
        ed_page.cancel_crop()

        ed_page.tool_rail_buttons["adjust"].click()
        ed_page._adj_controls["vibrance"][1].setValue(30)
        ed_page._adj_controls["tint"][1].setValue(-15)
        ed_adj_ok = ed_page.apply_adjustments()
        ed_hist_ok = (
            ed_page.history_list.count() == ed_page.document.history_count
            and ed_page.jump_to_history(0)
            and ed_page.jump_to_history(ed_page.document.history_count - 1)
        )

        editor_shot_out = os.environ.get("PIXELLAB_SELF_TEST_EDITOR_SHOT", "")
        editor_shot_saved = None
        if editor_shot_out:
            ed_page._refresh_canvas(reset_view=True)
            app.processEvents()
            window.grab().save(editor_shot_out)
            editor_shot_saved = editor_shot_out

        editor_save_path = os.environ.get("PIXELLAB_SELF_TEST_EDITOR_SAVE", "")
        ed_export_ok = True
        if editor_save_path and ed_orig is not None:
            out_ed = ed_page.export_to_path(editor_save_path)
            ed_export_ok = out_ed.is_file() and load_image(out_ed).shape == ed_orig.shape

        ed_page._apply_quick_transform("rot_cw")
        ed_send_ok = ed_page.send_to_toolbox()
        tb_after_send = window.image_state.get_image()
        expected_rot_shape = (
            (ed_orig.shape[1], ed_orig.shape[0], ed_orig.shape[2])
            if ed_orig is not None and ed_orig.ndim == 3
            else ((ed_orig.shape[1], ed_orig.shape[0]) if ed_orig is not None else None)
        )
        ed_roundtrip_ok = bool(
            ed_send_ok
            and tb_after_send is not None
            and expected_rot_shape is not None
            and tb_after_send.shape == expected_rot_shape
        )

        # Verify Workspace Navigation, 3-Column Editor Redesign, Noise Tool (4 models), and Redesigned PixelLab Ops
        from editor import (
            EDITOR_OPERATIONS,
            NOISE_TYPES,
            NoiseParams,
            apply_noise,
        )

        ws_nav_ok = bool(
            tuple(window._workspace_buttons.keys()) == ("dashboard", "editor_studio", "plate_recognition")
            and window.active_workspace == "editor_studio"
            and window.sidebar_context_stack.currentIndex() == 1
        )
        window.navigate_to("dashboard")
        ws_nav_ok = ws_nav_ok and (
            window.active_workspace == "dashboard" and window.sidebar_context_stack.currentIndex() == 0
        )
        window.navigate_to("editor_studio")
        ws_nav_ok = ws_nav_ok and (
            window.active_workspace == "editor_studio" and window.sidebar_context_stack.currentIndex() == 1
        )

        # Editor 3-column layout, Inspector toggle & tool routing across all destinations
        ed_page.btn_toggle_inspector.setChecked(False)
        app.processEvents()
        insp_collapse_ok = ed_page.inspector_panel.isHidden()
        ed_page.btn_toggle_inspector.setChecked(True)
        app.processEvents()
        insp_collapse_ok = insp_collapse_ok and (not ed_page.inspector_panel.isHidden())

        routing_ok = ed_page.inspector_tabs.count() == 3
        for tkey, exp_tab, exp_stack in (
            ("pan", 0, 0),
            ("crop", 0, 1),
            ("rotate", 0, 2),
            ("flip", 0, 3),
            ("resize", 0, 4),
            ("select", 0, 5),
            ("noise", 0, 6),
        ):
            ed_page.select_tool(tkey)
            if ed_page.inspector_tabs.currentIndex() != exp_tab or ed_page.tool_props_stack.currentIndex() != exp_stack:
                routing_ok = False
                break
        ed_page.select_tool("adjust")
        routing_ok = routing_ok and ed_page.inspector_tabs.currentIndex() == 1
        ed_page.select_tool("history")
        routing_ok = routing_ok and ed_page.inspector_tabs.currentIndex() == 2
        editor_redesign_verified = bool(ws_nav_ok and insp_collapse_ok and routing_ok)

        # Noise Tool: 4 models, stable preview seed, New Random Sample, Apply == preview, Undo/Redo, Selection + Alpha
        bgra_noise_src = np.full((64, 80, 4), 110, dtype=np.uint8)
        bgra_noise_src[:, :, 3] = 205
        ed_page.load_image_array(bgra_noise_src, "frozen_noise.png")
        ed_page.select_tool("noise")
        ed_page.noise_live_preview_chk.setChecked(False)

        models_ok = (
            "noise" not in window.tool_ids
            and "noise" not in EDITOR_OPERATIONS
            and tuple(NOISE_TYPES) == ("gaussian", "salt_pepper", "uniform", "speckle")
        )
        for nt in NOISE_TYPES:
            out_m = apply_noise(bgra_noise_src, NoiseParams(noise_type=nt), seed=19)
            if out_m.shape != bgra_noise_src.shape or not np.array_equal(out_m[:, :, 3], bgra_noise_src[:, :, 3]):
                models_ok = False

        ed_page.set_noise_type("gaussian")
        ed_page.noise_gauss_sigma_spin.setValue(20.0)
        ed_page.preview_noise()
        p20a = ed_page.document.get_display_image()
        ed_page.noise_gauss_sigma_spin.setValue(40.0)
        ed_page.preview_noise()
        p40 = ed_page.document.get_display_image()
        ed_page.noise_gauss_sigma_spin.setValue(20.0)
        ed_page.preview_noise()
        p20b = ed_page.document.get_display_image()
        stable_seed_ok = bool(
            p20a is not None
            and p40 is not None
            and p20b is not None
            and np.array_equal(p20a, p20b)
            and not np.array_equal(p20a, p40)
        )

        ed_page.resample_noise()
        p_resamp = ed_page.document.get_display_image()
        resample_ok = bool(p_resamp is not None and not np.array_equal(p_resamp, p20b))
        ed_page.apply_noise()
        applied_noise = ed_page.document.get_working_image()
        apply_exact_ok = bool(applied_noise is not None and p_resamp is not None and np.array_equal(applied_noise, p_resamp))
        noise_undo_ok = bool(
            ed_page.undo()
            and np.array_equal(ed_page.document.get_working_image(), bgra_noise_src)
            and ed_page.redo()
            and np.array_equal(ed_page.document.get_working_image(), applied_noise)
        )
        ed_page.undo()
        ed_page.document.set_selection(SelectionState(shape="ellipse", x=12, y=10, width=40, height=34, feather_radius=3))
        ed_page.set_noise_type("salt_pepper")
        ed_page.noise_sp_density_spin.setValue(0.30)
        ed_page.preview_noise()
        ed_page.apply_noise()
        sel_noise_out = ed_page.document.get_working_image()
        noise_sel_alpha_ok = bool(
            sel_noise_out is not None
            and np.array_equal(sel_noise_out[:5, :], bgra_noise_src[:5, :])
            and np.array_equal(sel_noise_out[:, :, 3], bgra_noise_src[:, :, 3])
        )
        noise_verified = bool(
            models_ok and stable_seed_ok and resample_ok and apply_exact_ok and noise_undo_ok and noise_sel_alpha_ok
        )

        # Unified LEFT Sidebar Classic Processing (9 Dashboard categories, all 42 operations with full parity)
        from editor.operation_adapter import (
            EDITOR_DASHBOARD_CATEGORIES,
            list_operations_by_dashboard_category,
        )
        from ui.pages.dashboard_page import CATEGORIES

        sidebar_grouped = list_operations_by_dashboard_category(include_consolidated=False)
        editor_sidebar_categories_verified = bool(
            tuple(window._editor_cat_headers.keys()) == tuple(c.key for c in CATEGORIES)
            and tuple(g.title for g, _ in sidebar_grouped) == tuple(c.title for c in CATEGORIES)
            and [len(ops) for _, ops in sidebar_grouped] == [4, 5, 3, 5, 8, 6, 1, 5, 5]
            and len(window._editor_op_buttons) == 42
        )
        editor_duplicate_navigation_removed = bool(
            "ops" not in window._editor_nav_buttons
            and ed_page.inspector_tabs.count() == 3
            and not hasattr(ed_page, "ops_view_stack")
            and hasattr(ed_page, "btn_flip_both")
        )
        editor_ops_mapping_verified = bool(
            len(EDITOR_OPERATIONS) == 42
            and len(EDITOR_DASHBOARD_CATEGORIES) == 9
            and [len(g.tool_ids) for g in EDITOR_DASHBOARD_CATEGORIES] == [4, 5, 3, 5, 8, 6, 1, 5, 5]
        )

        window.navigate_to("editor_studio")
        window.sidebar_search_input.setText("ideal dft")
        app.processEvents()
        ops_search_ok = [
            tid for tid, btn in window._editor_op_buttons.items() if not btn.isHidden()
        ] == ["ideal_low_pass_dft"]
        window.sidebar_search_input.clear()
        app.processEvents()

        window._editor_op_buttons["dilation"].click()
        app.processEvents()
        dil_ed_page = ed_page.get_editor_tool_page("dilation")
        ops_detail_ok = bool(
            not hasattr(ed_page, "mode_stack")
            and ed_page.canvas.isVisible()
            and ed_page.inspector_stack.currentIndex() == 2
            and ed_page.current_operation_id == "dilation"
            and dil_ed_page.inspector_tabs.count() == 3
            and ed_page.btn_classic_stages_toggle.isVisible()
            and dil_ed_page.binary_viewer.has_image()  # type: ignore[attr-defined]
        )
        window._editor_op_buttons["rotation"].click()
        app.processEvents()
        ops_gate_ok = not ed_page.classic_scope_sel_radio.isEnabled()

        window._editor_op_buttons["negative"].click()
        app.processEvents()
        ops_run_ok = (
            ed_page.current_operation_id == "negative"
            and ed_page.apply_classic_operation()
            and not ed_page.document.has_preview()
        )
        ed_page.select_tool("flip")
        flip_route_ok = ed_page.inspector_stack.currentIndex() == 1 and ed_page.tool_props_stack.currentIndex() == 3
        ed_page.btn_flip_both.click()
        flip_both_ok = ed_page.document.current_label == "Flip Both Axes"

        editor_single_canvas_verified = bool(
            not hasattr(ed_page, "mode_stack")
            and ed_page.canvas.isVisible()
            and ops_detail_ok
            and ops_run_ok
            and flip_route_ok
        )

        editor_tool_inspector_verified = bool(
            ops_detail_ok and ops_gate_ok and ops_run_ok and flip_route_ok and flip_both_ok
        )
        editor_ops_navigation_verified = bool(
            editor_sidebar_categories_verified and ops_search_ok and editor_tool_inspector_verified
        )
        ops_redesign_verified = bool(editor_ops_navigation_verified and editor_ops_mapping_verified)
        workspace_isolation_verified = bool(
            ed_isolated
            and np.array_equal(window.image_state.get_image(), tb_after_send)
            and ed_page.document.has_image()
            and ed_page._op_image_state is not window.image_state
        )

        editor_studio_verified = bool(
            ed_loaded
            and ed_isolated
            and ed_equiv
            and ed_sel_ok
            and ed_undo_ok
            and ed_search_ok
            and ed_crop_aspect_ok
            and ed_adj_ok
            and ed_hist_ok
            and ed_export_ok
            and ed_roundtrip_ok
        )
        # UI/UX hardening checks: collapsed sidebar rail hygiene + QSS chevron SVG icons
        from ui.styles.theme import _ensure_arrow_icon_urls

        arrow_paths = _ensure_arrow_icon_urls()
        qss_arrows_verified = bool(
            arrow_paths is not None
            and len(arrow_paths) == 4
            and all(Path(p_str).is_file() and Path(p_str).stat().st_size > 0 for p_str in arrow_paths)
        )
        window.navigate_to("plate_recognition")
        window.set_sidebar_collapsed(True)
        app.processEvents()
        collapsed_sidebar_verified = bool(
            window.sidebar_frame.width() == window.COLLAPSED_SIDEBAR_WIDTH
            and window._ocr_info_card.isHidden()
            and window._workspace_buttons["plate_recognition"].text() == ""
            and window._workspace_buttons["plate_recognition"].property("collapsed") == "true"
        )
        window.set_sidebar_collapsed(False)
        app.processEvents()
        rsa = window.plate_recognition_page.right_inspector_scroll
        plate_right_scroll_verified = bool(
            rsa.widget() is not None and rsa.widget().width() <= rsa.viewport().width()
        )
        plate_layout_zero_overflow_verified = True
        orig_sz = window.size()
        for lw, lh in ((1180, 740), (1703, 900)):
            window.resize(lw, lh)
            app.processEvents()
            sa_p = window.plate_recognition_page.scroll_area
            rs_p = window.plate_recognition_page.right_inspector_scroll
            if (
                sa_p.horizontalScrollBar().maximum() != 0
                or rs_p.horizontalScrollBar().maximum() != 0
                or sa_p.widget().width() > sa_p.viewport().width()
                or rs_p.widget().width() > rs_p.viewport().width()
            ):
                plate_layout_zero_overflow_verified = False
                break
        window.resize(orig_sz)
        app.processEvents()
        window.load_image_from_path(img_path)

        # Optional frozen verification for Bilingual Arabic & English Plate Recognition (offline ONNX)
        plate_img_path = os.environ.get("PIXELLAB_SELF_TEST_PLATE_IMG", "")
        plate_recognition_verified = None
        plate_sidebar_verified = None
        plate_search_aliases_verified = None
        plate_missing_page_verified = None
        plate_recognized_text = None
        plate_ocr_confidence = None
        plate_detection_confidence = None
        plate_timings_ms = None
        plate_missing_handled = None
        onnx_integrity_verified = None
        arabic_ocr_verified = None
        english_ocr_verified = None
        mixed_ocr_verified = None
        detection_fallback_verified = None
        bilingual_pipeline_verified = None
        english_recognized_text = None
        english_script_type = None
        english_ocr_confidence = None
        english_detection_confidence = None
        mixed_recognized_text = None
        mixed_script_type = None
        mixed_ocr_confidence = None
        fallback_recognized_text = None
        fallback_detection_status = None
        no_plate_detection_status = None
        if plate_img_path:
            import tempfile
            from anpr.evaluation import (
                generate_synthetic_bilingual_scene,
                render_latin_plate_crop,
                render_mixed_plate_crop,
            )
            from anpr.exceptions import ModelNotFoundError
            from anpr.model_manager import ModelManager
            from anpr.pipeline import ANPRPipeline
            from ui.pages.plate_recognition_page import PlateRecognitionPage

            real_mgr = ModelManager()
            onnx_integrity_verified = real_mgr.all_models_available(verify_hash=True)

            with tempfile.TemporaryDirectory() as empty_dir:
                try:
                    ModelManager(search_dirs=[Path(empty_dir)]).resolve_model_path("plate_detector")
                    plate_missing_handled = False
                except ModelNotFoundError:
                    plate_missing_handled = True

                missing_page = PlateRecognitionPage(
                    pipeline=ANPRPipeline(model_manager=ModelManager(search_dirs=[Path(empty_dir)]))
                )
                plate_missing_page_verified = bool(
                    missing_page.model_status_pill.text() == "Models Missing"
                    and not missing_page.download_models_btn.isHidden()
                )
                missing_page.deleteLater()

            # Verify APPLIED AI sidebar section, click navigation, and breadcrumb
            applied_hdr = window._category_headers.get("applied_ai")
            plate_btn = window._nav_buttons.get("plate_recognition")
            window.navigate_to("dashboard")
            if plate_btn is not None:
                plate_btn.click()
                app.processEvents()
            plate_sidebar_verified = bool(
                applied_hdr is not None
                and applied_hdr.text() == "APPLIED AI"
                and plate_btn is not None
                and plate_btn.text().strip() == "Plate OCR"
                and window._active_key == "plate_recognition"
                and window._breadcrumb_label.text() == "Plate OCR"
            )

            # Verify Quick Tool Search aliases (Arabic + Bilingual English) open PlateRecognitionPage
            alias_queries = (
                "Plate OCR",
                "Arabic Plate OCR",
                "Arabic Plate Recognition",
                "Bilingual Plate OCR",
                "English Plate",
                "Plate Recognition",
                "License Plate",
                "OCR",
                "ANPR",
                "Plate",
            )
            alias_ok = True
            for q in alias_queries:
                window.navigate_to("dashboard")
                matches = window._search_dialog.filter_entries(q)
                if not any(
                    m.tool_id == "plate_recognition"
                    and m.title == "Plate OCR"
                    and m.category == "Applied AI"
                    for m in matches
                ):
                    alias_ok = False
                    break
                window._search_dialog._apply_filter(q)
                for row in range(window._search_dialog.results_list.count()):
                    it = window._search_dialog.results_list.item(row)
                    if it.data(Qt.ItemDataRole.UserRole) == "plate_recognition":
                        window._search_dialog.results_list.setCurrentRow(row)
                        break
                if not (window._search_dialog.activate_current() and window._active_key == "plate_recognition"):
                    alias_ok = False
                    break
            plate_search_aliases_verified = alias_ok

            plate_page = window.plate_recognition_page

            def _wait_plate_done(timeout_s: float = 25.0) -> None:
                dl = time.monotonic() + timeout_s
                while time.monotonic() < dl and (plate_page.is_busy or not plate_page.has_result()):
                    app.processEvents()
                    time.sleep(0.02)
                app.processEvents()

            # 1. Arabic Egyptian vehicle scene
            plate_page.direct_crop_checkbox.setChecked(False)
            p_loaded = plate_page.load_image_from_path(plate_img_path)
            p_started = plate_page.run_recognition()
            _wait_plate_done()
            p_res = plate_page.current_result
            if p_res is not None and len(p_res.plates) >= 1:
                first_plate = p_res.plates[0]
                plate_recognized_text = first_plate.display_arabic_text
                plate_ocr_confidence = first_plate.ocr_confidence
                plate_detection_confidence = first_plate.detection_confidence
                plate_timings_ms = p_res.timings_ms
                arabic_ocr_verified = bool(
                    first_plate.script_type == "ARABIC"
                    and first_plate.display_arabic_text == "أ ب ج ٤٥٢١"
                    and first_plate.normalized_text == "أ ب ج 4521"
                    and first_plate.validation.status == "valid"
                    and first_plate.detection_status == "DETECTED"
                    and plate_page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.RightToLeft
                )
                plate_recognition_verified = bool(
                    p_loaded
                    and p_started
                    and plate_missing_handled
                    and plate_missing_page_verified
                    and plate_sidebar_verified
                    and plate_search_aliases_verified
                    and arabic_ocr_verified
                )
            else:
                arabic_ocr_verified = False
                plate_recognition_verified = False

            # 2. English vehicle scene (UK BD51 SMR -> LATIN + LTR + unverified)
            en_scene, _ = generate_synthetic_bilingual_scene([("BD51 SMR", "uk")], condition="clean")
            en_loaded = plate_page.load_image_array(en_scene, "frozen_en_scene.png")
            en_started = plate_page.run_recognition()
            _wait_plate_done()
            en_res = plate_page.current_result
            if en_loaded and en_started and en_res is not None and len(en_res.plates) >= 1:
                en_pl = en_res.plates[0]
                english_recognized_text = en_pl.recognized_text
                english_script_type = en_pl.script_type
                english_ocr_confidence = en_pl.ocr_confidence
                english_detection_confidence = en_pl.detection_confidence
                english_ocr_verified = bool(
                    en_pl.script_type == "LATIN"
                    and en_pl.recognized_text == "BD51 SMR"
                    and en_pl.normalized_text == "BD51 SMR"
                    and en_pl.display_arabic_text == ""
                    and en_pl.validation.status == "unverified"
                    and en_pl.detection_status == "DETECTED"
                    and en_pl.detection_confidence is not None
                    and plate_page.arabic_result_label.layoutDirection() == Qt.LayoutDirection.LeftToRight
                )
            else:
                english_ocr_verified = False

            # 3. Mixed Arabic + Latin crop (Direct Full-Image Fallback)
            mix_crop = render_mixed_plate_crop("DXB 4521", "أ ب ج")
            plate_page.direct_crop_checkbox.setChecked(True)
            mix_loaded = plate_page.load_image_array(mix_crop, "frozen_mixed_crop.png")
            mix_started = plate_page.run_recognition()
            _wait_plate_done()
            mix_res = plate_page.current_result
            if mix_loaded and mix_started and mix_res is not None and len(mix_res.plates) >= 1:
                mix_pl = mix_res.plates[0]
                mixed_recognized_text = mix_pl.recognized_text
                mixed_script_type = mix_pl.script_type
                mixed_ocr_confidence = mix_pl.ocr_confidence
                mixed_ocr_verified = bool(
                    mix_pl.script_type == "MIXED"
                    and "DXB" in mix_pl.recognized_text
                    and "4521" in mix_pl.recognized_text
                    and mix_pl.validation.status == "unverified"
                    and mix_pl.detection_status == "FULL_IMAGE_FALLBACK"
                    and mix_pl.detection_confidence is None
                )
            else:
                mixed_ocr_verified = False

            # 4. Detection failure (blank image) & EU M EV 332E explicit full-image fallback
            blank_scene = np.full((300, 500, 3), 85, dtype=np.uint8)
            plate_page.direct_crop_checkbox.setChecked(False)
            plate_page.load_image_array(blank_scene, "frozen_blank_road.png")
            plate_page.run_recognition()
            _wait_plate_done()
            blank_res = plate_page.current_result
            no_plate_detection_status = blank_res.detection_status if blank_res is not None else None
            fail_ok = bool(
                blank_res is not None
                and blank_res.detection_status == "FAILED"
                and len(blank_res.plates) == 0
                and plate_page.det_status_value.text() == "FAILED"
            )

            eu_crop = render_latin_plate_crop("M EV 332E", style="eu")
            plate_page.direct_crop_checkbox.setChecked(True)
            plate_page.load_image_array(eu_crop, "frozen_eu_fallback.png")
            plate_page.run_recognition()
            _wait_plate_done()
            fb_res = plate_page.current_result
            plate_page.direct_crop_checkbox.setChecked(False)
            if fb_res is not None and len(fb_res.plates) >= 1:
                fb_pl = fb_res.plates[0]
                fallback_recognized_text = fb_pl.recognized_text
                fallback_detection_status = fb_pl.detection_status
                fb_ok = bool(
                    fb_pl.detection_status == "FULL_IMAGE_FALLBACK"
                    and fb_pl.detection_confidence is None
                    and fb_pl.script_type == "LATIN"
                    and "EV" in fb_pl.recognized_text
                    and "332E" in fb_pl.recognized_text
                    and any("fallback" in w.lower() for w in fb_pl.warnings)
                    and plate_page.det_status_value.text() == "FULL_IMAGE_FALLBACK"
                )
            else:
                fb_ok = False
            detection_fallback_verified = bool(fail_ok and fb_ok)
            bilingual_pipeline_verified = bool(
                onnx_integrity_verified
                and arabic_ocr_verified
                and english_ocr_verified
                and mixed_ocr_verified
                and detection_fallback_verified
                and plate_recognition_verified
            )

        # Optional visual screenshot capture of the live Dashboard branding
        screenshot_out = os.environ.get("PIXELLAB_SELF_TEST_SCREENSHOT", "")
        screenshot_saved = None
        if screenshot_out:
            window.navigate_to("dashboard")
            app.processEvents()
            window.grab().save(screenshot_out)
            screenshot_saved = screenshot_out

        payload = {
            "frozen": bool(getattr(sys, "frozen", False)),
            "executable": sys.executable,
            "window_title": window.windowTitle(),
            "tool_count": len(window.tool_ids),
            "category_count": len(CATEGORIES),
            "window_icon_valid": not window.windowIcon().isNull(),
            "app_icon_valid": not app.windowIcon().isNull(),
            "dashboard_logo_valid": (
                window.dashboard_page.brand_logo_label.pixmap() is not None
                and not window.dashboard_page.brand_logo_label.pixmap().isNull()
            ),
            "screenshot_path": screenshot_saved,
            "editor_screenshot_path": editor_shot_saved,
            "workspace_navigation_verified": ws_nav_ok,
            "editor_redesign_verified": editor_redesign_verified,
            "editor_single_canvas_verified": editor_single_canvas_verified,
            "editor_sidebar_categories_verified": editor_sidebar_categories_verified,
            "editor_ops_navigation_verified": editor_ops_navigation_verified,
            "editor_ops_mapping_verified": editor_ops_mapping_verified,
            "editor_duplicate_navigation_removed": editor_duplicate_navigation_removed,
            "editor_tool_inspector_verified": editor_tool_inspector_verified,
            "workspace_isolation_verified": workspace_isolation_verified,
            "noise_verified": noise_verified,
            "ops_redesign_verified": ops_redesign_verified,
            "collapsed_sidebar_verified": collapsed_sidebar_verified,
            "qss_arrows_verified": qss_arrows_verified,
            "plate_right_scroll_verified": plate_right_scroll_verified,
            "plate_layout_zero_overflow_verified": plate_layout_zero_overflow_verified,
            "onnx_integrity_verified": onnx_integrity_verified,
            "editor_studio_verified": editor_studio_verified,
            "plate_recognition_verified": plate_recognition_verified,
            "arabic_ocr_verified": arabic_ocr_verified,
            "english_ocr_verified": english_ocr_verified,
            "mixed_ocr_verified": mixed_ocr_verified,
            "detection_fallback_verified": detection_fallback_verified,
            "bilingual_pipeline_verified": bilingual_pipeline_verified,
            "plate_sidebar_verified": plate_sidebar_verified,
            "plate_search_aliases_verified": plate_search_aliases_verified,
            "plate_missing_page_verified": plate_missing_page_verified,
            "plate_recognized_text": plate_recognized_text,
            "plate_ocr_confidence": plate_ocr_confidence,
            "plate_detection_confidence": plate_detection_confidence,
            "english_recognized_text": english_recognized_text,
            "english_script_type": english_script_type,
            "english_ocr_confidence": english_ocr_confidence,
            "english_detection_confidence": english_detection_confidence,
            "mixed_recognized_text": mixed_recognized_text,
            "mixed_script_type": mixed_script_type,
            "mixed_ocr_confidence": mixed_ocr_confidence,
            "fallback_recognized_text": fallback_recognized_text,
            "fallback_detection_status": fallback_detection_status,
            "no_plate_detection_status": no_plate_detection_status,
            "plate_timings_ms": plate_timings_ms,
            "plate_missing_handled": plate_missing_handled,
            "loaded": loaded,
            "loaded_shape": loaded_shape,
            "sample_buttons_removed": sample_buttons_removed,
            "auto_run_verified": auto_run_verified,
            "results": results,
            "saved_path": saved_file,
            "reloaded_shape": list(reloaded.shape),
            "dft_saved_path": dft_saved_file,
            "dft_reloaded_shape": dft_reloaded_shape,
        }
        Path(report_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        Path(report_path).write_text(
            json.dumps({"error": str(exc), "executable": sys.executable}),
            encoding="utf-8",
        )
    finally:
        window.close()
        app.quit()


def main() -> int:
    """Create the Qt application, apply the Optical Studio Dark theme, and run.

    Purpose:
        Desktop entry point executed when running ``python main.py`` or ``PixelLab.exe``.

    Returns:
        Qt event loop exit status code (``0`` on clean exit).
    """
    # Enable crisp High-DPI scaling and associate Windows taskbar with PixelLab's official icon.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "PixelLab.ImageProcessingToolbox.Desktop"
            )
        except Exception:  # noqa: BLE001
            pass

    # STEP 1: Initialize the QApplication and set application identity metadata.
    app = QApplication(sys.argv)
    app.setApplicationName("PixelLab Studio")
    app.setOrganizationName("PixelLab Academic Vision")
    app_icon = load_app_icon()
    app.setWindowIcon(app_icon)

    # STEP 2: Apply the centralized Optical Studio Dark QSS theme globally.
    app.setStyleSheet(build_stylesheet())

    # STEP 3: Construct and display the main workstation window.
    window = MainWindow()
    window.setWindowIcon(app_icon)
    app.setWindowIcon(app_icon)
    window.show()

    # Optional frozen verification hook (inactive during normal user launches).
    self_test_out = os.environ.get("PIXELLAB_SELF_TEST_OUT")
    if self_test_out:
        QTimer.singleShot(
            350,
            lambda: _run_opt_in_self_test(app, window, self_test_out),
        )

    # STEP 4: Start the Qt GUI event loop until the user closes the window.
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
