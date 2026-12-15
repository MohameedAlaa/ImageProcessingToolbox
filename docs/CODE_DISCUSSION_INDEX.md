# PixelLab | Academic Code Discussion Index

> **Purpose:** Central navigation, implementation guide, and oral defense Q&A for **PixelLab | Image Processing Toolbox**. Use VS Code Global Search (`Ctrl + Shift + F`) with any `PX:...` tag below to jump directly to the exact algorithm or GUI handler in under 10 seconds.
>
> **Companion Document:** See [docs/CONCEPTS_GUIDE.md](CONCEPTS_GUIDE.md) for standalone mathematical definitions and conceptual theory.

---

## Section A: Quick Search Reference

### A.1 All 33 Image Processing Operations

| Concept | Operation Tag | Python File | Main Function | GUI Tag | GUI File |
|---|---|---|---|---|---|
| Image Information & Pixel Inspector | `PX:BASICS:IMAGE_INFO` | `operations/basics/image_info.py` | `apply` | `PX:GUI:BASICS:IMAGE_INFO` | `ui/pages/basics_pages.py` |
| BGR to Grayscale Conversion | `PX:BASICS:GRAYSCALE` | `operations/basics/grayscale_conversion.py` | `apply` | `PX:GUI:BASICS:GRAYSCALE` | `ui/pages/basics_pages.py` |
| Minimum & Maximum Intensity | `PX:BASICS:MIN_MAX_INTENSITY` | `operations/basics/min_max_intensity.py` | `apply` | `PX:GUI:BASICS:MIN_MAX_INTENSITY` | `ui/pages/basics_pages.py` |
| Translation | `PX:GEOMETRY:TRANSLATION` | `operations/geometry/translation.py` | `apply` | `PX:GUI:GEOMETRY:TRANSLATION` | `ui/pages/geometry_pages.py` |
| Rotation (Manual Matrix) | `PX:GEOMETRY:ROTATION` | `operations/geometry/rotation.py` | `apply` | `PX:GUI:GEOMETRY:ROTATION` | `ui/pages/geometry_pages.py` |
| Flipping | `PX:GEOMETRY:FLIPPING` | `operations/geometry/flipping.py` | `apply` | `PX:GUI:GEOMETRY:FLIPPING` | `ui/pages/geometry_pages.py` |
| Scaling (Top-Left Crop + 2x Nearest) | `PX:GEOMETRY:SCALING` | `operations/geometry/scaling.py` | `apply` | `PX:GUI:GEOMETRY:SCALING` | `ui/pages/geometry_pages.py` |
| Skewing (3-Point Affine) | `PX:GEOMETRY:SKEWING` | `operations/geometry/skewing.py` | `apply` | `PX:GUI:GEOMETRY:SKEWING` | `ui/pages/geometry_pages.py` |
| Histogram Calculation | `PX:HISTOGRAM:CALCULATION` | `operations/histogram/histogram_calculation.py` | `apply` | `PX:GUI:HISTOGRAM:CALCULATION` | `ui/pages/histogram_pages.py` |
| Histogram Equalization | `PX:HISTOGRAM:EQUALIZATION` | `operations/histogram/histogram_equalization.py` | `apply` | `PX:GUI:HISTOGRAM:EQUALIZATION` | `ui/pages/histogram_pages.py` |
| Image Negative | `PX:INTENSITY:NEGATIVE` | `operations/intensity/negative.py` | `apply` | `PX:GUI:INTENSITY:NEGATIVE` | `ui/pages/intensity_pages.py` |
| Logarithmic Transformation | `PX:INTENSITY:LOGARITHMIC` | `operations/intensity/logarithmic.py` | `apply` | `PX:GUI:INTENSITY:LOGARITHMIC` | `ui/pages/intensity_pages.py` |
| Power Transformation (Gamma) | `PX:INTENSITY:POWER` | `operations/intensity/power_gamma.py` | `apply` | `PX:GUI:INTENSITY:POWER` | `ui/pages/intensity_pages.py` |
| Bit Plane Slicing | `PX:INTENSITY:BIT_PLANE` | `operations/intensity/bit_plane_slicing.py` | `apply` | `PX:GUI:INTENSITY:BIT_PLANE` | `ui/pages/intensity_pages.py` |
| Gray Level Slicing | `PX:INTENSITY:GRAY_LEVEL` | `operations/intensity/gray_level_slicing.py` | `apply` | `PX:GUI:INTENSITY:GRAY_LEVEL` | `ui/pages/intensity_pages.py` |
| Traditional Filter (3x3 / 9) | `PX:SMOOTHING:TRADITIONAL` | `operations/smoothing/traditional_filter.py` | `apply` | `PX:GUI:SMOOTHING:TRADITIONAL` | `ui/pages/smoothing_pages.py` |
| Pyramidal Filter (5x5 / 81) | `PX:SMOOTHING:PYRAMIDAL` | `operations/smoothing/pyramidal_filter.py` | `apply` | `PX:GUI:SMOOTHING:PYRAMIDAL` | `ui/pages/smoothing_pages.py` |
| Circular Filter (5x5 / 21) | `PX:SMOOTHING:CIRCULAR` | `operations/smoothing/circular_filter.py` | `apply` | `PX:GUI:SMOOTHING:CIRCULAR` | `ui/pages/smoothing_pages.py` |
| Cone Filter (5x5 / 25) | `PX:SMOOTHING:CONE` | `operations/smoothing/cone_filter.py` | `apply` | `PX:GUI:SMOOTHING:CONE` | `ui/pages/smoothing_pages.py` |
| Gaussian Filter (3x3 / 16) | `PX:SMOOTHING:GAUSSIAN` | `operations/smoothing/gaussian_filter.py` | `apply` | `PX:GUI:SMOOTHING:GAUSSIAN` | `ui/pages/smoothing_pages.py` |
| Order Statistics Shared Helper | `PX:SMOOTHING:ORDER_STATISTICS` | `operations/smoothing/order_statistics.py` | `sorted_window`, `apply_order_statistic` | `PX:GUI:SMOOTHING:ORDER_STATISTICS` | `ui/pages/smoothing_pages.py` |
| Laplacian Edge Detection | `PX:EDGES:LAPLACIAN` | `operations/edges/laplacian.py` | `apply` | `PX:GUI:EDGES:LAPLACIAN` | `ui/pages/edge_pages.py` |
| Horizontal Sobel (Gy) | `PX:EDGES:SOBEL_HORIZONTAL` | `operations/edges/sobel_horizontal.py` | `apply` | `PX:GUI:EDGES:SOBEL_HORIZONTAL` | `ui/pages/edge_pages.py` |
| Vertical Sobel (Gx) | `PX:EDGES:SOBEL_VERTICAL` | `operations/edges/sobel_vertical.py` | `apply` | `PX:GUI:EDGES:SOBEL_VERTICAL` | `ui/pages/edge_pages.py` |
| Diagonal Edge Detection (GD) | `PX:EDGES:DIAGONAL` | `operations/edges/diagonal_edge.py` | `apply` | `PX:GUI:EDGES:DIAGONAL` | `ui/pages/edge_pages.py` |
| Combined Directional Edges | `PX:EDGES:COMBINED` | `operations/edges/combined_edges.py` | `apply` | `PX:GUI:EDGES:COMBINED` | `ui/pages/edge_pages.py` |
| Ideal Low-Pass Filter (DFT) | `PX:FREQUENCY_DOMAIN:IDEAL_LOWPASS` | `operations/frequency_domain/ideal_low_pass.py` | `prepare_dft`, `apply_ideal_low_pass`, `apply` | `PX:GUI:FREQUENCY_DOMAIN:IDEAL_LOWPASS` | `ui/pages/frequency_domain_pages.py` |
| Median Filter (3x3 / 7x7) | `PX:SMOOTHING:MEDIAN` | `operations/smoothing/median_filter.py` | `apply` | `PX:GUI:SMOOTHING:MEDIAN` | `ui/pages/smoothing_pages.py` |
| Min Filter (3x3) | `PX:SMOOTHING:MIN` | `operations/smoothing/min_filter.py` | `apply` | `PX:GUI:SMOOTHING:MIN` | `ui/pages/smoothing_pages.py` |
| Max Filter (3x3) | `PX:SMOOTHING:MAX` | `operations/smoothing/max_filter.py` | `apply` | `PX:GUI:SMOOTHING:MAX` | `ui/pages/smoothing_pages.py` |
| Morphological Dilation (9x9 SE) | `PX:MORPHOLOGY:DILATION` | `operations/morphology/dilation.py` | `apply`, `apply_detailed` | `PX:GUI:MORPHOLOGY:DILATION` | `ui/pages/morphology_pages.py` |
| Morphological Erosion (9x9 SE) | `PX:MORPHOLOGY:EROSION` | `operations/morphology/erosion.py` | `apply`, `apply_detailed` | `PX:GUI:MORPHOLOGY:EROSION` | `ui/pages/morphology_pages.py` |
| Morphology SE Helper | `PX:MORPHOLOGY:STRUCTURING_ELEMENT` | `operations/morphology/structuring_element.py` | `build_structuring_element`, `prepare_binary_input` | `PX:GUI:MORPHOLOGY:*` | `ui/pages/morphology_pages.py` |
| LoG Edge-Based Segmentation | `PX:SEGMENTATION:LOG` | `operations/segmentation/log_segmentation.py` | `apply`, `apply_detailed` | `PX:GUI:SEGMENTATION:LOG` | `ui/pages/segmentation_pages.py` |
| Threshold-Based Segmentation | `PX:SEGMENTATION:THRESHOLD` | `operations/segmentation/threshold_segmentation.py` | `apply`, `apply_detailed` | `PX:GUI:SEGMENTATION:THRESHOLD` | `ui/pages/segmentation_pages.py` |

### A.2 Application Architecture & Test Tags

| Component | Search Tag | Python File | Key Class / Function |
|---|---|---|---|
| Application Entry Point | `PX:APP:ENTRY` | `main.py` | `main()` |
| Main Desktop Window | `PX:APP:MAIN_WINDOW` | `ui/main_window.py` | `MainWindow` |
| Sidebar & Stack Navigation | `PX:GUI:NAVIGATION` | `ui/main_window.py` | `MainWindow.navigate_to()` |
| Core Input Validation | `PX:CORE:VALIDATION` | `core/validation.py` | `validate_image()`, `ensure_grayscale()` |
| Unicode-Safe Image I/O & Qt | `PX:CORE:IMAGE_IO` | `core/image_io.py` | `load_image()`, `save_image()`, `numpy_to_qimage()` |
| Immutable Reactive State & Revision | `PX:CORE:IMAGE_STATE` | `core/image_state.py` | `ImageState`, `set_input_mode()`, `revision`, `auto_run_enabled` |
| Tool Input Capabilities | `PX:CORE:CAPABILITIES` | `core/capabilities.py` | `TOOL_CAPABILITIES`, `ToolCapability` |
| Built-In Test Generators | `PX:CORE:SAMPLE_IMAGES` | `core/sample_images.py` | `create_rgb_test_image()`, `create_grayscale_test_image()` |
| Shared Tool Page & Auto Run | `PX:GUI:BASE_TOOL_PAGE` | `ui/pages/base_tool_page.py` | `BaseToolPage` (`run_operation`, `on_page_activated`, `schedule_auto_run`) |
| RGB / Grayscale Input Bar | `PX:GUI:INPUT_MODE_BAR` | `ui/widgets/input_mode_bar.py` | `InputModeBar` (`Open Image`, `RGB`, `Grayscale`) |
| Dashboard Overview | `PX:GUI:DASHBOARD` | `ui/pages/dashboard_page.py` | `DashboardPage`, `CATEGORIES` |
| Image Preview Widget (`QStackedLayout`) | `PX:GUI:IMAGE_VIEWER` | `ui/widgets/image_viewer.py` | `ImageViewer`, `ImageWell` |
| Academic Concept Panel | `PX:GUI:ACADEMIC_PANEL` | `ui/widgets/academic_panel.py` | `AcademicPanel` |
| Matplotlib Histogram Canvas | `PX:GUI:HISTOGRAM_CANVAS` | `ui/widgets/histogram_canvas.py` | `HistogramCanvas` |
| Kernel & Affine Matrix Grid | `PX:GUI:KERNEL_VIEW` | `ui/widgets/kernel_view.py` | `KernelMatrixView` |
| Vector SVG Icon Builder | `PX:GUI:ICONS` | `ui/widgets/icons.py` | `make_icon()` |
| Optical Studio Dark Theme | `PX:GUI:STYLING` | `ui/styles/theme.py` | `PALETTE`, `build_stylesheet()` |
| Editor Document & History | `PX:EDITOR:DOCUMENT` | `editor/document.py` | `EditorDocument`, `HistoryEntry`, `jump_to_history()`, `MAX_HISTORY_BYTES` |
| Editor Selection & Masks | `PX:EDITOR:SELECTION` | `editor/selection.py` | `SelectionState`, `build_selection_mask()`, `composite_with_mask()` |
| Editor Basic Edits | `PX:EDITOR:BASIC_EDITS` | `editor/basic_edits.py` | `AdjustmentParams` (9 controls), `apply_adjustments()`, `crop_image()`, `rotate_free()` |
| Editor Noise Engine | `PX:EDITOR:NOISE` | `editor/noise.py` | `NoiseParams`, `apply_noise()`, `generate_random_seed()`, `validate_noise_params()` (Gaussian, S&P, Uniform, Speckle) |
| Shared 33-Tool Page Factory | `PX:GUI:TOOL_FACTORY` | `ui/pages/tool_factory.py` | `TOOL_PAGE_CLASSES`, `create_tool_page()` (zero-duplication Dashboard & Editor 33-op parity) |
| Editor 33-Operation Adapter | `PX:EDITOR:OPERATION_ADAPTER` | `editor/operation_adapter.py` | `EDITOR_OPERATIONS`, `EDITOR_DASHBOARD_CATEGORIES`, `list_operations_by_dashboard_category()`, `execute_editor_operation()`, `search_editor_operations()` |
| Editor Interactive Canvas | `PX:GUI:EDITOR:CANVAS` | `ui/editor/editor_canvas.py` | `EditorCanvas` (empty CTA, zoom/pan, aspect crop, selection, cursors, Before/After) |
| Editor Studio Workspace | `PX:GUI:EDITOR_STUDIO` | `ui/pages/editor_page.py` | `EditorStudioPage`, `EditorExportDialog`, `_op_image_state`, `mode_stack`, `apply_classic_operation()` (dual-mode Canvas + 33-op Dashboard parity) |
| ANPR Domain Exceptions & Models | `PX:ANPR:EXCEPTIONS`, `PX:ANPR:MODELS` | `anpr/exceptions.py`, `anpr/models.py` | `BoundingBox`, `PlateRecognitionResult`, `PipelineResult` |
| ANPR Model Manager | `PX:ANPR:MODEL_MANAGER` | `anpr/model_manager.py` | `ModelManager`, `VERIFIED_MODELS`, `verify_model_integrity()` |
| ANPR Input & Plate Detection | `PX:ANPR:INPUT`, `PX:ANPR:DETECTOR` | `anpr/input_validator.py`, `anpr/detector.py` | `load_and_validate_image()`, `YoloV9OnnxPlateDetector` |
| ANPR Extraction, Perspective, Prep | `PX:ANPR:EXTRACTOR`, `PX:ANPR:PERSPECTIVE`, `PX:ANPR:PREPROCESSOR` | `anpr/extractor.py`, `anpr/perspective.py`, `anpr/preprocessor.py` | `extract_plate_crop()`, `correct_plate_perspective()`, `build_preprocessing_variants()` |
| ANPR Arabic OCR Engine | `PX:ANPR:OCR` | `anpr/ocr_engine.py` | `PaddleOnnxArabicOCREngine`, `visual_ltr_to_logical()` |
| ANPR Normalization & Validation | `PX:ANPR:NORMALIZER`, `PX:ANPR:VALIDATOR` | `anpr/normalizer.py`, `anpr/validator.py` | `normalize_plate_text()`, `validate_plate_text()` |
| ANPR Pipeline & Evaluation | `PX:ANPR:PIPELINE`, `PX:ANPR:EVALUATION` | `anpr/pipeline.py`, `anpr/evaluation.py` | `ANPRPipeline`, `evaluate_predictions()`, `generate_synthetic_vehicle_scene()` |
| ANPR GUI Canvas & Workspace | `PX:GUI:ANPR:CANVAS`, `PX:GUI:ANPR:PAGE` | `ui/anpr/plate_canvas.py`, `ui/pages/plate_recognition_page.py` | `PlateImageCanvas`, `PlateRecognitionPage`, `_ANPRRecognitionTask` |
| ANPR Test Suites | `PX:TEST:ANPR_UNIT`, `PX:TEST:ANPR_INTEGRATION`, `PX:TEST:ANPR_GUI` | `tests/test_anpr_*.py` | Unit, mocked + real ONNX integration, GUI & Visual QA tests |
| Operation Unit Test Suite | `PX:TEST:OPERATIONS` | `tests/test_operations.py` | `pytest` unit tests |
| Smoothing Math Audit Suite | `PX:TEST:SMOOTHING` | `tests/test_smoothing_filters.py` | Pure-NumPy reference, impulse & symmetry checks |
| Histogram & CLAHE Suite | `PX:TEST:HISTOGRAM_EQUALIZATION` | `tests/test_histogram_equalization.py` | Global HE, CLAHE & YCrCb tests |
| DFT Color Preservation Suite | — | `tests/test_ideal_low_pass_color.py` | YCrCb DFT color, BGRA alpha & cache tests |
| Image Viewer Scaling Suite | — | `tests/test_image_viewer_scaling.py` | `100%` native fit & HiDPI zoom readout tests |
| Auto Run & Lazy Cache Suite | `PX:TEST:AUTO_RUN` | `tests/test_auto_run.py` | First-entry Auto Run, debouncing & cache reuse tests |
| Editor Studio Test Suite | `PX:TEST:EDITOR_STUDIO` | `tests/test_editor_studio.py` | State isolation, 33-op equivalence, selection, undo/redo, export |
| Editor/Dashboard 33-Op Parity | `PX:TEST:EDITOR_PARITY` | `tests/test_editor_dashboard_parity.py` | All 33 ops pixel/dtype/Academic/Diagnostics/Undo/Redo/alpha/selection parity |
| 33-Tool RGB/Gray Matrix | `PX:TEST:RGB_GRAYSCALE_MATRIX` | `tests/test_rgb_grayscale_matrix.py` | All 33 ops capability & mode tests |
| Frequency Domain Test Suite | `PX:TEST:FREQUENCY_DOMAIN` | `tests/test_frequency_domain.py` | DFT & mask unit tests |
| Gaussian Filter Test Suite | `PX:TEST:GAUSSIAN_FILTER` | `tests/test_gaussian_filter.py` | Lab 12 `3×3 / 16` weights & impulse verification |
| Order Statistics Test Suite | `PX:TEST:ORDER_STATISTICS` | `tests/test_order_statistics_filters.py` | Shared `sorted_window()` & Min/Median/Max bit-exact parity |
| 18-Lab Coverage Gaps Suite | `PX:TEST:LABS_COVERAGE` | `tests/test_labs_coverage_gaps.py` | Lab 02–18 feature alignment & GUI widget checks |
| Median Filter Test Suite | `PX:TEST:MEDIAN_FILTER` | `tests/test_median_filter.py` | Lab 15 Academic `3×3` + OpenCV `ksize=7`, noise suppression & guards |
| Morphology Test Suite | `PX:TEST:MORPHOLOGY` | `tests/test_morphological_operations.py` | `9×9 CV_8U` SE, `T=128` / Legacy `T=50` binary dilation/erosion invariants |
| LoG Segmentation Test Suite | `PX:TEST:LOG_SEGMENTATION` | `tests/test_log_segmentation.py` | `5×5` LoG coefficients (`sum=0`), `CV_8UC1` vs `CV_32F` polarity |
| Threshold Segmentation Suite | `PX:TEST:THRESHOLD_SEGMENTATION` | `tests/test_threshold_segmentation.py` | Strict `>` boundary (`T=128` / Legacy `T=100`), `{0, 255}` mask & range checks |
| GUI Integration Test Suite | `PX:TEST:GUI_INTEGRATION` | `tests/test_gui_integration.py` | `pytest` GUI & 4-resolution overflow tests across 33 tools |

---

## Section B: Individual Algorithm Explanations (All 33 Operations)

### 1. Image Information & Pixel Inspector (`PX:BASICS:IMAGE_INFO`)
1. **What it does:** Extracts structural image metadata and reads the exact pixel intensity at `(0, 0)` and a user-selected `(row, col)`.
   - **الشرح:** بيطلع بيانات الصورة الأساسية زي العرض والطول وعدد القنوات والـ data type، وبيقرأ قيمة البكسل عند `(0, 0)` وعند أي إحداثي `(row, col)` تختاره.
2. **Academic purpose:** Demonstrates how digital images are represented in memory as 2D grayscale matrices or 3D multi-channel (BGR) arrays.
   - **الشرح:** يوضح إن الصورة في الذاكرة عبارة عن مصفوفة ثنائية للـ grayscale أو ثلاثية للـ BGR الملونة.
3. **Python file:** `operations/basics/image_info.py`
4. **Main function:** `apply(image, row=0, col=0)` (with helper `_format_pixel_value`)
5. **Input:** `np.ndarray` (`(H, W)` grayscale or `(H, W, 3|4)` BGR/BGRA) plus integer `row=0`, `col=0`.
6. **Output:** `dict[str, Any]` containing `width`, `height`, `rows`, `cols`, `total_pixels`, `channels`, `dtype`, `bit_depth`, `color_space`, `pixel_coords`, `pixel_at_origin`, `pixel_value`.
7. **Formula / Representation:** `total_pixels = rows * cols`; `_format_pixel_value` returns `int` for 2D grayscale or `{"B", "G", "R"}` for 3-channel BGR.
8. **Important parameters:** `row = 0`, `col = 0` (defaults).
9. **Logical steps:** (1) `validate_image(image)` -> (2) check integer `(row, col)` bounds -> (3) detect `channels` & `color_space` -> (4) return metadata dict with explicit channel readout.
10. **GUI integration:** `ImageInfoPage` (`PX:GUI:BASICS:IMAGE_INFO`) in `ui/pages/basics_pages.py` — uses `row_spin` / `col_spin` and populates metadata cards.
11. **Original C++ source:** `main (1).cpp` (Python fixes C++ `src.at<uchar>(0, 0)` which only read the blue byte of a BGR pixel).

### 2. BGR to Grayscale Conversion (`PX:BASICS:GRAYSCALE`)
1. **What it does:** Converts a 3-channel BGR (or 4-channel BGRA) image into an 8-bit single-channel grayscale image.
   - **الشرح:** بيحول الصورة الملونة من 3 قنوات (BGR) لقناة واحدة رمادية (Grayscale) من 0 لـ 255.
2. **Academic purpose:** Demonstrates perceptual luminance weighting across Red, Green, and Blue channels and dimensionality reduction before intensity/edge processing.
   - **الشرح:** بيوضح إزاي العين البشرية حساسة للأخضر أكتر من الأزرق، وتقليل القنوات بيبسّط المعالجة اللي بعدها.
3. **Python file:** `operations/basics/grayscale_conversion.py`
4. **Main function:** `apply(image)` -> delegates to `ensure_grayscale(image)`.
5. **Input:** `np.ndarray` (2D grayscale or 3D BGR/BGRA).
6. **Output:** 2D `uint8` `np.ndarray` `(H, W)` without mutating the source image.
7. **Formula:** `Y = 0.299 * R + 0.587 * G + 0.114 * B` (via `cv2.COLOR_BGR2GRAY`).
8. **Important parameters:** `DEFAULT_OUTPUT_FILENAME = "gray_image.jpg"` (suggested save filename).
9. **Logical steps:** (1) Validate input array -> (2) if 2D return copy, else convert via `cv2.COLOR_BGR2GRAY` (or `COLOR_BGRA2GRAY`).
10. **GUI integration:** `GrayscaleConversionPage` (`PX:GUI:BASICS:GRAYSCALE`) in `ui/pages/basics_pages.py` — defaults save dialog to `gray_image.jpg`.
11. **Original C++ source:** `main.cpp` (uploaded last).

### 3. Minimum & Maximum Intensity (`PX:BASICS:MIN_MAX_INTENSITY`)
1. **What it does:** Converts the image to grayscale and finds the global minimum and maximum pixel values along with their first `(row, col)` locations.
   - **الشرح:** بيحول الصورة لـ Grayscale الأول وبعدين بيدور على أقل قيمة إضاءة (أغمق نقطة) وأعلى قيمة (أنور نقطة) ومكانهم فين.
2. **Academic purpose:** Establishes the image's dynamic intensity range inside `[0, 255]`.
   - **الشرح:** بيحدد المدى الفعلي للإضاءة جوه الصورة قبل أي تحسين للتباين.
3. **Python file:** `operations/basics/min_max_intensity.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** `dict[str, Any]` with `min_intensity`, `max_intensity`, `min_coords`, `max_coords`, `pixel_at_origin_gray`, and `gray_image`.
7. **Formula:** `min_val = min(Gray[i, j])`, `max_val = max(Gray[i, j])` via `np.argmin` / `np.argmax` + `np.unravel_index`.
8. **Important parameters:** None (grayscale conversion is always applied before scanning).
9. **Logical steps:** (1) `ensure_grayscale(image)` -> (2) find flat min/max indices -> (3) convert to `(row, col)` -> (4) return stats and grayscale image.
10. **GUI integration:** `MinMaxIntensityPage` (`PX:GUI:BASICS:MIN_MAX_INTENSITY`) in `ui/pages/basics_pages.py` — updates two stat cards and coordinate summary.
11. **Original C++ source:** `main (2).cpp` (fixes C++ bug where `dst` was gray but `src` was scanned).

### 4. Translation (`PX:GEOMETRY:TRANSLATION`)
1. **What it does:** Shifts the image horizontally by `tx` pixels and vertically by `ty` pixels.
   - **الشرح:** بيحرك الصورة أفقيًا بمقدار `tx` ورأسيًا بمقدار `ty` بكسل.
2. **Academic purpose:** Introduces 2D homogeneous affine transformation matrices (`2x3`) and `cv2.warpAffine`.
   - **الشرح:** بيشرح إزاي الإزاحة بتتم باستخدام مصفوفة التحويل الـ Affine.
3. **Python file:** `operations/geometry/translation.py`
4. **Main function:** `apply(image, tx=50.0, ty=50.0)` (helper `build_translation_matrix`).
5. **Input:** `np.ndarray`, `tx: float`, `ty: float`.
6. **Output:** Translated `np.ndarray` with original `(rows, cols)` dimensions.
7. **Formula / Matrix:** `M = [[1, 0, tx], [0, 1, ty]]`, `x' = x + tx`, `y' = y + ty`.
8. **Important parameters:** `DEFAULT_TX = 50.0`, `DEFAULT_TY = 50.0`.
9. **Logical steps:** (1) `validate_image` -> (2) build `float32` `2x3` matrix -> (3) call `cv2.warpAffine`.
10. **GUI integration:** `TranslationPage` (`PX:GUI:GEOMETRY:TRANSLATION`) in `ui/pages/geometry_pages.py` — `tx_spin`, `ty_spin`, live `KernelMatrixView`.
11. **Original C++ source:** `main (3).cpp`.

### 5. Rotation (`PX:GEOMETRY:ROTATION`)
1. **What it does:** Rotates the image around its center `(cols / 2, rows / 2)` by `angle` degrees and `scale`.
   - **الشرح:** بيلف الصورة حوالين مركزها بزاوية معينة (افتراضي 45 درجة) مع إمكانية التكبير أو التصغير.
2. **Academic purpose:** Demonstrates manual construction of the trigonometric `2x3` affine rotation matrix (`myGetRotationMatrix2D`) without calling OpenCV's built-in helper.
   - **الشرح:** بيورّي إزاي نحسب مصفوفة الدوران يدويًا بالـ `cos` والـ `sin` حوالين المركز بدل ما نستخدم دالة جاهزة.
3. **Python file:** `operations/geometry/rotation.py`
4. **Main function:** `apply(image, angle=45.0, scale=1.0)` (helper `build_rotation_matrix`).
5. **Input:** `np.ndarray`, `angle: float`, `scale: float > 0`.
6. **Output:** Rotated `np.ndarray` of original canvas dimensions.
7. **Formula / Matrix:** `angle_rad = angle * pi / 180`, `alpha = scale * cos(angle_rad)`, `beta = scale * sin(angle_rad)`, `M = [[alpha, beta, (1 - alpha)*cx - beta*cy], [-beta, alpha, beta*cx + (1 - alpha)*cy]]`.
8. **Important parameters:** `DEFAULT_ANGLE = 45.0`, `DEFAULT_SCALE = 1.0`.
9. **Logical steps:** (1) `validate_image` -> (2) compute center `(cols/2, rows/2)` -> (3) `build_rotation_matrix` -> (4) `cv2.warpAffine`.
10. **GUI integration:** `RotationPage` (`PX:GUI:GEOMETRY:ROTATION`) in `ui/pages/geometry_pages.py` — `angle_spin`, `scale_spin`, live `2x3` matrix grid.
11. **Original C++ source:** `main (3).cpp`.

### 6. Flipping (`PX:GEOMETRY:FLIPPING`)
1. **What it does:** Mirrors the image vertically (`0`), horizontally (`1`), or along both axes (`-1`).
   - **الشرح:** بيعكس الصورة كأنها في مراية: رأسي (`0`) أو أفقي (`1`) أو الاتنين مع بعض (`-1`).
2. **Academic purpose:** Demonstrates coordinate reflection using OpenCV's canonical `flipCode` conventions.
   - **الشرح:** بيوضح انعكاس الإحداثيات في المحور السيني والصادي.
3. **Python file:** `operations/geometry/flipping.py`
4. **Main function:** `apply(image, flip_code=0)`
5. **Input:** `np.ndarray`, `flip_code in (0, 1, -1)`.
6. **Output:** Reflected `np.ndarray` of identical shape.
7. **Formula:** `0` flips rows (`X-axis`), `1` flips columns (`Y-axis`), `-1` flips both via `cv2.flip`.
8. **Important parameters:** `FLIP_X = 0`, `FLIP_Y = 1`, `FLIP_BOTH = -1`.
9. **Logical steps:** (1) `validate_image` -> (2) check `flip_code in (0, 1, -1)` -> (3) `cv2.flip(image, flip_code)`.
10. **GUI integration:** `FlippingPage` (`PX:GUI:GEOMETRY:FLIPPING`) in `ui/pages/geometry_pages.py` — 3 radio buttons in `QButtonGroup`.
11. **Original C++ source:** `main (3).cpp`.

### 7. Scaling (`PX:GEOMETRY:SCALING`)
1. **What it does:** Supports **Academic Mode** (crops top-left quadrant `[0 : rows // 2, 0 : cols // 2]` and enlarges by fixed `2×`) and **Custom Mode** (scales the full image by independent X/Y factors in `[0.25, 4.0]`).
   - **الشرح:** بيدعم وضعين: **Academic Mode** (بيقص الربع العلوي الشمال ويكبّره الضعف `2×` زي C++ بالضبط) و **Custom Mode** (بيكبّر أو يصغّر الصورة كاملة بعوامل X وY من `0.25` لحد `4.0`).
2. **Academic purpose:** Demonstrates spatial cropping + non-interpolating Nearest Neighbor magnification (`cv2.INTER_NEAREST`) alongside full-image non-uniform scaling.
   - **الشرح:** بيوضح إزاي Nearest Neighbor بينسخ أقرب بكسل بدون تنعيم فبيحافظ على الحواف الحادة.
3. **Python file:** `operations/geometry/scaling.py`
4. **Main function:** `apply(image, mode="academic", scale_x=1.0, scale_y=1.0)` (with helper `predict_output_dimensions`).
5. **Input:** `np.ndarray`, `mode in ("academic", "custom")`, `scale_x` and `scale_y` in `[0.25, 4.0]`.
6. **Output:** Resized `np.ndarray` using `cv2.INTER_NEAREST`.
7. **Formula:** Academic: `crop = image[0:rows//2, 0:cols//2]`, `cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)`; Custom: `cv2.resize(image, (round(cols*scale_x), round(rows*scale_y)), interpolation=cv2.INTER_NEAREST)`.
8. **Important parameters:** `MODE_ACADEMIC = "academic"`, `ACADEMIC_SCALE_FACTOR = 2.0`, `MIN_CUSTOM_SCALE = 0.25`, `MAX_CUSTOM_SCALE = 4.0`.
9. **Logical steps:** (1) Validate image & mode/bounds via `predict_output_dimensions` -> (2) in Academic Mode, slice top-left half and resize `2×` -> (3) in Custom Mode, resize full image to `(output_width, output_height)` with `INTER_NEAREST`.
10. **GUI integration:** `ScalingPage` (`PX:GUI:GEOMETRY:SCALING`) in `ui/pages/geometry_pages.py` — mode radio buttons, `scale_x_spin`, `scale_y_spin` (`0.25..4.0`), `aspect_ratio_checkbox` (`Maintain Aspect Ratio`), and live predicted dimension readout.
11. **Original C++ source:** `main (3).cpp`.

### 8. Skewing (`PX:GEOMETRY:SKEWING`)
1. **What it does:** Solves a 3-point affine linear system and warps the image to create horizontal shear/skew.
   - **الشرح:** بيعمل ميل (Shear/Skew) للصورة عن طريق حل معادلتين خطيتين من 3 نقط أصلية ومقابلتها.
2. **Academic purpose:** Demonstrates `myGetAffineTransform` — solving `A * px = bx` and `A * py = by` from 3 non-collinear points.
   - **الشرح:** بيثبت إن أي 3 نقط غير على استقامة واحدة بيحددوا مصفوفة الـ Affine `2x3` بالكامل.
3. **Python file:** `operations/geometry/skewing.py`
4. **Main function:** `apply(image, skew_offset=30.0, src_points=None, dst_points=None)` (helpers `get_default_points`, `build_affine_transform`).
5. **Input:** `np.ndarray` (at least `2x2`), `skew_offset: float`.
6. **Output:** Skewed `np.ndarray` with original `(rows, cols)` shape.
7. **Formula / Linear System:** `src = [(0,0), (cols-1,0), (skew_offset, rows-1)]`, `dst = [(0,0), (cols-1,0), (0, rows-1)]`; solve `A @ px = dst_x` and `A @ py = dst_y` where `A = [src | 1]`.
8. **Important parameters:** `DEFAULT_SKEW_OFFSET = 30.0`.
9. **Logical steps:** (1) `validate_image` -> (2) resolve 3 point pairs -> (3) solve linear systems with `np.linalg.solve` (checking `|det| > 1e-9`) -> (4) `cv2.warpAffine`.
10. **GUI integration:** `SkewingPage` (`PX:GUI:GEOMETRY:SKEWING`) in `ui/pages/geometry_pages.py` — `offset_spin`, point-correspondence readout, live `2x3` `KernelMatrixView`.
11. **Original C++ source:** `main (3).cpp`.

### 9. Histogram Calculation (`PX:HISTOGRAM:CALCULATION`)
1. **What it does:** Converts the image to grayscale and computes the exact pixel count for each intensity `0..255`.
   - **الشرح:** بيحسب عدد البكسلات لكل درجة إضاءة من 0 (أسود) لحد 255 (أبيض).
2. **Academic purpose:** Quantifies global brightness and contrast distribution via discrete intensity frequencies.
   - **الشرح:** بيكشف توزيع الإضاءة في الصورة: هل هي غامقة، فاتحة، ولا تباينها ضعيف.
3. **Python file:** `operations/histogram/histogram_calculation.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** `dict[str, Any]` (`gray_image`, `histogram` length-256 `int64`, `total_pixels`, `non_zero_counts`).
7. **Formula:** `hist[g] = count(gray == g)` computed efficiently via `np.bincount(gray.ravel(), minlength=256)`.
8. **Important parameters:** None in algorithm; GUI has bin inspector `0..255` (default `128`).
9. **Logical steps:** (1) `ensure_grayscale(image)` -> (2) `np.bincount(..., minlength=256)` -> (3) extract non-zero dict -> (4) return results.
10. **GUI integration:** `HistogramCalculationPage` (`PX:GUI:HISTOGRAM:CALCULATION`) in `ui/pages/histogram_pages.py` — Matplotlib `HistogramCanvas`, `bin_spin`, and non-zero frequency `QTableWidget`.
11. **Original C++ source:** `main (4).cpp`.

### 10. Histogram Equalization (`PX:HISTOGRAM:EQUALIZATION`)
1. **What it does:** Enhances image contrast via **Classic Global HE** (`cv2.equalizeHist`) or **CLAHE** (`cv2.createCLAHE`), while preserving natural RGB colors in `YCrCb` luminance space when enabled.
   - **الشرح:** بيحسن تباين الصورة بطريقتين: الطريقة الكلاسيكية (Global HE) أو CLAHE اللي بتقسم الصورة لمربعات وتتحكم في حد التكبير عشان متزودش الضوضاء، ومع الصور الملونة بيحسن إضاءة `Y` بس في نظام `YCrCb` عشان الألوان متتبوظش.
2. **Academic purpose:** Compares global CDF remapping against Contrast Limited Adaptive Histogram Equalization and luminance-only color enhancement.
   - **الشرح:** بيوضح الفرق بين فرد الـ histogram على الصورة كلها وبين CLAHE المحلية وحماية ألوان RGB.
3. **Python file:** `operations/histogram/histogram_equalization.py`
4. **Main function:** `apply(image, mode="classic", clip_limit=2.0, tile_grid_size=8, preserve_color=True)`
5. **Input:** `np.ndarray` (2D grayscale or 3/4-channel BGR/BGRA).
6. **Output:** `dict[str, Any]` (`gray_image`, `equalized_image`, `original_histogram`, `equalized_histogram`, `total_pixels`, `input_channel_before`, `output_channel_after`, `mode`, `color_handling`, `clip_limit`, `tile_grid_size`, `metrics`).
7. **Formula:** Classic `cv2.equalizeHist(ch)`; CLAHE local `N×N` CDF clipped at `clip_limit` + bilinear tile blending; Color `BGR -> YCrCb -> equalize(Y) + preserve(Cr, Cb) -> BGR`.
8. **Important parameters:** `mode` (`"clahe"` default in GUI / `"classic"` API default), `clip_limit` (`[0.5, 40.0]`, default `2.0`), `tile_grid_size` (`[2, 32]`, default `8`), `preserve_color` (default `True`).
9. **Logical steps:** (1) `validate_image` & validate parameters -> (2) split `YCrCb` luminance for color with `preserve_color=True` or convert to grayscale -> (3) apply `_equalize_channel` (Classic or CLAHE) -> (4) compute before/after histograms & contrast metrics.
10. **GUI integration:** `HistogramEqualizationPage` (`PX:GUI:HISTOGRAM:EQUALIZATION`) in `ui/pages/histogram_pages.py` — provides CLAHE vs Classic radios, Clip Limit & Tile Grid controls, `Preserve Color via YCrCb Luminance` checkbox, preserved Original preview, Equalized preview, and dual labeled Matplotlib `plot_comparison`.
11. **Original C++ source:** `main (4).cpp` (enhanced with CLAHE + YCrCb luminance preservation).

### 11. Image Negative (`PX:INTENSITY:NEGATIVE`)
1. **What it does:** Inverts grayscale pixel intensities so dark becomes bright and bright becomes dark.
   - **الشرح:** بيعكس ألوان الإضاءة: الأسود (0) يبقى أبيض (255) والأبيض يبقى أسود زي نيجاتيف الصور.
2. **Academic purpose:** Demonstrates point-wise linear intensity reversal for enhancing white/gray detail in dark regions.
   - **الشرح:** بيساعد نوضح التفاصيل الفاتحة المستخبية جوة الخلفية الغامقة.
3. **Python file:** `operations/intensity/negative.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** 2D `uint8` grayscale image.
7. **Formula:** `Output = 255 - Input` (computed in `int16` before casting to `uint8`).
8. **Important parameters:** None (`L - 1 = 255` fixed for 8-bit images).
9. **Logical steps:** (1) `ensure_grayscale(image)` -> (2) compute `(255 - gray.astype(np.int16)).astype(np.uint8)`.
10. **GUI integration:** `NegativePage` (`PX:GUI:INTENSITY:NEGATIVE`) in `ui/pages/intensity_pages.py`.
11. **Original C++ source:** `main (5).cpp`.

### 12. Logarithmic Transformation (`PX:INTENSITY:LOGARITHMIC`)
1. **What it does:** Applies `log(Input + 1)` to every grayscale pixel and min-max normalizes the result to `[0, 255]`.
   - **الشرح:** بيطبق دالة اللوغاريتم `log(Input + 1)` وبعدين بيعمل normalization من 0 لـ 255 عشان يظهر القيم الغامقة.
2. **Academic purpose:** Expands narrow low-intensity ranges while compressing high-intensity peaks (dynamic range compression).
   - **الشرح:** بيوسع درجات الإضاءة الغامقة ويضغط القيم العالية جدًا، مفيد في الصور المظلمة أو طيف فورييه.
3. **Python file:** `operations/intensity/logarithmic.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** 2D `uint8` normalized grayscale image.
7. **Formula:** `Output = normalize(log(Input + 1), 0, 255, cv2.NORM_MINMAX)` + `cv2.convertScaleAbs`.
8. **Important parameters:** `+ 1.0` offset prevents `log(0) = -inf`.
9. **Logical steps:** (1) `ensure_grayscale(image)` -> (2) `np.log(gray.astype(np.float32) + 1.0)` -> (3) `cv2.normalize(..., 0, 255, NORM_MINMAX)` -> (4) `cv2.convertScaleAbs`.
10. **GUI integration:** `LogarithmicPage` (`PX:GUI:INTENSITY:LOGARITHMIC`) in `ui/pages/intensity_pages.py`.
11. **Original C++ source:** `main (5).cpp`.

### 13. Power Transformation / Gamma (`PX:INTENSITY:POWER`)
1. **What it does:** Raises raw grayscale pixel intensities to `exponent` (default `1.5`) and normalizes to `[0, 255]`.
   - **الشرح:** بيرفع قيمة كل بكسل للأس `1.5` (أو القيمة المختارة) وبعدين بيعمل normalization من 0 لـ 255.
2. **Academic purpose:** Demonstrates power-law intensity remapping where `exponent > 1` compresses dark regions and stretches bright highlights.
   - **الشرح:** دالة الأس (Power-law) لما الأس يكون أكبر من 1 بتغمّق الدرجات المتوسطة وتبرز التفاصيل الفاتحة.
3. **Python file:** `operations/intensity/power_gamma.py`
4. **Main function:** `apply(image, exponent=1.5)`
5. **Input:** `np.ndarray`, `exponent: float > 0`.
6. **Output:** 2D `uint8` normalized grayscale image.
7. **Formula:** `Output = normalize(Input ^ exponent, 0, 255, cv2.NORM_MINMAX)` + `cv2.convertScaleAbs`.
8. **Important parameters:** `DEFAULT_EXPONENT = 1.5` (exact C++ exponent preserved).
9. **Logical steps:** (1) Validate `exponent > 0` & `ensure_grayscale` -> (2) `np.power(gray.astype(np.float64), exponent)` -> (3) `cv2.normalize(..., 0, 255, NORM_MINMAX)` -> (4) `cv2.convertScaleAbs`.
10. **GUI integration:** `PowerGammaPage` (`PX:GUI:INTENSITY:POWER`) in `ui/pages/intensity_pages.py` — `exp_spin` (`0.1..5.0`, default `1.5`).
11. **Original C++ source:** `main (5).cpp`.

### 14. Bit Plane Slicing (`PX:INTENSITY:BIT_PLANE`)
1. **What it does:** Extracts a binary image showing which pixels have bit `mask` (default `64`, i.e., `2^6`) set to `1`.
   - **الشرح:** بيفحص بت معين جوه كل بكسل (الافتراضي mask=64 يعني البت السادس) ويحوله لصورة أبيض وأسود (255 أو 0).
2. **Academic purpose:** Shows how 8-bit pixels decompose into 8 binary bit planes, where MSB planes (`64`, `128`) carry structure and LSB planes carry fine detail/noise.
   - **الشرح:** بيوضح إن البتات الكبيرة (زي 64 و128) شايلة الشكل الأساسي للصورة والبتات الصغيرة شايلة التفاصيل الدقيقة والضوضاء.
3. **Python file:** `operations/intensity/bit_plane_slicing.py`
4. **Main function:** `apply(image, mask=64)`
5. **Input:** `np.ndarray`, integer `mask` in `1..255`.
6. **Output:** Binary 2D `uint8` image (`0` or `255`).
7. **Formula:** `Output = 255 if (Input & mask) != 0 else 0`.
8. **Important parameters:** `DEFAULT_MASK = 64`, `VALID_MASKS = (1, 2, 4, 8, 16, 32, 64, 128)`.
9. **Logical steps:** (1) Validate integer `mask` in `1..255` -> (2) `ensure_grayscale` -> (3) `np.where((gray & mask) != 0, 255, 0).astype(np.uint8)`.
10. **GUI integration:** `BitPlaneSlicingPage` (`PX:GUI:INTENSITY:BIT_PLANE`) in `ui/pages/intensity_pages.py` — `mask_combo` selector defaulting to `64`.
11. **Original C++ source:** `main (5).cpp`.

### 15. Gray Level Slicing (`PX:INTENSITY:GRAY_LEVEL`)
1. **What it does:** Maps pixels strictly between `lower` (`100`) and `upper` (`200`) to `255` with **Preserve** (keeps background) or **Suppress** (sets outside pixels to constant `C`, default `0`) mode.
   - **الشرح:** بيحوّل البكسلات اللي قيمتها أكبر من 100 وأصغر من 200 (بشكل صارم) للأبيض `255` ويسيب الخلفية (`Preserve`) أو يضبطها لقيمة ثابتة (`Suppress`)، مع وجود زر Preset `130–200` للمرجع السابق.
2. **Academic purpose:** Demonstrates band-pass gray-level highlighting with background preservation or suppression (Lab 11).
3. **Python file:** `operations/intensity/gray_level_slicing.py`
4. **Main function:** `apply(image, lower=100, upper=200, mode="preserve", outside_value=0)`
5. **Input:** `np.ndarray`, integer `lower`, integer `upper` (`0 <= lower < upper <= 255`), `mode in ("preserve", "suppress")`, `outside_value` in `[0, 255]`.
6. **Output:** 2D `uint8` grayscale image.
7. **Formula:** Preserve `255 if (A < r < B) else r`; Suppress `255 if (A < r < B) else C`.
8. **Important parameters:** `DEFAULT_LOWER = 100`, `DEFAULT_UPPER = 200`, `LEGACY_LOWER = 130`, `DEFAULT_OUTSIDE_VALUE = 0`.
9. **Logical steps:** (1) Validate bounds, mode & `C` -> (2) `ensure_grayscale` -> (3) `mask = (gray > low) & (gray < high)` -> (4) `np.where(mask, 255, outside)`.
10. **GUI integration:** `GrayLevelSlicingPage` (`PX:GUI:INTENSITY:GRAY_LEVEL`) in `ui/pages/intensity_pages.py` — `lower_spin` (`100`), `upper_spin` (`200`), `mode_combo`, `outside_spin`, Lab 11 & Legacy presets.
11. **Original C++ source:** `main (5).cpp` & Lab 11 (`Image_Processing_Labs_Results.pdf`).

### 16. Traditional Smoothing Filter (`PX:SMOOTHING:TRADITIONAL`)
1. **What it does:** Smooths the image by averaging each `3x3` neighborhood equally (sum divided by `9`).
   - **الشرح:** بينعّم الصورة عن طريق حساب متوسط الـ 9 بكسلات اللي في نافذة `3x3` بالتساوي (قسمة على 9).
2. **Academic purpose:** Baseline spatial box low-pass filter for noise reduction.
   - **الشرح:** أبسط فلتر تنعيم (Box/Mean filter) لتقليل الضوضاء العالية.
3. **Python file:** `operations/smoothing/traditional_filter.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (2D grayscale or 3D BGR/BGRA).
6. **Output:** Smoothed `np.ndarray` of identical shape and dtype.
7. **Kernel:** `DIVISOR = 9`, `RAW_KERNEL = 3x3` of `1`s, `KERNEL = RAW_KERNEL / 9.0`.
8. **Important parameters:** `DIVISOR = 9` (fixed).
9. **Logical steps:** (1) `validate_image` -> (2) `cv2.filter2D(image, -1, KERNEL)`.
10. **GUI integration:** `TraditionalFilterPage` (`PX:GUI:SMOOTHING:TRADITIONAL`) in `ui/pages/smoothing_pages.py` — shows `3x3` `KernelMatrixView` with `÷ 9`.
11. **Original C++ source:** `main (6).cpp`.

### 17. Pyramidal Smoothing Filter (`PX:SMOOTHING:PYRAMIDAL`)
1. **What it does:** Applies a `5x5` weighted spatial filter whose weights peak at the center (`9`) and taper linearly outward, divided by `81`.
   - **الشرح:** فلتر تنعيم `5x5` أوزانه بتزيد تدريجيًا ناحية المركز (القمة 9) زي الهرم، وبنقسم على مجموع الأوزان `81`.
2. **Academic purpose:** Reduces blurring artifacts compared to uniform box filters by giving central pixels stronger weight.
   - **الشرح:** بيقلل تشوه الحواف (ringing) مقارنة بالفلتر العادي لأنه بيدي وزن أكبر للبكسل اللي في النص.
3. **Python file:** `operations/smoothing/pyramidal_filter.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** Smoothed `np.ndarray` of identical shape and dtype.
7. **Kernel:** `DIVISOR = 81`, `RAW_KERNEL = [[1,2,3,2,1],[2,4,6,4,2],[3,6,9,6,3],[2,4,6,4,2],[1,2,3,2,1]]`.
8. **Important parameters:** `DIVISOR = 81` (sum of all 25 entries).
9. **Logical steps:** (1) `validate_image` -> (2) `cv2.filter2D(image, -1, KERNEL)`.
10. **GUI integration:** `PyramidalFilterPage` (`PX:GUI:SMOOTHING:PYRAMIDAL`) in `ui/pages/smoothing_pages.py` — shows `5x5` matrix + `÷ 81`.
11. **Original C++ source:** `main (6).cpp`.

### 18. Circular Smoothing Filter (`PX:SMOOTHING:CIRCULAR`)
1. **What it does:** Averages pixels inside a `5x5` circular disk mask (4 corners zeroed out) divided by `21`.
   - **الشرح:** بيعمل تنعيم داخل شكل دائري جوه نافذة `5x5` بعد تصفير الأركان الأربعة والقسمة على `21`.
2. **Academic purpose:** Approximates an isotropic circular neighborhood instead of a square box.
   - **الشرح:** بيقرب شكل الدائرة عشان التأثير يكون متساوي في الاتجاهات بدل المربع.
3. **Python file:** `operations/smoothing/circular_filter.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** Smoothed `np.ndarray` of identical shape and dtype.
7. **Kernel:** `DIVISOR = 21`, `RAW_KERNEL = [[0,1,1,1,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[0,1,1,1,0]]`.
8. **Important parameters:** `DIVISOR = 21` (21 active `1`s).
9. **Logical steps:** (1) `validate_image` -> (2) `cv2.filter2D(image, -1, KERNEL)`.
10. **GUI integration:** `CircularFilterPage` (`PX:GUI:SMOOTHING:CIRCULAR`) in `ui/pages/smoothing_pages.py` — shows `5x5` matrix + `÷ 21`.
11. **Original C++ source:** `main (6).cpp`.

### 19. Cone Smoothing Filter (`PX:SMOOTHING:CONE`)
1. **What it does:** Smooths using a `5x5` cone-shaped radial weight distribution peaking at `5` in the center, divided by `25`.
   - **الشرح:** فلتر تنعيم `5x5` على شكل مخروط: أعلى وزن في المركز (`5`) وحواليه `2` والأركان صفر، والقسمة على `25`.
2. **Academic purpose:** Radial spatial low-pass kernel balancing noise suppression and center-detail preservation.
   - **الشرح:** بيركز الوزن في المركز ويقلله تدريجيًا بره فيحافظ على شكل التفاصيل أحسن.
3. **Python file:** `operations/smoothing/cone_filter.py`
4. **Main function:** `apply(image)`
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** Smoothed `np.ndarray` of identical shape and dtype.
7. **Kernel:** `DIVISOR = 25`, `RAW_KERNEL = [[0,0,1,0,0],[0,2,2,2,0],[1,2,5,2,1],[0,2,2,2,0],[0,0,1,0,0]]`.
8. **Important parameters:** `DIVISOR = 25` (sum of weights).
9. **Logical steps:** (1) `validate_image` -> (2) `cv2.filter2D(image, -1, KERNEL)`.
10. **GUI integration:** `ConeFilterPage` (`PX:GUI:SMOOTHING:CONE`) in `ui/pages/smoothing_pages.py` — shows `5x5` matrix + `÷ 25`.
11. **Original C++ source:** `main (6).cpp`.

### 20. Laplacian Edge Detection (`PX:EDGES:LAPLACIAN`)
1. **What it does:** Computes the 8-neighbor second-order derivative edge response in signed `CV_32F` and normalizes to `0..255`.
   - **الشرح:** بيكتشف الحواف في كل الاتجاهات باستخدام المشتقة التانية (Laplacian) بدقة `float32` عشان ميضيعش القيم السالبة.
2. **Academic purpose:** Demonstrates an isotropic (rotation-invariant) second-derivative edge detector (`center = -8`, `8 neighbors = +1`).
   - **الشرح:** فلتر متماثل (Isotropic) بيلقط الحواف بغض النظر عن اتجاهها.
3. **Python file:** `operations/edges/laplacian.py`
4. **Main function:** `apply(image, visualization="magnitude")` (helpers `compute_response`, `_response_to_uint8`).
5. **Input:** `np.ndarray`, `visualization in ("magnitude", "signed")`.
6. **Output:** 2D `uint8` normalized edge map (or `float32` from `compute_response`).
7. **Kernel:** `[[1, 1, 1], [1, -8, 1], [1, 1, 1]]` convolved with `cv2.CV_32F`.
8. **Important parameters:** `visualization = "magnitude"` (`|R|` default) or `"signed"`.
9. **Logical steps:** (1) `ensure_grayscale` & `cv2.filter2D(..., cv2.CV_32F, KERNEL)` -> (2) take `abs` or raw -> (3) guard flat image -> (4) `cv2.normalize(..., 0, 255, NORM_MINMAX)`.
10. **GUI integration:** `LaplacianPage` (`PX:GUI:EDGES:LAPLACIAN`) in `ui/pages/edge_pages.py` — `vis_combo` + `3x3` `KernelMatrixView`.
11. **Original C++ source:** `main (7).cpp`.

### 21. Horizontal Sobel `Gy` (`PX:EDGES:SOBEL_HORIZONTAL`)
1. **What it does:** Computes vertical intensity differences (`Gy`) in signed `CV_32F` to highlight horizontal edges.
   - **الشرح:** بيكتشف الحواف الأفقية عن طريق طرح الصف اللي فوق من الصف اللي تحت بدقة `float32`.
2. **Academic purpose:** First-order directional gradient operator along Y (`Gy`) with smoothing along X (`1, 2, 1`).
   - **الشرح:** مشتقة أولى في الاتجاه الرأسي بتلقط خطوط العرض (الحواف الأفقية).
3. **Python file:** `operations/edges/sobel_horizontal.py`
4. **Main function:** `apply(image, visualization="magnitude")` (helper `compute_response`).
5. **Input:** `np.ndarray`, `visualization in ("magnitude", "signed")`.
6. **Output:** 2D `uint8` normalized horizontal edge map.
7. **Kernel:** `Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]` (`cv2.CV_32F`).
8. **Important parameters:** `visualization = "magnitude"` or `"signed"`.
9. **Logical steps:** (1) Validate `visualization` -> (2) `compute_response` (`CV_32F`) -> (3) `abs` or signed -> (4) `cv2.normalize` to `uint8`.
10. **GUI integration:** `SobelHorizontalPage` (`PX:GUI:EDGES:SOBEL_HORIZONTAL`) in `ui/pages/edge_pages.py`.
11. **Original C++ source:** `main (7).cpp` (fixes C++ `ddepth=-1` unsigned truncation bug by using `cv2.CV_32F`).

### 22. Vertical Sobel `Gx` (`PX:EDGES:SOBEL_VERTICAL`)
1. **What it does:** Computes horizontal intensity differences (`Gx`) in signed `CV_32F` to highlight vertical edges.
   - **الشرح:** بيكتشف الحواف الرأسية عن طريق طرح العمود الشمال من العمود اليمين بدقة `float32`.
2. **Academic purpose:** First-order directional gradient operator along X (`Gx`).
   - **الشرح:** مشتقة أولى في الاتجاه الأفقي بتلقط خطوط الطول (الحواف الرأسية).
3. **Python file:** `operations/edges/sobel_vertical.py`
4. **Main function:** `apply(image, visualization="magnitude")` (helper `compute_response`).
5. **Input:** `np.ndarray`, `visualization in ("magnitude", "signed")`.
6. **Output:** 2D `uint8` normalized vertical edge map.
7. **Kernel:** `Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]` (`cv2.CV_32F`).
8. **Important parameters:** `visualization = "magnitude"` or `"signed"`.
9. **Logical steps:** (1) Validate `visualization` -> (2) `compute_response` (`CV_32F`) -> (3) `abs` or signed -> (4) `cv2.normalize` to `uint8`.
10. **GUI integration:** `SobelVerticalPage` (`PX:GUI:EDGES:SOBEL_VERTICAL`) in `ui/pages/edge_pages.py`.
11. **Original C++ source:** `main (7).cpp`.

### 23. Diagonal Edge Detection `GD` (`PX:EDGES:DIAGONAL`)
1. **What it does:** Computes diagonal intensity differences (`GD`) in signed `CV_32F` to highlight diagonal edges.
   - **الشرح:** بيكتشف الحواف المائلة (القطرية) باستخدام مصفوفة `GD` بدقة `float32`.
2. **Academic purpose:** Asymmetric diagonal gradient mask weighting top-left positive against bottom-right negative pixels.
   - **الشرح:** مصفوفة اتجاهية متخصصة في الحواف المائلة بزاوية 45 درجة.
3. **Python file:** `operations/edges/diagonal_edge.py`
4. **Main function:** `apply(image, visualization="magnitude")` (helper `compute_response`).
5. **Input:** `np.ndarray`, `visualization in ("magnitude", "signed")`.
6. **Output:** 2D `uint8` normalized diagonal edge map.
7. **Kernel:** `GD = [[2, 1, 0], [1, 0, -1], [0, -1, -2]]` (`cv2.CV_32F`).
8. **Important parameters:** `visualization = "magnitude"` or `"signed"`.
9. **Logical steps:** (1) Validate `visualization` -> (2) `compute_response` (`CV_32F`) -> (3) `abs` or signed -> (4) `cv2.normalize` to `uint8`.
10. **GUI integration:** `DiagonalEdgePage` (`PX:GUI:EDGES:DIAGONAL`) in `ui/pages/edge_pages.py`.
11. **Original C++ source:** `main (7).cpp`.

### 24. Combined Directional Edges (`PX:EDGES:COMBINED`)
1. **What it does:** Merges Horizontal Sobel (`|Gy|`), Vertical Sobel (`|Gx|`), and Diagonal (`|GD|`) responses with equal `1:1:1` weights and normalizes to `0..255`.
   - **الشرح:** بيجمع استجابة الحواف الأفقية والرأسية والقطرية بأوزان متساوية (`1.0` لكل واحد) بعد أخذ القيمة المطلقة ويطلع خريطة حواف كاملة.
2. **Academic purpose:** Produces an omnidirectional edge map by summing orthogonal and diagonal gradient magnitudes without polarity cancellation.
   - **الشرح:** بيجمع كل الاتجاهات في صورة واحدة وبياخد `abs` الأول عشان الإشارات السالبة والموجبة متلغيش بعضها.
3. **Python file:** `operations/edges/combined_edges.py`
4. **Main function:** `apply(image)` (helper `compute_combined_response`).
5. **Input:** `np.ndarray` (grayscale or BGR/BGRA).
6. **Output:** 2D `uint8` normalized unified edge map.
7. **Formula:** `Combined = normalize(|Gy| + |Gx| + |GD|, 0, 255, cv2.NORM_MINMAX)` via `cv2.addWeighted(..., 1.0, ..., 1.0, 0.0)`.
8. **Important parameters:** Equal weights `1.0` for `Gy`, `Gx`, `GD`.
9. **Logical steps:** (1) Call `compute_response` from `sobel_horizontal`, `sobel_vertical`, `diagonal_edge` and take `np.abs` -> (2) combine via `cv2.addWeighted` (`1.0` weights) -> (3) guard flat images -> (4) `cv2.normalize` to `uint8`.
10. **GUI integration:** `CombinedEdgesPage` (`PX:GUI:EDGES:COMBINED`) in `ui/pages/edge_pages.py` — shows all 3 kernels (`Gy`, `Gx`, `GD`) vertically inside the Inspector.
11. **Original C++ source:** `main (7).cpp`.

### 25. Ideal Circular Low-Pass Filter (DFT) (`PX:FREQUENCY_DOMAIN:IDEAL_LOWPASS`)
1. **What it does:** By default (`preserve_color=True`), isolates `Y` luminance in `YCrCb` to preserve color chrominance (`Cr`, `Cb`, and any alpha channel), pads to optimal even DFT dimensions, computes and caches the forward DFT once, shifts low frequencies to the center, multiplies real and imaginary planes by a circular binary mask (`D < D0`), restores quadrants, computes scaled real IDFT, reconstructs `BGR(A)` (or normalizes `[0, 1]` grayscale when `preserve_color=False`), and crops back to original size.
   - **الشرح:** بيشتغل افتراضيًا على قناة الإضاءة `Y` في نظام `YCrCb` عشان يحافظ على ألوان الصورة (مع إمكانية التحويل للرمادي الأكاديمي)، ويعمل padding لأبعاد زوجية مناسبة للـ DFT، ويحسب التحويل مرة واحدة ويخزنه، بعدين يبدل الأرباع عشان الترددات المنخفضة تبقى في النص ويضرب في قناع دائري نص قطره `D0` وبعدين يرجع الأرباع ويعمل IDFT ويقص الناتج لنفس مقاس الصورة الأصلية.
2. **Academic purpose:** Demonstrates 2D Discrete Fourier Transform frequency decomposition, logarithmic magnitude visualization (`log(|F| + 1)`), quadrant centering, ideal frequency-domain smoothing, YCrCb luminance filtering, and sharp-cutoff Gibbs ringing.
   - **الشرح:** يوضح إزاي نحول الصورة لمجال التردد، نعرض الطيف باللوغاريتم، نفصل الترددات العالية (الحواف والضوضاء) عن المنخفضة، ونلاحظ تأثير القطع الحاد `D < D0` في عمل تموجات Ringing عند الحواف.
3. **Python file:** `operations/frequency_domain/ideal_low_pass.py`
4. **Main functions:** `prepare_dft(image, preserve_color=True)`, `apply_ideal_low_pass(context, cutoff_radius)`, `apply(image, cutoff_radius=30, preserve_color=True)`, plus helpers `compute_optimal_dft_shape`, `swap_quadrants`, `compute_magnitude_spectrum`, `build_ideal_low_pass_mask`.
5. **Input:** `np.ndarray` (2D grayscale or 3D BGR/BGRA), non-negative finite `cutoff_radius` (`D0`, default `30`), and `preserve_color` (`True` default).
6. **Output:** `IdealLowPassResult` containing `processed_image` (`uint8`, cropped to `(orig_rows, orig_cols)`), `spectrum_before`, `spectrum_centered`, `low_pass_mask`, `filtered_spectrum`, `color_mode`, and dimensions/radius telemetry.
7. **Formula:**
   - `Magnitude = sqrt(Real² + Imaginary²)`; `DFTSHOW = normalize(log(Magnitude + 1), 0, 1)`
   - `D(u, v) = sqrt((u - M/2)² + (v - N/2)²)`; `H(u, v) = 1 if D(u, v) < D0 else 0`
   - `idft(..., DFT_SCALE | DFT_REAL_OUTPUT)`
8. **Important parameters:** `D0 = 30` (default), dynamically bounded to `[0, max(1, min(m, n) // 2)]`; `preserve_color = True`.
9. **Logical steps:** (1) Validate image -> (2) split `Y` in `YCrCb` (or convert to grayscale if `preserve_color=False`) -> (3) optimal even `(m, n)` via `getOptimalDFTSize` -> (4) normalize `1/255` and zero-pad -> (5) merge `(real, zeros)` -> (6) `cv2.dft` -> (7) log magnitude before shift -> (8) `swap_quadrants` + centered spectrum -> (9) circular mask `D < D0` -> (10) multiply real/imag planes -> (11) inverse `swap_quadrants` -> (12) `cv2.idft(DFT_SCALE | DFT_REAL_OUTPUT)` -> (13) reconstruct `YCrCb -> BGR(A)` (or normalize `[0, 1]` to `uint8`) -> (14) crop `[:orig_rows, :orig_cols]`.
10. **GUI integration:** `IdealLowPassDFTPage` (`PX:GUI:FREQUENCY_DOMAIN:IDEAL_LOWPASS`) in `ui/pages/frequency_domain_pages.py` — provides `Prepare Spectrum`, cached synchronized `d0_slider`/`d0_spin`, and 4 frequency visualizations (`Spectrum Before Shifting`, `Centered Spectrum`, `Ideal Low-Pass Mask`, `Filtered Frequency Spectrum`).
11. **Original C++ source:** `ideal_low_pass_dft.cpp`.

### 26. Median Filter (`PX:SMOOTHING:MEDIAN`) & Order-Statistics Helpers (`PX:SMOOTHING:ORDER_STATISTICS`)
1. **What it does:** Replaces each interior pixel with the median of its sorted neighborhood (`sorted_window`, default `3×3`, borders preserved in Lab 15 Academic Manual mode) or runs full-image `cv2.medianBlur` in Legacy OpenCV mode (`ksize = 7` preset).
   - **الشرح:** فلتر غير خطي بيرتب قيم الجيران (`3×3` افتراضيًا مع الحفاظ على الحدود أو OpenCV `7×7`) وياخد القيمة الوسطى (Median)، فبيمسح نقاط الملح والفلفل ويحافظ على حدة الحواف.
2. **Academic purpose:** Shares `order_statistics.sorted_window(img, r, c, offset)` across Min, Median, and Max filters (`Lab 15`).
3. **Python file:** `operations/smoothing/median_filter.py` (backed by `operations/smoothing/order_statistics.py`)
4. **Main function:** `apply(image, ksize=3, preserve_color=False, mode="academic_manual")`
5. **Input:** `np.ndarray`, odd `ksize >= 3` (`3, 5, 7, 9, 11`).
6. **Output:** `uint8` 2D grayscale (`preserve_color=False`) or 3/4-channel color (`preserve_color=True`).
7. **Formula:** `g(y, x) = sorted_window(img, y, x, offset)[len // 2]`.
8. **Important parameters:** `DEFAULT_KSIZE = 3`, `DEFAULT_MODE = "academic_manual"`, `LEGACY_OPENCV_KSIZE = 7`, `SUPPORTED_KSIZES = (3, 5, 7, 9, 11)`.
9. **Logical steps:** (1) `validate_image` & `validate_ksize` -> (2) Academic Manual border-preserving engine (`apply_order_statistic`) or OpenCV `cv2.medianBlur` branch.
10. **GUI integration:** `MedianFilterPage` (`PX:GUI:SMOOTHING:MEDIAN`) in `ui/pages/smoothing_pages.py`.
11. **Original C++ source:** `Image_Processing_Labs_Results.pdf` (Lab 15) & `02_median_dilation_erosion.cpp`.

### 27–33. Gaussian, Min, Max, Dilation, Erosion, LoG & Threshold Segmentation
- **Gaussian Filter (`PX:SMOOTHING:GAUSSIAN`, `operations/smoothing/gaussian_filter.py`)**: Lab 12 `3×3` kernel `[[1,2,1],[2,4,2],[1,2,1]]` divided by `16` (`GaussianFilterPage`).
- **Min Filter (`PX:SMOOTHING:MIN`, `operations/smoothing/min_filter.py`)**: Lab 15 `sorted_window(...)[0]` (`ksize=3` default, borders preserved) removing bright salt specks (`MinFilterPage`).
- **Max Filter (`PX:SMOOTHING:MAX`, `operations/smoothing/max_filter.py`)**: Lab 15 `sorted_window(...)[-1]` (`ksize=3` default, borders preserved) removing dark pepper specks (`MaxFilterPage`).
- **Morphological Dilation (`PX:MORPHOLOGY:DILATION`, `operations/morphology/dilation.py`)**: Lab 17 `T=128` (Legacy Demo preset `T=50`) + `9×9` ones SE + `cv2.dilate` (`DilationPage`).
- **Morphological Erosion (`PX:MORPHOLOGY:EROSION`, `operations/morphology/erosion.py`)**: Lab 16 `T=128` (Legacy Demo preset `T=50`) + `9×9` ones SE + `cv2.erode` (`ErosionPage`).
- **LoG Edge-Based Segmentation (`PX:SEGMENTATION:LOG`, `operations/segmentation/log_segmentation.py`)**: Lab 18 5×5 kernel (`sum=0, center=16`), Academic `CV_8UC1` + Signed `CV_32F` (`LoGSegmentationPage`).
- **Threshold-Based Segmentation (`PX:SEGMENTATION:THRESHOLD`, `operations/segmentation/threshold_segmentation.py`)**: Lab 18 `gray > T -> 255 else 0` (`T=128` default, `0..255` + Legacy preset `T=100` in `0..200`, `ThresholdSegmentationPage`).

---

## Section C: GUI to Algorithm Execution Flow

```text
User Action (Sidebar / Load / Run / Save)
       |
       v
MainWindow (`ui/main_window.py`, PX:APP:MAIN_WINDOW / PX:GUI:NAVIGATION)
  - Load Image -> core.image_io.load_image() -> ImageState.set_image()
  - Sidebar Click -> MainWindow.navigate_to(tool_id) -> QStackedWidget page
       |
       v
Tool Page (`ui/pages/*_pages.py`, inherits BaseToolPage in `ui/pages/base_tool_page.py`)
       |
       v
Open Tool / Change Image / Tune Parameters (`Auto Run` ON by default; manual `Run Now` when OFF)
  - On navigation: `MainWindow.navigate_to()` calls `on_page_activated()` -> reuses valid cache `(revision, input_mode, tool_id, params)` or triggers `BaseToolPage.run_operation(auto=True)`
  - On parameter change: `schedule_auto_run()` debounces (`60 ms`) when `has_valid_parameters()` is True
  - Manual trigger: Click **"Recalculate"** (Auto Run ON) / **"Run Now"** (Auto Run OFF) or press `F5` -> `BaseToolPage.run_operation()`
  1. Calls self._image_state.get_image() -> immutable copy of original image
  2. Calls subclass execute_operation(src) inside try/except
       |
       v
Subclass Parameter Collection (`execute_operation`)
  - Reads SpinBoxes / ComboBoxes / RadioButtons
  - Updates AcademicPanel.set_parameters(...)
  - Calls operations.<category>.<module>.apply(src, ...)
       |
       v
Algorithm Execution (`operations/.../*.py`)
  - Validates input (validate_image / ensure_grayscale)
  - Runs OpenCV / NumPy math without mutating src
  - Returns result ndarray (or stats dict)
       |
       v
Result Handling & Display (`BaseToolPage.run_operation` + Subclass Widgets)
  - Stores defensive copy in self._result_image
  - Calls self.processed_viewer.set_image(result) -> core.image_io.numpy_to_qimage()
  - Updates HistogramCanvas / KernelMatrixView / Metadata cards if applicable
  - Enables self.save_btn and emits execution time (ms) to status bar
       |
       v
Click "Save Result" (or Ctrl+S) -> BaseToolPage.save_result()
  - Opens QFileDialog with tool's _default_save_name (e.g., "gray_image.jpg")
  - Calls save_result_to_path() -> core.image_io.save_image()
```

### Concrete Trace 1: Grayscale Conversion
1. User clicks **Load Image** (`MainWindow.open_image_dialog` → `core.image_io.load_image` → `ImageState.set_image`).
2. User selects **Grayscale Conversion** (`MainWindow.navigate_to("grayscale_conversion")`).
3. User clicks **Run Operation** → triggers `BaseToolPage.run_operation()` in `ui/pages/base_tool_page.py`.
4. `BaseToolPage.run_operation()` pulls a copy from `ImageState.get_image()` and invokes `GrayscaleConversionPage.execute_operation(src)` (`PX:GUI:BASICS:GRAYSCALE` in `ui/pages/basics_pages.py`).
5. `execute_operation` calls `grayscale_conversion.apply(image)` (`PX:BASICS:GRAYSCALE` in `operations/basics/grayscale_conversion.py`), which calls `ensure_grayscale(image)` (`cv2.COLOR_BGR2GRAY`).
6. Returned 2D `uint8` array is displayed in `self.processed_viewer` (`ImageViewer.set_image` → `numpy_to_qimage`).
7. Clicking **Save Result** opens `QFileDialog` prefilled with `gray_image.jpg` (`DEFAULT_OUTPUT_FILENAME`) and writes via `core.image_io.save_image`.

### Concrete Trace 2: Horizontal Sobel / Combined Edge Detection
1. User navigates to **Horizontal Sobel (Gy)** (`PX:GUI:EDGES:SOBEL_HORIZONTAL`) or **Combined Directional Edges** (`PX:GUI:EDGES:COMBINED`) in `ui/pages/edge_pages.py`.
2. User optionally switches `vis_combo` between `Magnitude |Response|` and `Signed Normalized`, then clicks **Run Operation**.
3. `BaseToolPage.run_operation()` calls `_SingleEdgeBasePage.execute_operation(src)` (or `CombinedEdgesPage.execute_operation(src)`).
4. In `sobel_horizontal.apply(image, visualization=mode)` (`PX:EDGES:SOBEL_HORIZONTAL`): `compute_response` converts to grayscale and calls `cv2.filter2D(gray, cv2.CV_32F, KERNEL)` so negative gradients are preserved; `apply` takes `np.abs` (or raw signed) and normalizes to `0..255` `uint8`.
5. In `combined_edges.apply(image)` (`PX:EDGES:COMBINED`): `compute_combined_response` gathers `np.abs(Gy)`, `np.abs(Gx)`, and `np.abs(GD)` in `CV_32F`, sums them with `1.0` weights via `cv2.addWeighted`, and normalizes to `uint8`.
6. `BaseToolPage` displays the resulting edge map in `self.processed_viewer` and enables **Save Result**.

---

## Section D: Application Architecture Explanation

- **`main.py`** (`PX:APP:ENTRY`): Desktop launcher; creates `QApplication`, applies `build_stylesheet()`, shows `MainWindow`, and starts `app.exec()`.
- **`core/`**: Shared application foundation independent of individual algorithms:
  - `core/validation.py` (`PX:CORE:VALIDATION`): `validate_image` and `ensure_grayscale`.
  - `core/image_io.py` (`PX:CORE:IMAGE_IO`): Unicode-safe `load_image`, `save_image`, and `numpy_to_qimage` (BGR→RGB / Grayscale8).
  - `core/image_state.py` (`PX:CORE:IMAGE_STATE`): Reactive `ImageState` managing non-destructive RGB/Grayscale switching (`set_input_mode`, `load_rgb_sample`, `load_grayscale_sample`) while keeping the original source buffer untouched.
  - `core/capabilities.py` (`PX:CORE:CAPABILITIES`): Registry defining RGB support, Grayscale support, required input, and explicit conversion behavior for all 33 tools.
  - `core/sample_images.py` (`PX:CORE:SAMPLE_IMAGES`): Deterministic RGB (`480×640×3`) and Grayscale (`480×640`) academic test generators.
- **`editor/`**: Independent non-destructive Editor Studio domain (`document.py`, `selection.py`, `basic_edits.py`, `noise.py`, `operation_adapter.py`) reusing all 25 classic `operations/` modules directly with zero code duplication (exposing `24` distinct Classic sidebar ops across `9` Dashboard categories after consolidating `flipping` into `Geometry → Flip`) and maintaining complete document isolation from `core/image_state.py`.
- **`operations/`**: 33 pure OpenCV/NumPy modules grouped into 9 academic packages (`basics/`, `geometry/`, `histogram/`, `intensity/`, `smoothing/`, `edges/`, `frequency_domain/`, `morphology/`, `segmentation/`). Zero Qt/GUI imports.
- **`ui/`**: Desktop presentation layer (`ui/main_window.py` hosting `MainWindow` and `PX:GUI:NAVIGATION`, plus `ui/editor/editor_canvas.py` for interactive zoom/pan/crop/selection).
- **`ui/pages/`**: `dashboard_page.py` (`PX:GUI:DASHBOARD` + `CATEGORIES`), `base_tool_page.py` (`PX:GUI:BASE_TOOL_PAGE`), `editor_page.py` (`PX:GUI:EDITOR_STUDIO`), plus 9 category modules (`basics_pages.py`, `geometry_pages.py`, `histogram_pages.py`, `intensity_pages.py`, `smoothing_pages.py`, `edge_pages.py`, `frequency_domain_pages.py`, `morphology_pages.py`, `segmentation_pages.py`) implementing the 33 dedicated tool pages.
- **`ui/widgets/`**: Reusable UI components (`image_viewer.py`, `input_mode_bar.py`, `comparison_canvas.py`, `academic_panel.py`, `histogram_canvas.py`, `kernel_view.py`, `tool_search.py`, `icons.py`).
- **`ui/styles/`**: `theme.py` (`PX:GUI:STYLING`) holding `PALETTE` and `build_stylesheet()`.
- **`tests/`**: `test_operations.py`, `test_smoothing_filters.py`, `test_gaussian_filter.py`, `test_order_statistics_filters.py`, `test_median_filter.py`, `test_morphological_operations.py`, `test_log_segmentation.py`, `test_threshold_segmentation.py`, `test_histogram_equalization.py`, `test_ideal_low_pass_color.py`, `test_image_viewer_scaling.py`, `test_auto_run.py`, `test_labs_coverage_gaps.py`, `test_editor_studio.py`, `test_rgb_grayscale_matrix.py`, `test_frequency_domain.py`, `test_gui_integration.py`, `test_anpr_unit.py`, `test_anpr_integration.py`, `test_anpr_gui.py`, `test_anpr_navigation_audit.py`, and `test_audit_regressions.py` (22 test modules).
- **`docs/`**: `CONCEPTS_GUIDE.md` (academic theory/formulas) and `CODE_DISCUSSION_INDEX.md` (code navigation, flow, and oral Q&A).

---

## Section E: Academic Discussion Questions (All 33 Operations)

> Note: Dedicated printable Q&A sheet for Frequency Domain DFT Filtering is also in [docs/DOCTOR_QUESTIONS_AND_ANSWERS.md](DOCTOR_QUESTIONS_AND_ANSWERS.md).

### 1. Image Information & Pixel Inspector (`PX:BASICS:IMAGE_INFO` — `operations/basics/image_info.py`)
1. **[Concept] What is the difference between `rows`/`cols` and `width`/`height`?**
   - `rows` equals `height` (`shape[0]`) and `cols` equals `width` (`shape[1]`).
   - **الشرح:** الـ `rows` هي الارتفاع (`height`) والـ `cols` هي العرض (`width`)، ودايمًا في OpenCV/NumPy ترتيب المصفوفة `(rows, cols)`.
2. **[Concept] How are color pixels stored differently from grayscale pixels?**
   - Grayscale stores 1 scalar intensity per pixel (`2D`), whereas OpenCV color images store 3 channels in `B, G, R` order (`3D`).
   - **الشرح:** الـ Grayscale فيها رقم واحد للبكسل، إنما الصورة الملونة في OpenCV بتخزن 3 أرقام بالترتيب `B, G, R`.
3. **[Concept] What does `bit_depth` (8-bit `uint8`) mean?**
   - Each channel uses 8 bits (`0..255` integer levels).
   - **الشرح:** معناه كل قناة بتاخد 8 بت يعني قيم من 0 لـ 255.
4. **[Python] Which function extracts the metadata and how does it read `(row, col)`?**
   - `apply(image, row=0, col=0)` calls `_format_pixel_value(image, row_idx, col_idx)` inside `operations/basics/image_info.py` (`PX:BASICS:IMAGE_INFO`).
   - **الشرح:** دالة `apply` بتتحقق من الحدود وبعدين بتنادي `_format_pixel_value` عشان تقرأ القيمة صح سواء كانت قناة واحدة أو 3 قنوات.
5. **[Python] How were bounds and invalid types handled?**
   - `validate_image(image)` checks ndarray/shape, and `apply` raises `TypeError` for non-integer coords and `ValueError` if out of `[0, rows)` or `[0, cols)`.
   - **الشرح:** بنتأكد إن الإحداثيات أرقام صحيحة وجوه حدود الصورة وإلا بنطلع خطأ واضح.
6. **[Technical] What bug in `main (1).cpp` was corrected in Python?**
   - `main (1).cpp` read a 3-channel image with `src.at<uchar>(0, 0)` (only blue byte); Python returns explicit `{"B", "G", "R"}` channels.
   - **الشرح:** كود C++ كان بيقرأ قناة الأزرق بس، إنما بايثون بيقرأ الـ 3 قنوات B وG وR بوضوح.
7. **[Technical] How is `total_pixels` calculated?**
   - `rows * cols` (spatial pixel locations, independent of channel count).
   - **الشرح:** حاصل ضرب عدد الصفوف في الأعمدة.

### 2. BGR to Grayscale Conversion (`PX:BASICS:GRAYSCALE` — `operations/basics/grayscale_conversion.py`)
1. **[Concept] Why convert a color image to grayscale before processing?**
   - Reduces 3 channels to 1 luminance channel, simplifying intensity, histogram, and edge computations.
   - **الشرح:** بيقلل البيانات من 3 قنوات لقناة واحدة للسطوع، وده بيسرّع ويبسّط خطوات زي الهستوجرام واكتشاف الحواف.
2. **[Concept] Why aren't R, G, and B averaged equally (`(R+G+B)/3`)?**
   - Human vision is most sensitive to green (`0.587`), then red (`0.299`), then blue (`0.114`).
   - **الشرح:** عين الإنسان حساسة للأخضر أكتر بكتير من الأزرق فبنستخدم أوزان الإدراك البصري.
3. **[Concept] What is the output intensity range?**
   - `0` (pure black) to `255` (pure white) in 8-bit `uint8`.
   - **الشرح:** من 0 (أسود) لـ 255 (أبيض).
4. **[Python] Which function executes the conversion in `operations/basics/grayscale_conversion.py`?**
   - `apply(image)` (`PX:BASICS:GRAYSCALE`) calls `ensure_grayscale(image)` (`core/validation.py`), which runs `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)`.
   - **الشرح:** دالة `apply` بتنادي `ensure_grayscale` اللي بتستخدم `cv2.COLOR_BGR2GRAY`.
5. **[Python] What happens if you pass an already-grayscale 2D image?**
   - `ensure_grayscale` returns `image.copy()` instead of crashing in `cv2.cvtColor`.
   - **الشرح:** بترجع نسخة جديدة من الصورة عادي من غير أي Error.
6. **[Technical] What formula does `cv2.COLOR_BGR2GRAY` use?**
   - `Y = 0.299 * R + 0.587 * G + 0.114 * B`.
   - **الشرح:** المعادلة القياسية للسطوع `0.299 R + 0.587 G + 0.114 B`.
7. **[Technical] What default filename is configured for saving the grayscale result?**
   - `DEFAULT_OUTPUT_FILENAME = "gray_image.jpg"`, passed to `BaseToolPage` in `GrayscaleConversionPage` (`PX:GUI:BASICS:GRAYSCALE`).
   - **الشرح:** اسم الحفظ الافتراضي هو `gray_image.jpg` زي ما كان في `main.cpp`.

### 3. Minimum & Maximum Intensity (`PX:BASICS:MIN_MAX_INTENSITY` — `operations/basics/min_max_intensity.py`)
1. **[Concept] What do minimum and maximum intensity tell us about an image?**
   - They measure the darkest and brightest pixel values (dynamic range inside `0..255`).
   - **الشرح:** بيعرفونا أغمق وأفتح درجة إضاءة موجودة في الصورة، يعني المدى الفعلي للتباين.
2. **[Concept] Why must we convert BGR to grayscale before computing min/max?**
   - Intensity is a scalar luminance property; scanning raw BGR mixes B/G/R channels.
   - **الشرح:** الإضاءة بتتقاس على قناة واحدة، فمينفعش نقيسها على الـ 3 قنوات ملخبطين.
3. **[Concept] What does `(min_coords, max_coords)` represent?**
   - The `(row, col)` position of the first darkest and brightest pixel found.
   - **الشرح:** إحداثيات الصف والعمود لأول بكسل فيه أقل وأعلى إضاءة.
4. **[Python] Which NumPy functions find the values and their coordinates?**
   - `np.argmin(gray)` / `np.argmax(gray)` followed by `np.unravel_index(..., gray.shape)` in `operations/basics/min_max_intensity.py` (`PX:BASICS:MIN_MAX_INTENSITY`).
   - **الشرح:** بنجيب مكان العنصر بالـ `argmin` و `argmax` وبعدين بنحوله لصف وعمود بـ `unravel_index`.
5. **[Python] What does `apply(image)` return?**
   - A dictionary with `min_intensity`, `max_intensity`, `min_coords`, `max_coords`, `pixel_at_origin_gray`, and `gray_image`.
   - **الشرح:** بترجع dictionary فيه أقل وأعلى قيمة ومكانهم وقيمة `(0,0)` والصورة الرمادية.
6. **[Technical] Which defect in `main (2).cpp` did this module fix?**
   - `main (2).cpp` converted to `dst` gray but mistakenly looped over `src` (BGR); Python scans the converted `gray` array.
   - **الشرح:** C++ حولت لـ gray في `dst` بس عملت الـ loop على `src` بالغلط، بايثون صلحها وبيدور جوه `gray`.
7. **[Technical] What happens on a constant-intensity image (all pixels equal to `100`)?**
   - Both `min_intensity` and `max_intensity` return `100` at `(0, 0)`.
   - **الشرح:** القيمتين هيبقوا `100` ومكانهم عند `(0, 0)`.

### 4. Translation (`PX:GEOMETRY:TRANSLATION` — `operations/geometry/translation.py`)
1. **[Concept] What is image translation?**
   - Moving every pixel by a fixed horizontal (`tx`) and vertical (`ty`) displacement without changing size or orientation.
   - **الشرح:** تحريك الصورة في الاتجاه الأفقي والرأسي من غير لف أو تغيير حجم.
2. **[Concept] Why are borders black after translating?**
   - Areas shifted into the canvas from outside have no source pixels, so `cv2.warpAffine` zero-pads them (`0`).
   - **الشرح:** المناطق الفاضية اللي اتكشفت بعد التحريك بتتملأ أصفار (لون أسود).
3. **[Concept] What type of geometric transformation is translation?**
   - A rigid 2D affine transformation.
   - **الشرح:** تحويل خطي Affine بيحافظ على المسافات والزوايا.
4. **[Python] How are the matrix and warp executed in `operations/geometry/translation.py`?**
   - `build_translation_matrix(tx, ty)` creates the `2x3` `float32` matrix and `apply()` passes it to `cv2.warpAffine(image, matrix, (cols, rows))` (`PX:GEOMETRY:TRANSLATION`).
   - **الشرح:** دالة `build_translation_matrix` بتعمل المصفوفة `2x3` ودالة `apply` بتنفذ التحريك بـ `cv2.warpAffine`.
5. **[Python] Why must `(cols, rows)` be passed as `(width, height)` to `cv2.warpAffine`?**
   - NumPy shapes are `(rows, cols)`, whereas OpenCV `dsize` expects `(width, height) = (cols, rows)`.
   - **الشرح:** NumPy بيرتب `(صفوف، أعمدة)` لكن OpenCV بياخد المقاس `(عرض، طول)`.
6. **[Technical] What is the exact translation matrix and default parameters?**
   - `[[1, 0, tx], [0, 1, ty]]` with defaults `DEFAULT_TX = 50.0`, `DEFAULT_TY = 50.0`.
   - **الشرح:** المصفوفة `[[1,0,tx],[0,1,ty]]` والقيم الافتراضية `50, 50`.
7. **[Technical] What happens if `tx` is negative?**
   - The image shifts to the left instead of right.
   - **الشرح:** الصورة بتتحرك ناحية الشمال بدل اليمين.

### 5. Rotation (`PX:GEOMETRY:ROTATION` — `operations/geometry/rotation.py`)
1. **[Concept] Why do we rotate around the image center instead of `(0, 0)`?**
   - Rotating around `(0, 0)` swings the image mostly outside the frame; pivoting around `(cols/2, rows/2)` keeps it centered.
   - **الشرح:** الدوران حوالين `(0,0)` هيطلع الصورة بره الكادر، فبنلف حوالين المركز عشان تفضل في النص.
2. **[Concept] What do `alpha` and `beta` represent mathematically?**
   - `alpha = scale * cos(angle)` and `beta = scale * sin(angle)`.
   - **الشرح:** معاملات الدوران المثلثية مضروبة في معامل التكبير `scale`.
3. **[Concept] What happens when `scale != 1.0` during rotation?**
   - The image rotates and scales uniformly around the same center pivot.
   - **الشرح:** الصورة بتلف وتكبر أو تصغر في نفس الوقت حوالين المركز.
4. **[Python] Why didn't we call `cv2.getRotationMatrix2D`?**
   - To preserve `main (3).cpp`'s manual `myGetRotationMatrix2D` implementation in `build_rotation_matrix()` (`operations/geometry/rotation.py`, `PX:GEOMETRY:ROTATION`).
   - **الشرح:** عشان نحافظ على الحساب اليدوي للمصفوفة زي ما اتعمل في `main (3).cpp` بـ `myGetRotationMatrix2D`.
5. **[Python] How are degrees converted before `math.cos` and `math.sin`?**
   - `angle_rad = float(angle_deg) * math.pi / 180.0`.
   - **الشرح:** بنحول الزاوية من درجات لـ radians لأن دوال المثلثات بتشتغل بالراديان.
6. **[Technical] Write the 2x3 matrix rows built in `build_rotation_matrix`.**
   - Row 0: `[alpha, beta, (1 - alpha)*cx - beta*cy]`; Row 1: `[-beta, alpha, beta*cx + (1 - alpha)*cy]`.
   - **الشرح:** الصف الأول للـ X والتاني للـ Y ومعاهم إزاحة تثبيت المركز `(cx, cy)`.
7. **[Technical] What are the default parameters?**
   - `DEFAULT_ANGLE = 45.0` degrees, `DEFAULT_SCALE = 1.0`.
   - **الشرح:** الزاوية الافتراضية `45` درجة والـ scale `1.0`.

### 6. Flipping (`PX:GEOMETRY:FLIPPING` — `operations/geometry/flipping.py`)
1. **[Concept] What is image flipping?**
   - Reflecting pixel coordinates across the horizontal axis, vertical axis, or both.
   - **الشرح:** عكس الصورة أفقيًا أو رأسيًا أو الاتنين مع بعض.
2. **[Concept] Does flipping change image dimensions or pixel intensities?**
   - No; it only permutes pixel positions.
   - **الشرح:** لأ، الحجم والقيم زي ما هي، الأماكن بس هي اللي بتتبدل.
3. **[Concept] What is the difference between `flipCode = 0`, `1`, and `-1`?**
   - `0`: X-axis (top-bottom); `1`: Y-axis (left-right); `-1`: both axes (180° inversion).
   - **الشرح:** `0` بيقلب فوق وتحت، `1` بيقلب يمين وشمال، `-1` بيقلب الاتنين.
4. **[Python] Where is `flip_code` validated and applied?**
   - `apply(image, flip_code=FLIP_X)` in `operations/geometry/flipping.py` (`PX:GEOMETRY:FLIPPING`) checks `flip_code in (0, 1, -1)` and calls `cv2.flip`.
   - **الشرح:** دالة `apply` بتتأكد إن الكود `0` أو `1` أو `-1` وبعدين تنادي `cv2.flip`.
5. **[Python] Why does the validation reject `bool` (`True`/`False`)?**
   - In Python `True == 1` and `False == 0`, so `isinstance(flip_code, bool)` prevents accidental boolean inputs.
   - **الشرح:** لأن في بايثون `True` بتساوي `1` و `False` بتساوي `0`، فبنمنع تمرير boolean بالغلط.
6. **[Technical] What is the default `flip_code`?**
   - `FLIP_X = 0` (X-axis).
   - **الشرح:** الافتراضي هو `0` (حوالين محور X).
7. **[Technical] What happens if invalid `flip_code=2` is passed?**
   - Raises a descriptive `ValueError`.
   - **الشرح:** بيرفع `ValueError` واضح.

### 7. Scaling (`PX:GEOMETRY:SCALING` — `operations/geometry/scaling.py`)
1. **What two modes does this Scaling operation provide?**
   - **Academic Mode** (default, C++ original): crops `[0:rows//2, 0:cols//2]` and resizes by fixed `2.0×`; **Custom Mode**: resizes the full image using independent `scale_x` and `scale_y` in `[0.25, 4.0]`.
   - **الشرح:** وضعين: **Academic Mode** (بيقص الربع العلوي الشمال ويكبّره الضعف `2×`) و **Custom Mode** (بيغيّر حجم الصورة كلها بعوامل X وY من `0.25` لـ `4.0`).
2. **[Concept] How does Nearest Neighbor (`INTER_NEAREST`) interpolation work?**
   - Each destination pixel copies the value of its nearest integer source pixel without averaging neighbors.
   - **الشرح:** بينسخ قيمة أقرب بكسل بدون ما يدمج الجيران، فالصورة بتطلع مربعات واضحة من غير تنعيم.
3. **[Concept] Why does `Maintain Aspect Ratio` sync Scale X and Scale Y in Custom Mode?**
   - Keeping `scale_x == scale_y` prevents geometric stretching or squashing of the image proportions.
   - **الشرح:** عشان الصورة متتمطش أفقيًا أو رأسيًا وتحافظ على أبعادها الأصلية.
4. **[Python] Which functions execute the crop/resize and dimension prediction?**
   - `predict_output_dimensions(...)` validates bounds and computes exact sizes, and `apply(...)` performs either the Academic crop + `cv2.resize(..., fx=2.0, fy=2.0, INTER_NEAREST)` or the Custom full-image `cv2.resize(..., (out_w, out_h), INTER_NEAREST)` (`PX:GEOMETRY:SCALING`).
   - **الشرح:** `predict_output_dimensions` بتحسب المقاسات بدقة و`apply` بتنفذ الـ crop أو التكبير/التصغير حسب الوضع المختار.
5. **[Python] Why must the image be at least `2x2` in Academic Mode?**
   - Otherwise `rows // 2` or `cols // 2` would be `0`, producing an empty crop.
   - **الشرح:** لو أقل من `2x2` نص الطول أو العرض هيبقى صفر وهيطلع صورة فاضية.
6. **[Technical] What are the Custom Mode bounds and default factors?**
   - `MIN_CUSTOM_SCALE = 0.25`, `MAX_CUSTOM_SCALE = 4.0`, `DEFAULT_CUSTOM_SCALE_X = 1.0`, `DEFAULT_CUSTOM_SCALE_Y = 1.0`.
   - **الشرح:** الحدود في الوضع المخصص من `0.25` لحد `4.0` والافتراضي `1.0`.
7. **[Technical] What interpolation flag is used in both modes?**
   - `cv2.INTER_NEAREST`.
   - **الشرح:** `cv2.INTER_NEAREST`.

### 8. Skewing (`PX:GEOMETRY:SKEWING` — `operations/geometry/skewing.py`)
1. **[Concept] What is image skewing (shearing)?**
   - Slanting the image along an axis by shifting one corner relative to the opposite edge.
   - **الشرح:** إمالة الصورة (Shear) عن طريق تحريك ركن بالنسبة للركن المقابل.
2. **[Concept] Why are 3 point pairs sufficient to define an affine transform?**
   - A `2x3` affine matrix has 6 unknowns; 3 `(x, y)` pairs yield 6 linear equations (`3` for `x'`, `3` for `y'`).
   - **الشرح:** المصفوفة `2x3` فيها 6 مجاهيل، و3 نقط بتدينا 6 معادلات تحلهم بالضبط.
3. **[Concept] What happens if the 3 source points are collinear?**
   - The `3x3` matrix `A` becomes singular (`det = 0`) and has no unique affine solution.
   - **الشرح:** المحدد بيكون صفر ومش بنقدر نحل المعادلات.
4. **[Python] How does `build_affine_transform` solve for `M` without `cv2.getAffineTransform`?**
   - Builds `matrix_a = np.column_stack([src, np.ones(3)])`, checks `abs(det) >= 1e-9`, and calls `np.linalg.solve` for `px` and `py` (`operations/geometry/skewing.py`, `PX:GEOMETRY:SKEWING`).
   - **الشرح:** بتبني مصفوفة `3x3` وتحل المعادلتين الخطيتين بـ `np.linalg.solve` زي `myGetAffineTransform`.
5. **[Python] How can the solved `2x3` matrix be inspected in the GUI?**
   - `SkewingPage` (`PX:GUI:GEOMETRY:SKEWING`) calls `skewing.build_affine_transform` and renders the live `2x3` matrix inside `KernelMatrixView`.
   - **الشرح:** واجهة الـ Skewing بتعرض الـ 3 نقط والمصفوفة `2x3` الناتجة قدامك مباشرة.
6. **[Technical] What are the default 3 point pairs?**
   - `src = [(0, 0), (cols-1, 0), (30, rows-1)]` → `dst = [(0, 0), (cols-1, 0), (0, rows-1)]`.
   - **الشرح:** النقطة التالتة بتتحرك من `x = 30` إلى `x = 0` عند أسفل الصورة.
7. **[Technical] What is `DEFAULT_SKEW_OFFSET`?**
   - `30.0` pixels.
   - **الشرح:** `30.0` بكسل.

### 9. Histogram Calculation (`PX:HISTOGRAM:CALCULATION` — `operations/histogram/histogram_calculation.py`)
1. **[Concept] What does an image histogram show?**
   - The frequency (pixel count) of each gray intensity level from `0` to `255`.
   - **الشرح:** رسم يوضح كل درجة لون رمادي من 0 لـ 255 اتكررت كام بكسل في الصورة.
2. **[Concept] What should the sum of all 256 histogram bins equal?**
   - Exactly `rows * cols` (`total_pixels`).
   - **الشرح:** مجموع كل الأعمدة لازم يساوي إجمالي عدد بكسلات الصورة.
3. **[Concept] How do dark, bright, and low-contrast histograms differ visually?**
   - Dark images cluster left (`< 80`), bright images cluster right (`> 175`), and low-contrast images occupy a narrow spike.
   - **الشرح:** الصورة الغامقة بتتركز شمال، الفاتحة يمين، واللي تباينها ضعيف بتبقى متجمعة في حتة ضيقة.
4. **[Python] How does `apply(image)` count frequencies in Python?**
   - Calls `ensure_grayscale(image)` then `np.bincount(gray.ravel(), minlength=256).astype(np.int64)` (`PX:HISTOGRAM:CALCULATION`).
   - **الشرح:** بيحول لـ grayscale وبعدين يعد التكرارات بسرعة عالية بـ `np.bincount`.
5. **[Python] How can individual bin counts be inspected in the GUI?**
   - `HistogramCalculationPage` (`PX:GUI:HISTOGRAM:CALCULATION`) provides `bin_spin` (`0..255`) plus a non-zero frequency `QTableWidget`.
   - **الشرح:** فيه SpinBox تختار منه أي درجة من 0 لـ 255 وجدول بيعرض كل الدرجات الموجودة ونسبتها.
6. **[Technical] Why pass `minlength=256` to `np.bincount`?**
   - Guarantees the output vector always has length `256` even when high intensities (`e.g. > 200`) are absent.
   - **الشرح:** يضمن إن المصفوفة دايمًا طولها 256 حتى لو أعلى الدرجات مش موجودة في الصورة.
7. **[Technical] How is the histogram plotted in Qt?**
   - `HistogramCanvas.plot_single()` (`PX:GUI:HISTOGRAM_CANVAS`) draws Matplotlib bars inside a dark `FigureCanvasQTAgg`.
   - **الشرح:** عن طريق `HistogramCanvas` باستخدام Matplotlib مدمج جوه PySide6.

### 10. Histogram Equalization (`PX:HISTOGRAM:EQUALIZATION` — `operations/histogram/histogram_equalization.py`)
1. **[Concept] What is the goal of Histogram Equalization?**
   - Automatically enhance global contrast by spreading clustered intensities across the full `0..255` range.
   - **الشرح:** تحسين التباين العام عن طريق فرد درجات الإضاءة المتجمعة على المدى كله من 0 لـ 255.
2. **[Concept] What mathematical function drives equalization?**
   - The normalized Cumulative Distribution Function (CDF) of the image histogram.
   - **الشرح:** دالة التوزيع التراكمي (CDF) اللي بتعيد توزيع الدرجات.
3. **[Concept] Why might the equalized histogram have gaps between bars?**
   - Discrete `uint8` intensities cannot be split across bins; dense bins jump to widely spaced output integers.
   - **الشرح:** لأن القيم أرقام صحيحة، فلما بنفرد درجات متجمعة بيحصل مسافات فاضية بين الأعمدة.
4. **[Python] How are Global HE and CLAHE executed in `operations/histogram/histogram_equalization.py`?**
   - `_equalize_channel` dispatches `"classic"` to `cv2.equalizeHist(channel)` (`main (4).cpp`) and `"clahe"` to `cv2.createCLAHE(clipLimit, tileGridSize=(n, n)).apply(channel)` (`PX:HISTOGRAM:EQUALIZATION`).
   - **الشرح:** لو الوضع Classic بنشغل `cv2.equalizeHist` زي كود C++، ولو CLAHE بنشغل `cv2.createCLAHE` بالحد وعدد المربعات المحدد.
5. **[Python] How are color images equalized without hue shifts?**
   - When `preserve_color=True`, `BGR` converts to `YCrCb`, only luminance `Y` is equalized, and unchanged `Cr`/`Cb` channels are merged back before `YCrCb2BGR`.
   - **الشرح:** بنحول الصورة لـ `YCrCb` وبنحسن قناة الإضاءة `Y` بس ونسيب `Cr` و `Cb` زي ما هما عشان الألوان متتحرفش.
6. **[Technical] What does `apply(...)` return and what are the parameter limits?**
   - Validates `clip_limit` in `[0.5, 40.0]` and `tile_grid_size` in `[2, 32]`; returns `gray_image`, `equalized_image`, before/after histograms, `mode`, `color_handling`, and contrast `metrics`.
   - **الشرح:** بتتحقق من الحدود وترجع الصور والـ histograms قبل وبعد ومعاملات التباين.
7. **[Technical] How does `HistogramEqualizationPage` display the comparison?**
   - Preserves the user's true RGB or Grayscale image in `original_viewer`, displays CLAHE/Classic output alongside it, and updates labeled histograms via `HistogramCanvas.plot_comparison()`.
   - **الشرح:** بتحافظ على الصورة الأصلية زي ما هي جنب النتيجة وتحتهم الـ 2 histograms بعناوين دقيقة لكل وضع.

### 11. Image Negative (`PX:INTENSITY:NEGATIVE` — `operations/intensity/negative.py`)
1. **[Concept] What does the Negative transformation do visually?**
   - Reverses brightness: dark regions turn bright and bright regions turn dark.
   - **الشرح:** بيعكس الإضاءة؛ الأسود يبقى أبيض والأبيض يبقى أسود.
2. **[Concept] When is Image Negative useful academically or practically?**
   - Enhances white or gray details embedded inside large dark areas (such as medical X-rays).
   - **الشرح:** مفيد لما يكون فيه تفاصيل فاتحة جوه منطقة مظلمة زي صور الأشعة.
3. **[Concept] Is Image Negative invertible?**
   - Yes: applying `255 - (255 - x)` recovers the exact original grayscale pixel `x`.
   - **الشرح:** أيوه، لو طبقته مرتين بترجع الصورة الأصلية بالضبط.
4. **[Python] How is `Output = 255 - Input` implemented without integer wraparound?**
   - `ensure_grayscale(image)` followed by `(255 - gray.astype(np.int16)).astype(np.uint8)` (`PX:INTENSITY:NEGATIVE`).
   - **الشرح:** بنحول لـ `int16` وقت الطرح عشان مفيش overflow وبعدين نرجع لـ `uint8`.
5. **[Python] Does `negative.py` mutate the original image?**
   - No; `ensure_grayscale` and array subtraction create new arrays.
   - **الشرح:** لأ، الصورة الأصلية بتفضل زي ما هي.
6. **[Technical] What is the exact formula?**
   - `Output = 255 - Input`.
   - **الشرح:** `255 - قيمة البكسل`.
7. **[Technical] What are the outputs for `0`, `100`, and `255`?**
   - `255`, `155`, and `0`.
   - **الشرح:** `255` و `155` و `0`.

### 12. Logarithmic Transformation (`PX:INTENSITY:LOGARITHMIC` — `operations/intensity/logarithmic.py`)
1. **[Concept] What is the effect of `log(Input + 1)` on pixel intensities?**
   - Expands dark pixel differences and compresses bright high-intensity values.
   - **الشرح:** بيوسع فروق الدرجات الغامقة ويضغط الدرجات الفاتحة العالية.
2. **[Concept] Why do we add `1` inside `log(Input + 1)`?**
   - Because `log(0)` is undefined (`-infinity`), while `log(0 + 1) = 0`.
   - **الشرح:** عشان نتجنب `log(0)` اللي قيمتها غير معرفة (`-ما لا نهاية`).
3. **[Concept] Why is min-max normalization required after `log`?**
   - `log(256) ≈ 5.545`, which would look nearly black if displayed directly without scaling to `0..255`.
   - **الشرح:** لأن ناتج اللوغاريتم أقصى قيمة فيه حوالي `5.54`، فلو اتعرض من غير normalization الصورة هتبان سودة.
4. **[Python] Which functions execute the math and scaling in `operations/intensity/logarithmic.py`?**
   - `np.log(gray.astype(np.float32) + 1.0)` followed by `cv2.normalize(..., 0, 255, cv2.NORM_MINMAX)` and `cv2.convertScaleAbs` (`PX:INTENSITY:LOGARITHMIC`).
   - **الشرح:** بنحسب `np.log` في `float32` وبعدين نعمل `cv2.normalize` لـ `0..255`.
5. **[Python] Why convert `gray` to `np.float32` before `np.log`?**
   - Natural logarithms produce fractional floating-point values that cannot be stored in `uint8`.
   - **الشرح:** لأن ناتج اللوغاريتم كسور عشرية مينفعش تتخزن في `uint8`.
6. **[Technical] What is the exact formula?**
   - `Output = normalize(log(Input + 1), 0, 255, NORM_MINMAX)`.
   - **الشرح:** `log(Input + 1)` ثم `NORM_MINMAX` لـ `0..255`.
7. **[Technical] What happens to input `0` and `255` on an image spanning `[0, 255]`?**
   - `0` maps to `0` and `255` maps to `255`, while dark mid-values (like `15`) jump significantly higher (`> 100`).
   - **الشرح:** الصفر يفضل `0` و`255` يفضل `255` لكن الدرجات الغامقة بتفتح جدًا.

### 13. Power Transformation / Gamma (`PX:INTENSITY:POWER` — `operations/intensity/power_gamma.py`)
1. **[Concept] What does raising pixel intensities to `exponent = 1.5` do?**
   - Darkens low and mid-tone intensities while spreading contrast in bright highlights.
   - **الشرح:** الأس `1.5` (أكبر من 1) بيغمق المناطق المتوسطة والغامقة ويوضح الفاتح.
2. **[Concept] Why did we preserve `Input ^ 1.5` instead of normalizing input to `[0, 1]` first?**
   - To match `main (5).cpp`'s exact `pow(src.at<uchar>(i, j), 1.5)` + `NORM_MINMAX` behavior.
   - **الشرح:** عشان نلتزم بالمعادلة الأصلية في `main (5).cpp` بالضبط.
3. **[Concept] How does `exponent < 1` behave compared to `exponent > 1`?**
   - `exponent < 1` brightens dark areas (like log); `exponent > 1` darkens mid-tones.
   - **الشرح:** أقل من 1 بيفتح الغامق، وأكبر من 1 بيغمق المتوسط.
4. **[Python] Why does `power_gamma.py` use `np.float64` before normalizing?**
   - Prevents `float32` overflow when users choose larger exponents (e.g. `4.0` or `5.0`) on `255`.
   - **الشرح:** استخدام `float64` بيمنع الـ overflow لو المستخدم جرّب أس كبير.
5. **[Python] Which parameter check guards invalid inputs?**
   - `if exponent <= 0: raise ValueError(...)` (`PX:INTENSITY:POWER`).
   - **الشرح:** بيتأكد إن الأس أكبر من صفر وإلا يرفع `ValueError`.
6. **[Technical] What is the default exponent?**
   - `DEFAULT_EXPONENT = 1.5`.
   - **الشرح:** القيمة الافتراضية `1.5`.
7. **[Technical] How does the GUI reset the exponent?**
   - `PowerGammaPage.reset_parameters()` (`PX:GUI:INTENSITY:POWER`) sets `self.exp_spin` back to `1.5`.
   - **الشرح:** زرار Reset بيرجع الـ SpinBox لقيمة `1.5`.

### 14. Bit Plane Slicing (`PX:INTENSITY:BIT_PLANE` — `operations/intensity/bit_plane_slicing.py`)
1. **[Concept] How does an 8-bit grayscale image decompose into bit planes?**
   - Every intensity `0..255` is an 8-bit binary number (bits `0..7` with weights `1, 2, 4, 8, 16, 32, 64, 128`).
   - **الشرح:** كل بكسل 8 بت بيتقسم لـ 8 مستويات ثنائية من البت 0 (وزنه 1) للبت 7 (وزنه 128).
2. **[Concept] Which bit plane does `mask = 64` inspect?**
   - Bit 6 (`2^6 = 64`), the second-most significant bit carrying major visual structure.
   - **الشرح:** البت السادس (`2^6 = 64`)، وده شايل جزء كبير من ملامح الصورة.
3. **[Concept] Why is the output purely binary (`0` and `255`)?**
   - Each pixel either has that bit set (`1 -> 255`) or cleared (`0 -> 0`).
   - **الشرح:** لأن البت يا إما موجود (`255`) يا مش موجود (`0`).
4. **[Python] Which bitwise operation isolates the bit plane?**
   - `np.where((gray & mask_int) != 0, 255, 0).astype(np.uint8)` (`PX:INTENSITY:BIT_PLANE`).
   - **الشرح:** بنعمل bitwise AND بالرمز `&` مع الـ mask.
5. **[Python] What validation protects `mask`?**
   - Rejects `bool`/non-int with `TypeError` and enforces `1 <= mask_int <= 255` with `ValueError`.
   - **الشرح:** بنتأكد إن الـ mask رقم صحيح بين 1 و255 ومش boolean.
6. **[Technical] What is `DEFAULT_MASK` and `VALID_MASKS`?**
   - `DEFAULT_MASK = 64`; `VALID_MASKS = (1, 2, 4, 8, 16, 32, 64, 128)`.
   - **الشرح:** الافتراضي `64` والقيم المتاحة في الواجهة هي قوى الـ 2 من 1 لـ 128.
7. **[Technical] What output does pixel value `63` vs `64` produce with `mask = 64`?**
   - `63` (`00111111₂`) -> `0`; `64` (`01000000₂`) -> `255`.
   - **الشرح:** `63` تطلع `0` و `64` تطلع `255`.

### 15. Gray Level Slicing (`PX:INTENSITY:GRAY_LEVEL` — `operations/intensity/gray_level_slicing.py`)
1. **[Concept] What is Gray Level Slicing with background preservation or suppression?**
   - Highlights a specific intensity band `(A, B)` to `255` while leaving all other intensities unchanged (**Preserve**) or setting them to constant `C` (**Suppress**).
   - **الشرح:** بيبرز مدى إضاءة معين باللون الأبيض `255` ويسيب باقي الصورة على أصلها (`Preserve`) أو يضبط الخلفية لقيمة ثابتة (`Suppress`).
2. **[Concept] Why are the boundaries `100` (`A`) and `200` (`B`) strict (`>` and `<`)?**
   - Matches Lab 11 (`100 < r < 200`): pixels equal to `100` or `200` remain outside the highlighted band.
   - **الشرح:** التزامًا بالمعمل 11، القيم `100` و`200` نفسها مش بتتغير، اللي جوه الفتحة بس (`101..199`) هو اللي بيبقى `255`.
3. **[Concept] How does Preserve mode differ from Suppress mode / binary thresholding?**
   - Preserve mode retains original background intensities (`else Input`), whereas Suppress mode sets outside pixels to constant `C` (`else C`, default `0`).
   - **الشرح:** وضع `Preserve` بيسيب الخلفية بقيمتها الأصلية، بينما `Suppress` بيضبطها لقيمة `C` ثابتة (افتراضيًا `0`).
4. **[Python] How is the slicing mask built in `operations/intensity/gray_level_slicing.py`?**
   - `mask = (gray > low) & (gray < high)` followed by `np.where(mask, 255, int(outside_value))` (`mode="suppress"`) or `np.where(mask, 255, gray)` (`mode="preserve"`).
   - **الشرح:** بنعمل mask بالشرط الصارم وبعدين `np.where` ترجع `255` أو القيمة الأصلية أو `C`.
5. **[Python] What happens if `lower >= upper`?**
   - Raises `ValueError("Thresholds must satisfy 0 <= lower < upper <= 255...")`, caught cleanly by `BaseToolPage.run_operation()`.
   - **الشرح:** بيرفع `ValueError` والواجهة بتعرض رسالة تنبيه واضحة من غير ما تقفل.
6. **[Technical] What are the default boundaries?**
   - Lab 11 default: `DEFAULT_LOWER = 100`, `DEFAULT_UPPER = 200`, `DEFAULT_MODE = "preserve"`, `DEFAULT_OUTSIDE_VALUE = 0` (plus Legacy preset `130–200`).
   - **الشرح:** الحدود الافتراضية للمعمل 11 هي `100` و `200` مع زر Preset للنسخة السابقة `130–200`.
7. **[Technical] What happens to pixels `100`, `101`, `199`, `200` with Lab 11 defaults?**
   - Preserve: `100 -> 100`, `101 -> 255`, `199 -> 255`, `200 -> 200`. Suppress (`C=0`): `100 -> 0`, `101 -> 255`, `199 -> 255`, `200 -> 0`.
   - **الشرح:** الحدود `100` و`200` بتعتبر بره المدى، والقيم `101..199` بتتحول لـ `255`.

### 16. Traditional Filter (`PX:SMOOTHING:TRADITIONAL` — `operations/smoothing/traditional_filter.py`)
1. **[Concept] How does a smoothing (low-pass) spatial filter reduce noise?**
   - Replaces each pixel with a weighted average of its neighborhood, attenuating rapid pixel-to-pixel fluctuations.
   - **الشرح:** بيستبدل كل بكسل بمتوسط جيرانه فيقلل التغيرات السريعة والضوضاء.
2. **[Concept] Why is the kernel divided by `9`?**
   - Dividing by the sum of all `9` weights preserves overall image brightness (DC gain = `1`).
   - **الشرح:** القسمة على مجموع الأوزان (9) بتحافظ على سطوع الصورة الأصلي من غير ما تنور أو تغمق.
3. **[Concept] What is the trade-off of uniform `3x3` smoothing?**
   - Reduces noise but slightly blurs sharp edges equally in all directions.
   - **الشرح:** بيقلل الضوضاء لكنه بيدغمش الحواف الحادة شوية.
4. **[Python] Which OpenCV function applies the kernel?**
   - `cv2.filter2D(image, -1, KERNEL)` (`PX:SMOOTHING:TRADITIONAL`), where `KERNEL = RAW_KERNEL / 9.0`.
   - **الشرح:** دالة `cv2.filter2D` بتطبق المصفوفة بعد القسمة على `9`.
5. **[Python] What does `-1` mean as the second argument (`ddepth`) to `cv2.filter2D`?**
   - Output has the same data type (`uint8`) as the input image, which is safe here because all kernel weights are positive.
   - **الشرح:** معناه إن الناتج ياخد نفس نوع بيانات المدخل (`uint8`) وده آمن هنا لأن كل الأوزان موجبة.
6. **[Technical] State the exact kernel and divisor.**
   - `3x3` all `1`s, `DIVISOR = 9`.
   - **الشرح:** مصفوفة `3x3` كلها وحايد ومقسومة على `9`.
7. **[Technical] What happens on a constant image where every pixel is `77`?**
   - Every output pixel remains `77` because `(9 * 77) / 9 = 77`.
   - **الشرح:** بتفضل `77` زي ما هي.

### 17. Pyramidal Filter (`PX:SMOOTHING:PYRAMIDAL` — `operations/smoothing/pyramidal_filter.py`)
1. **[Concept] Why are center weights larger than outer weights in a Pyramidal filter?**
   - Pixels closer to the center correlate more strongly with the target pixel, reducing blurring/ringing compared to a flat average.
   - **الشرح:** لأن البكسلات القريبة من المركز أهم وأقرب للبكسل الأصلي من الأطراف.
2. **[Concept] Why is the kernel size `5x5` instead of `3x3`?**
   - Covers a wider spatial neighborhood for stronger smoothing with gradual weight decay (`1..9`).
   - **الشرح:** نافذة `5x5` بتغطي مساحة أكبر فالتنعيم بيبقى أنعم وتدريجي.
3. **[Concept] How do we verify the divisor `81`?**
   - Sum of all 25 entries in `RAW_KERNEL` equals `81` (`1+2+3+2+1 = 9`, weighted `[1,2,3,2,1]` sum `9 * 9 = 81`).
   - **الشرح:** مجموع كل الـ 25 رقم في المصفوفة بيساوي `81`.
4. **[Python] Where are `RAW_KERNEL`, `DIVISOR`, and `KERNEL` defined?**
   - At module level in `operations/smoothing/pyramidal_filter.py` (`PX:SMOOTHING:PYRAMIDAL`), and displayed in `PyramidalFilterPage` (`PX:GUI:SMOOTHING:PYRAMIDAL`).
   - **الشرح:** متعرفين في أول الملف وبيتعرضوا في الواجهة جوه `KernelMatrixView` مع شارة `÷ 81`.
5. **[Python] Does `apply(image)` support both BGR and grayscale images?**
   - Yes: `cv2.filter2D` filters each channel independently when given a 3-channel BGR image.
   - **الشرح:** أيوه، `cv2.filter2D` بتشتغل على الرمادي والملون بنفس الكفاءة.
6. **[Technical] What is the center weight vs corner weight?**
   - Center is `9 / 81`, corners are `1 / 81`.
   - **الشرح:** المركز وزنه `9/81` والأركان `1/81`.
7. **[Technical] What does `DIVISOR` equal?**
   - `81`.
   - **الشرح:** `81`.

### 18. Circular Filter (`PX:SMOOTHING:CIRCULAR` — `operations/smoothing/circular_filter.py`)
1. **[Concept] Why are the 4 corners of the `5x5` matrix set to `0`?**
   - Eliminating the 4 corner pixels turns the square mask into a discrete circular disk neighborhood.
   - **الشرح:** تصفير الـ 4 أركان بيحول المربع لشكل دائري متساوي البعد تقريبًا عن المركز.
2. **[Concept] Why is the divisor `21` instead of `25`?**
   - Only `25 - 4 = 21` pixels have weight `1`; dividing by `25` would darken the image.
   - **الشرح:** لأن فيه 21 خانة بس قيمتها `1` والباقي أصفار، فلو قسمنا على 25 الصورة هتغمق.
3. **[Concept] How does Circular compare to Traditional `3x3`?**
   - Larger `5x5` disk averages over 21 neighbors instead of 9, giving stronger smoothing.
   - **الشرح:** بينعم أقوى لأنه بياخد متوسط 21 بكسل بدل 9.
4. **[Python] How is the Circular kernel applied in `operations/smoothing/circular_filter.py`?**
   - `validate_image(image)` followed by `cv2.filter2D(image, -1, KERNEL)` (`PX:SMOOTHING:CIRCULAR`).
   - **الشرح:** بيتحقق من الصورة وبعدين يطبق `cv2.filter2D` بـ `KERNEL` مقسوم على `21`.
5. **[Python] How does the GUI show the circular pattern?**
   - `CircularFilterPage` (`PX:GUI:SMOOTHING:CIRCULAR`) passes `RAW_KERNEL` and `DIVISOR=21` to `KernelMatrixView`.
   - **الشرح:** الواجهة بتعرض المصفوفة `5x5` بالأصفار في الأركان مع `÷ 21`.
6. **[Technical] Count the non-zero entries in `RAW_KERNEL`.**
   - `21` entries equal to `1`, `4` corner entries equal to `0`.
   - **الشرح:** `21` خانة بـ `1` و`4` أركان بـ `0`.
7. **[Technical] What is `DIVISOR`?**
   - `21`.
   - **الشرح:** `21`.

### 19. Cone Filter (`PX:SMOOTHING:CONE` — `operations/smoothing/cone_filter.py`)
1. **[Concept] Why is this filter called a Cone filter?**
   - Weights form a radial cone peaking at `5` in the center, `2` in the inner ring, `1` on axial tips, and `0` in outer corners.
   - **الشرح:** لأن توزيع الأوزان عامل شكل مخروط قمته `5` في النص وبتقل لـ `2` وبعدين `1` وصفر في الأركان.
2. **[Concept] How does it differ from the Circular filter?**
   - Circular weights all 21 active pixels equally (`1`), while Cone gives higher importance to the center (`5`).
   - **الشرح:** الـ Circular بيدي وزن متساوي للكل، أما الـ Cone بيركز الوزن الأكبر في المركز (`5`).
3. **[Concept] Why is the divisor `25`?**
   - Sum of `5 + 8*2 + 4*1 = 5 + 16 + 4 = 25`.
   - **الشرح:** مجموع كل أوزان المصفوفة هو `25`.
4. **[Python] How is `KERNEL` constructed in `operations/smoothing/cone_filter.py`?**
   - `KERNEL = RAW_KERNEL / float(DIVISOR)` with `DIVISOR = 25` (`PX:SMOOTHING:CONE`).
   - **الشرح:** `RAW_KERNEL` مقسومة على `25.0`.
5. **[Python] Does `apply` modify the input array?**
   - No; `cv2.filter2D` returns a newly allocated output array.
   - **الشرح:** لأ، بيرجع مصفوفة جديدة تمامًا.
6. **[Technical] What is the center weight of the Cone kernel?**
   - `5 / 25 = 0.2`.
   - **الشرح:** `5 / 25`.
7. **[Technical] How many zeros appear in the `5x5` Cone kernel?**
   - `12` zeros (3 in each corner quadrant).
   - **الشرح:** `12` صفر.

### 20. Laplacian Edge Detection (`PX:EDGES:LAPLACIAN` — `operations/edges/laplacian.py`)
1. **[Concept] What mathematical quantity does the Laplacian measure?**
   - The second spatial derivative ($\nabla^2 f$), detecting rapid intensity changes in all directions at once.
   - **الشرح:** المشتقة التانية للإضاءة، وبتكشف التغيرات السريعة (الحواف) في كل الاتجاهات مرة واحدة.
2. **[Concept] Why do the kernel entries sum to `0` (`8*1 - 8 = 0`)?**
   - Ensures constant/flat intensity regions produce zero edge response (`0`).
   - **الشرح:** عشان المناطق الثابتة اللي مفيهاش حواف يطلع ناتجها صفر.
3. **[Concept] Why must edge convolution use signed floating-point (`cv2.CV_32F`)?**
   - Second derivatives produce both positive and negative values; `uint8` (`-1`) would clamp negative responses to `0` and lose half the edge info.
   - **الشرح:** عشان المشتقة فيها قيم سالبة وموجبة، ولو استخدمنا `uint8` السالب هيتصفر ويضيع نص الحواف.
4. **[Python] What do `compute_response` and `apply` do in `operations/edges/laplacian.py`?**
   - `compute_response` converts to grayscale and runs `cv2.filter2D(gray, cv2.CV_32F, KERNEL)`; `apply` converts `"magnitude"` (`abs`) or `"signed"` to `0..255` `uint8` (`PX:EDGES:LAPLACIAN`).
   - **الشرح:** `compute_response` بتحسب الناتج بـ `CV_32F` و`apply` بتطبع النتيجة للعرض بين 0 و255.
5. **[Python] How does `_response_to_uint8` handle a completely flat image?**
   - Checks `np.max(target) - np.min(target) == 0.0` and returns `np.zeros(..., dtype=np.uint8)`.
   - **الشرح:** لو الصورة لون واحد ومفيش أي حواف بترجع أصفار بأمان من غير قسمة على صفر.
6. **[Technical] Write the exact 3x3 Laplacian kernel.**
   - `[[1, 1, 1], [1, -8, 1], [1, 1, 1]]`.
   - **الشرح:** `1` في الـ 8 جيران و `-8` في المركز.
7. **[Technical] What visualization modes does the GUI offer?**
   - `"magnitude"` (`|R|`, default) and `"signed"` (min-max normalized raw response) via `vis_combo` in `LaplacianPage` (`PX:GUI:EDGES:LAPLACIAN`).
   - **الشرح:** وضع القيمة المطلقة `|R|` (الافتراضي) أو الوضع الموقّع `Signed`.

### 21. Horizontal Sobel `Gy` (`PX:EDGES:SOBEL_HORIZONTAL` — `operations/edges/sobel_horizontal.py`)
1. **[Concept] Why does `Gy` detect *horizontal* edges when it differentiates vertically?**
   - A horizontal edge separates a bright/dark top region from a different bottom region, creating a strong vertical gradient (`row3 - row1`).
   - **الشرح:** الخط الأفقي الفارق فيه بيكون بين فوق وتحت (رأسيًا)، عشان كده المشتقة الرأسية `Gy` هي اللي بتلقطه.
2. **[Concept] Why are center column weights doubled (`-2` and `+2`)?**
   - Smooths horizontally (`[1, 2, 1]`) while differentiating vertically (`[-1, 0, 1]`), making Sobel more noise-resistant than simple differences.
   - **الشرح:** بيعمل تنعيم بسيط أفقيًا (`1,2,1`) مع تفاضل رأسي فيقلل حساسية الضوضاء.
3. **[Concept] Why can `Gy` be negative?**
   - Bright-top to dark-bottom transitions give negative responses, while dark-top to bright-bottom give positive responses.
   - **الشرح:** الانتقال من فاتح لغامق بيدي سالب، والعكس بيدي موجب.
4. **[Python] How did Python fix `main (7).cpp` for `Gy`?**
   - `main (7).cpp` used `ddepth = -1` (dropping negative edges); `sobel_horizontal.compute_response` uses `cv2.CV_32F` (`PX:EDGES:SOBEL_HORIZONTAL`).
   - **الشرح:** C++ استخدمت `-1` فضيعت الحواف السالبة، هنا استخدمنا `cv2.CV_32F` فحفظنا كل الحواف.
5. **[Python] What happens when `"magnitude"` mode is selected?**
   - `target = np.abs(response)` makes both bright-to-dark and dark-to-bright horizontal edges appear bright (`255`).
   - **الشرح:** بياخد القيمة المطلقة فكل الحواف الأفقية تظهر واضحة منورة.
6. **[Technical] State the exact `Gy` kernel.**
   - `[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]`.
   - **الشرح:** الصف اللي فوق سالب `(-1,-2,-1)` والوسط أصفار واللي تحت موجب `(1,2,1)`.
7. **[Technical] What is the kernel's sum of weights?**
   - `0` (so flat regions yield `0`).
   - **الشرح:** مجموع الأوزان صفر.

### 22. Vertical Sobel `Gx` (`PX:EDGES:SOBEL_VERTICAL` — `operations/edges/sobel_vertical.py`)
1. **[Concept] Why does `Gx` detect *vertical* edges?**
   - Measures horizontal change (`right column - left column`), which peaks across vertical boundaries.
   - **الشرح:** بيقيس الفرق بين اليمين والشمال، وده بيظهر عند الحواف الرأسية.
2. **[Concept] How is `Gx` related to `Gy`?**
   - `Gx` is the transpose of `Gy`: `[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`.
   - **الشرح:** هي نفسها مصفوفة `Gy` بس مدورة (Transpose).
3. **[Concept] What happens on a purely horizontal stripe pattern?**
   - `Gx` produces `0` because left and right neighbors have identical intensities.
   - **الشرح:** ناتجها بيكون صفر لأن مفيش تغير أفقي.
4. **[Python] Which function returns the raw signed `float32` response?**
   - `compute_response(image)` in `operations/edges/sobel_vertical.py` (`PX:EDGES:SOBEL_VERTICAL`).
   - **الشرح:** دالة `compute_response` هي اللي بترجع المصفوفة الـ `float32` الموقّعة.
5. **[Python] How does `SobelVerticalPage` connect to `sobel_vertical.py`?**
   - `_SingleEdgeBasePage.execute_operation` (`PX:GUI:EDGES:SOBEL_VERTICAL`) calls `sobel_vertical.apply(image, visualization=mode)`.
   - **الشرح:** صفحة `SobelVerticalPage` بتنادي `sobel_vertical.apply`.
6. **[Technical] State the exact `Gx` kernel.**
   - `[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`.
   - **الشرح:** العمود الشمال سالب `(-1,-2,-1)` والوسط صفر واليمين موجب `(1,2,1)`.
7. **[Technical] Which `ddepth` is passed to `cv2.filter2D`?**
   - `cv2.CV_32F`.
   - **الشرح:** `cv2.CV_32F`.

### 23. Diagonal Edge Detection `GD` (`PX:EDGES:DIAGONAL` — `operations/edges/diagonal_edge.py`)
1. **[Concept] What edges does the `GD` kernel target?**
   - Diagonal intensity transitions running across the top-left / bottom-right gradient axis.
   - **الشرح:** الحواف المائلة بين الركن العلوي الشمال والركن السفلي اليمين.
2. **[Concept] Why are the anti-diagonal entries `[0, 1, 0]` / `1, 0, -1` symmetric around `0`?**
   - Separates the positive upper-left triangle (`2, 1, 1`) from the negative lower-right triangle (`-1, -1, -2`) with sum `0`.
   - **الشرح:** المثلث العلوي الشمال موجب والسفلي اليمين سالب والقطر العكسي صفر ومجموعهم صفر.
3. **[Concept] Why is `CV_32F` critical here as well?**
   - Preserves both positive and negative diagonal transitions before min-max normalization.
   - **الشرح:** عشان يحفظ الانتقالات الموجبة والسالبة قبل التطبيع للعرض.
4. **[Python] Which function computes the diagonal gradient?**
   - `compute_response(image)` and `apply(image, visualization="magnitude")` in `operations/edges/diagonal_edge.py` (`PX:EDGES:DIAGONAL`).
   - **الشرح:** `compute_response` و `apply` في `diagonal_edge.py`.
5. **[Python] How does the GUI display the `GD` kernel?**
   - `DiagonalEdgePage` (`PX:GUI:EDGES:DIAGONAL`) passes `diagonal_edge.KERNEL` to `KernelMatrixView`.
   - **الشرح:** بتعرض المصفوفة `3x3` في `KernelMatrixView`.
6. **[Technical] State the exact `GD` kernel.**
   - `[[2, 1, 0], [1, 0, -1], [0, -1, -2]]`.
   - **الشرح:** `[[2, 1, 0], [1, 0, -1], [0, -1, -2]]`.
7. **[Technical] What happens on a flat image?**
   - Returns an all-zero `uint8` array without errors.
   - **الشرح:** بترجع صورة أصفار بدون أي أخطاء.

### 24. Combined Directional Edges (`PX:EDGES:COMBINED` — `operations/edges/combined_edges.py`)
1. **[Concept] Why combine `Gy`, `Gx`, and `GD` together?**
   - Each single directional filter misses edges parallel to its axis; combining all three captures horizontal, vertical, and diagonal edges simultaneously.
   - **الشرح:** كل فلتر لوحده بيفوت اتجاه معين، فلما نجمعهم بنلقط كل الحواف مع بعض.
2. **[Concept] Why must we take `np.abs(...)` of each directional response *before* adding them?**
   - Without absolute values, a positive response in `Gx` and a negative response in `Gy` at the same corner could cancel each other out.
   - **الشرح:** عشان القيم السالبة والموجبة متلغيش بعضها عند الأركان، بناخد القيمة المطلقة الأول.
3. **[Concept] What does equal-weight combination mean?**
   - Every directional magnitude (`|Gy|`, `|Gx|`, `|GD|`) receives weight `1.0` (`1:1:1`).
   - **الشرح:** كل اتجاه بياخد نفس الوزن `1.0` من غير تفضيل لاتجاه على التاني.
4. **[Python] How does `combined_edges.py` reuse the three directional modules?**
   - Imports `sobel_horizontal`, `sobel_vertical`, and `diagonal_edge` and calls their `compute_response(image)` functions (`PX:EDGES:COMBINED`).
   - **الشرح:** بتستورد الـ 3 ملفات وتنادي `compute_response` من كل واحد بدل تكرار الـ kernels.
5. **[Python] How are the three responses summed?**
   - `hv_combined = cv2.addWeighted(gy, 1.0, gx, 1.0, 0.0)` then `cv2.addWeighted(hv_combined, 1.0, gd, 1.0, 0.0)` inside `compute_combined_response`.
   - **الشرح:** باستخدام `cv2.addWeighted` بأوزان `1.0` زي `main (7).cpp`.
6. **[Technical] What normalization is applied before returning?**
   - `cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)`.
   - **الشرح:** تطبيع `NORM_MINMAX` من `0` لـ `255` وتحويل لـ `uint8`.
7. **[Technical] How does `CombinedEdgesPage` show the math in the GUI?**
   - Displays all three `3x3` kernels (`Gy (w=1)`, `Gx (w=1)`, `GD (w=1)`) (`PX:GUI:EDGES:COMBINED`).
   - **الشرح:** الواجهة بتعرض الـ 3 مصفوفات مع وزن كل واحدة `(w=1)`.

### 25. Ideal Circular Low-Pass Filter (DFT) (`PX:FREQUENCY_DOMAIN:IDEAL_LOWPASS` — `operations/frequency_domain/ideal_low_pass.py`)
1. **[Concept] What does the 2D DFT represent for a grayscale image?**
   - It decomposes spatial pixel intensities into frequency components measuring horizontal and vertical sinusoidal variations (slow shading near DC, sharp edges and noise at high frequencies).
   - **الشرح:** بيحول الصورة من قيم بكسلات مكانية إلى ترددات، فالتدرجات الهادئة تتركز عند الترددات المنخفضة، والحواف والضوضاء تتركز عند الترددات العالية.
2. **[Concept] How does `D0` control the Ideal Circular Low-Pass output and why can ringing appear?**
   - Only frequencies with distance `D(u, v) < D0` are kept; smaller `D0` blurs strongly while larger `D0` preserves sharper edges. Because the binary step cutoff is abrupt, Gibbs ringing waves appear near sharp edges.
   - **الشرح:** كل ما `D0` يصغر بنشيل ترددات أكتر فالصورة تنعم أكتر، وكل ما يكبر بتحتفظ بالتفاصيل؛ ولأن القناع بيقطع الترددات فجأة بين `1` و`0` ممكن يظهر تموج Ringing حوالين الحواف الحادة.
3. **[Concept] Why is `log(Magnitude + 1)` used when displaying the DFT spectrum?**
   - The DC component is orders of magnitude larger than high-frequency values, so linear scaling hides almost everything except the center dot; adding `1` avoids `log(0)` and compresses the dynamic range.
   - **الشرح:** قيمة الـ DC كبيرة جدًا مقارنة بباقي الترددات فلو عرضناها مباشرة باقي الطيف هيبان أسود؛ اللوغاريتم بيضغط الفرق و`+ 1` تمنع `log(0)`.
4. **[Python] Why are `prepare_dft(image)` and `apply_ideal_low_pass(context, cutoff_radius)` separated?**
   - Matching the C++ pre-trackbar loop, `prepare_dft` computes the forward DFT once and caches immutable shifted real/imaginary planes inside `DFTContext`, so dragging `D0` in `IdealLowPassDFTPage` only runs fast mask multiplication and IDFT.
   - **الشرح:** عشان منعيدش حساب الـ forward DFT مع كل حركة للـ slider؛ `prepare_dft` بتحسبه مرة واحدة وتخزنه في `DFTContext`، وبعدها `apply_ideal_low_pass` بتغير القناع وتنفذ الـ IDFT بس.
5. **[Python] How does `IdealLowPassDFTPage` prevent slider updates from recomputing the forward DFT or mutating cached spectra?**
   - `_on_spin_changed` and the debounced `_on_slider_changed` call `_apply_from_cache()` (`apply_ideal_low_pass`), while `prepare_dft` sets `write=False` on `shifted_real`, `shifted_imag`, and `complex_unshifted`, and invalidates `_dft_context` in `on_image_changed` (`PX:GUI:FREQUENCY_DOMAIN:IDEAL_LOWPASS`).
   - **الشرح:** حركة الـ slider بتنادي `_apply_from_cache()` اللي بتستخدم القيم المخزنة من غير استدعاء `prepare_dft`، والمصفوفات متأمنة للقراءة فقط `write=False` وبتتمسح تلقائيًا لما تحمل صورة جديدة.
6. **[Technical] Why must padded DFT dimensions `(m, n)` be even before calling `swap_quadrants`?**
   - `getOptimalDFTSize` can return odd values on some sizes, so `compute_optimal_dft_shape` increments odd `m` or `n` by `1` so splitting into four equal `(m//2 × n//2)` quadrants (`Q0↔Q3`, `Q1↔Q2`) is exact and reversible.
   - **الشرح:** دالة تبديل الأرباع بتقسم الصورة أربع تربع متساوية `(m/2 × n/2)`، فلو الأبعاد فردية القسمة مش هتظبط؛ عشان كده بنزود `1` لو فردي عشان التبديل والرجوع يبقوا متماثلين 100%.
7. **[Technical] Why does `apply_ideal_low_pass` crop the IDFT output back to `(original_rows, original_cols)`?**
   - Forward DFT internally zero-pads the image to optimal even `(m, n)`; after inverse DFT (`cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT`) and `[0, 1]` normalization, PixelLab crops `[:original_rows, :original_cols]` so output aligns directly with the input image dimensions.
   - **الشرح:** لأننا زودنا أصفار للـ padding في البداية فنتيجة الـ IDFT بتكون بالمقاس المكبر `(m, n)`، فبنقص الجزء الزيادة في الآخر عشان ترجع الصورة بنفس مقاسها الأصلي.

### 26–33. Median, Gaussian, Min/Max Filters, Dilation/Erosion, LoG & Threshold Segmentation
> Complete oral-defense Q&As (Questions #16–#20) covering `PX:SMOOTHING:MEDIAN`, `PX:SMOOTHING:GAUSSIAN`, `PX:SMOOTHING:MIN`, `PX:SMOOTHING:MAX`, `PX:MORPHOLOGY:DILATION`, `PX:MORPHOLOGY:EROSION`, `PX:SEGMENTATION:LOG`, and `PX:SEGMENTATION:THRESHOLD` are published in [docs/DOCTOR_QUESTIONS_AND_ANSWERS.md](DOCTOR_QUESTIONS_AND_ANSWERS.md).

---

## Section F: Common Professor Questions & Quick Discussion Lookup

| Professor Question | Search Keyword | Exact Search Tag | Python File | Function / Symbol | What to Explain Orally |
|---|---|---|---|---|---|
| 1. Show me where this algorithm is implemented. | `<OP_NAME>` | `PX:<CAT>:<OP>` (see Section A) | `operations/<cat>/<mod>.py` | `apply(image, ...)` | Explain each numbered `# STEP` block inside `apply()`. |
| 2. Explain this function. | `def apply` | `PX:<CAT>:<OP>` | `operations/<cat>/<mod>.py` | `apply` | State expected input, validation (`validate_image` / `ensure_grayscale`), math/OpenCV call, and immutable return. |
| 3. What does this variable represent? | `DEFAULT_` / `KERNEL` / `DIVISOR` | Inside `operations/<cat>/<mod>.py` | `operations/...` | e.g. `DEFAULT_EXPONENT`, `DIVISOR`, `KERNEL` | Point to the module-level constant matching the original C++ default or kernel divisor. |
| 4. Why did you use this OpenCV function? | `cv2.` | `PX:GEOMETRY:` / `PX:HISTOGRAM:` / `PX:SMOOTHING:` / `PX:EDGES:` | `operations/...` | `cv2.warpAffine`, `cv2.equalizeHist`, `cv2.filter2D`, `cv2.flip`, `cv2.resize` | Explain that OpenCV handles optimized spatial warping/convolution/CDF mapping while PixelLab explicitly supplies custom matrices/kernels. |
| 5. Where is the filter kernel? | `RAW_KERNEL` or `KERNEL` | `PX:SMOOTHING:` or `PX:EDGES:` | `operations/smoothing/*.py`, `operations/edges/*.py` | `RAW_KERNEL`, `DIVISOR`, `KERNEL` | Point to the literal 2D NumPy matrix and explain `RAW_KERNEL / DIVISOR` (smoothing) or `CV_32F` (edges). |
| 6. How is this matrix calculated? | `build_rotation_matrix` / `build_affine_transform` | `PX:GEOMETRY:ROTATION`, `PX:GEOMETRY:SKEWING` | `operations/geometry/rotation.py`, `skewing.py` | `build_rotation_matrix()`, `build_affine_transform()` | Show manual trigonometry (`alpha`, `beta`) for Rotation and `np.linalg.solve` on 3 points for Skewing. |
| 7. What does this parameter control? | `DEFAULT_` | `PX:GUI:<CAT>:<OP>` | `ui/pages/*_pages.py` | `tx_spin`, `angle_spin`, `exp_spin`, `mask_combo`, `lower_spin` | Show how changing the UI spinbox/combo updates `AcademicPanel` and passes the parameter to `apply(...)`. |
| 8. What happens when I press Run? | `def run_operation` | `PX:GUI:BASE_TOOL_PAGE` | `ui/pages/base_tool_page.py` | `BaseToolPage.run_operation()` | Trace: get copy from `ImageState` -> call `execute_operation(src)` -> update `processed_viewer` -> enable Save -> update status bar. |
| 9. How does the GUI communicate with the algorithm? | `def execute_operation` | `PX:GUI:<CAT>:<OP>` | `ui/pages/*_pages.py` | `<ToolPage>.execute_operation()` | Show that GUI classes never implement OpenCV math; they only collect widget values and call `<module>.apply(...)`. |
| 10. Where is the processed image returned & displayed? | `processed_viewer.set_image` | `PX:GUI:BASE_TOOL_PAGE`, `PX:GUI:IMAGE_VIEWER` | `ui/pages/base_tool_page.py`, `ui/widgets/image_viewer.py` | `ImageViewer.set_image()`, `numpy_to_qimage()` | Show `numpy_to_qimage` converting OpenCV BGR to Qt RGB (`cv2.COLOR_BGR2RGB`) and aspect-ratio scaling in `ImageViewer`. |
| 11. How does the application save the result? | `def save_result` / `def save_image` | `PX:GUI:BASE_TOOL_PAGE`, `PX:CORE:IMAGE_IO` | `ui/pages/base_tool_page.py`, `core/image_io.py` | `BaseToolPage.save_result()`, `save_image()` | Show `QFileDialog` (prefilled with `_default_save_name`, e.g. `gray_image.jpg`) -> `cv2.imencode` -> `Path.write_bytes`. |
| 12. How are invalid inputs handled? | `def validate_image` | `PX:CORE:VALIDATION`, `PX:GUI:BASE_TOOL_PAGE` | `core/validation.py`, `ui/pages/base_tool_page.py` | `validate_image()`, `run_operation()` `except` | Show `TypeError`/`ValueError` checks in `core/validation.py` and `QMessageBox.warning` catching errors safely in `BaseToolPage`. |

---

## Section G: VS Code Search Instructions (Find Any Code in < 10 Seconds)

### 1. Global Search Across the Entire Project (`Ctrl + Shift + F`)
1. Press **`Ctrl + Shift + F`** in VS Code to open the Search sidebar.
2. Paste any exact tag from **Section A**:
   - **Find an algorithm:** search `PX:EDGES:SOBEL_HORIZONTAL` → opens `operations/edges/sobel_horizontal.py` directly at the banner.
   - **Find its GUI handler:** search `PX:GUI:EDGES:SOBEL_HORIZONTAL` → opens `SobelHorizontalPage` in `ui/pages/edge_pages.py`.
   - **Find the Run button pipeline:** search `PX:GUI:BASE_TOOL_PAGE` → opens `BaseToolPage` in `ui/pages/base_tool_page.py`.
   - **Find BGR → RGB display conversion:** search `PX:CORE:IMAGE_IO` → opens `core/image_io.py`.
   - **Find all 33 operation modules at once:** search `PIXELLAB OPERATION:` in `operations/`.
   - **Find all 33 GUI pages at once:** search `PIXELLAB GUI TOOL:` in `ui/pages/`.

### 2. Search Inside One Open File (`Ctrl + F`)
1. Press **`Ctrl + F`** inside any operation file.
2. Useful keywords inside a file:
   - `def apply` → jumps straight to the main entry function.
   - `STEP 1` → walks step-by-step through the algorithm logic.
   - `KERNEL` or `DIVISOR` → jumps directly to the filter matrix.
   - `DEFAULT_` → jumps to the preserved C++ default parameter.
   - `execute_operation` (in GUI files) → jumps straight to where the GUI calls the Python algorithm.
