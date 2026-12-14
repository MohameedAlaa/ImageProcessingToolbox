# Project Map: C++ Sources → Python Modules → GUI Tools

> See also the root [PROJECT_MAP.md](../PROJECT_MAP.md) (kept in sync with this copy).

This document maps all eleven authoritative C++ source files plus the 18 Digital Image Processing Labs (`Image_Processing_Labs_Results.pdf`) — covering 33 Toolbox operations across 9 categories, plus the intact 25-operation Editor Studio — to their modular Python implementations and PixelLab Studio GUI workspaces.

## Complete Mapping Table

| C++ Source File | Concept / Operation | Python Module | GUI Category | GUI Tool Name | Preserved Mathematical Details & Notes |
|---|---|---|---|---|---|
| `main (1).cpp` / Lab 02 | Image Information & Pixel Inspector | `operations/basics/image_info.py` | Image Basics | Image Information & Pixel Inspector | Reports width, height, rows, cols, total pixels, `size_bytes`, channels, dtype/bit-depth, `opencv_depth` (`CV_8U=0`), and `(0, 0)` + `(row, col)` pixel values. |
| `main (2).cpp` / Lab 03 | Minimum & Maximum Intensity | `operations/basics/min_max_intensity.py` | Image Basics | Minimum & Maximum Intensity | Converts to grayscale before computing global min/max intensities, locations, and `dynamic_range = max - min`. |
| `main (3).cpp` | Image Translation | `operations/geometry/translation.py` | Geometric Transformations | Image Translation | Default `Tx = 50`, `Ty = 50`, 2×3 matrix `[[1, 0, Tx], [0, 1, Ty]]` with `cv2.warpAffine`. |
| `main (3).cpp` | Image Rotation | `operations/geometry/rotation.py` | Geometric Transformations | Image Rotation (Manual Matrix) | Default `angle = 45°`, `scale = 1.0`, rotated around `(cols/2, rows/2)` using the manually constructed trigonometric matrix (`myGetRotationMatrix2D`). |
| `main (3).cpp` | Image Flipping | `operations/geometry/flipping.py` | Geometric Transformations | Image Flipping | `flip_code = 0` (X-axis), `1` (Y-axis), `-1` (both axes). |
| `main (3).cpp` / Lab 04 | Image Scaling | `operations/geometry/scaling.py` | Geometric Transformations | Image Scaling | Academic Mode (`crop [0:rows//2, 0:cols//2]` + `2×`), Custom Mode (`[0.25, 4.0]`), and Lab 04 ROI Zoom (`zoom_image`). |
| `main (3).cpp` | Image Skewing | `operations/geometry/skewing.py` | Geometric Transformations | Image Skewing (3-Point Affine) | Solves two 3×3 linear systems (`myGetAffineTransform`) and exposes the 2×3 matrix. |
| `main (4).cpp` / Lab 05 | Histogram Calculation | `operations/histogram/histogram_calculation.py` | Histogram Processing | Histogram Calculation & Bin Inspector | Grayscale 0–255 frequency array, Matplotlib bar plot, per-bin counts, and Lab 05 `detect_object(img, threshold=150)` (`gray >= T -> 255`, preserving `< T`). |
| `main (4).cpp` | Histogram Equalization | `operations/histogram/histogram_equalization.py` | Histogram Processing | Histogram Equalization | Classic Global HE (`cv2.equalizeHist`) + CLAHE (`clipLimit`, `tileGridSize`) with `YCrCb` luminance color preservation and labeled before/after histograms. |
| `main (5).cpp` | Image Negative | `operations/intensity/negative.py` | Intensity Transformations | Image Negative | `Output = 255 - Input`. |
| `main (5).cpp` | Logarithmic Transformation | `operations/intensity/logarithmic.py` | Intensity Transformations | Logarithmic Transformation | `Output = log(Input + 1)` normalized to `0..255`. |
| `main (5).cpp` | Power Transformation | `operations/intensity/power_gamma.py` | Intensity Transformations | Power Transformation (Gamma) | `Output = Input ^ 1.5` (default exponent `1.5` preserved) normalized to `0..255`. |
| `main (5).cpp` | Bit Plane Slicing | `operations/intensity/bit_plane_slicing.py` | Intensity Transformations | Bit Plane Slicing | Bitwise AND with default mask `64` (`255` if `(Input & 64) != 0` else `0`). |
| `main (5).cpp` / Lab 11 | Gray Level Slicing | `operations/intensity/gray_level_slicing.py` | Intensity Transformations | Gray Level Slicing | Strict interval `(100 < Input < 200)` mapped to `255` (Legacy preset `130–200`), with Preserve (`Input`) and Suppress (`C`) modes. |
| `main (6).cpp` | Traditional Filter | `operations/smoothing/traditional_filter.py` | Smoothing Filters | Traditional Filter | 3×3 all-ones kernel divided by `9`. |
| `Image_Processing_Labs_Results.pdf` (Lab 12) | Gaussian Filter | `operations/smoothing/gaussian_filter.py` | Smoothing Filters | Gaussian Filter | 3×3 weighted kernel `[[1,2,1],[2,4,2],[1,2,1]]` divided by `16`. |
| `main (6).cpp` | Pyramidal Filter | `operations/smoothing/pyramidal_filter.py` | Smoothing Filters | Pyramidal Filter | 5×5 pyramidal kernel divided by `81`. |
| `main (6).cpp` | Circular Filter | `operations/smoothing/circular_filter.py` | Smoothing Filters | Circular Filter | 5×5 circular disk kernel divided by `21`. |
| `main (6).cpp` | Cone Filter | `operations/smoothing/cone_filter.py` | Smoothing Filters | Cone Filter | 5×5 cone kernel divided by `25`. |
| `main (7).cpp` | Laplacian Edge Detection | `operations/edges/laplacian.py` | Edge Detection | Laplacian Edge Detection | 3×3 `[[1,1,1],[1,-8,1],[1,1,1]]` convolved in signed `cv2.CV_32F`. |
| `main (7).cpp` | Horizontal Sobel (`Gy`) | `operations/edges/sobel_horizontal.py` | Edge Detection | Horizontal Sobel (Gy) | 3×3 `[[-1,-2,-1],[0,0,0],[1,2,1]]` in signed `cv2.CV_32F`. |
| `main (7).cpp` | Vertical Sobel (`Gx`) | `operations/edges/sobel_vertical.py` | Edge Detection | Vertical Sobel (Gx) | 3×3 `[[-1,0,1],[-2,0,2],[-1,0,1]]` in signed `cv2.CV_32F`. |
| `main (7).cpp` | Diagonal Edge (`GD`) | `operations/edges/diagonal_edge.py` | Edge Detection | Diagonal Edge Detection (GD) | 3×3 `[[2,1,0],[1,0,-1],[0,-1,-2]]` in signed `cv2.CV_32F`. |
| `main (7).cpp` | Combined Edges | `operations/edges/combined_edges.py` | Edge Detection | Combined Directional Edges | Equal-weight (`1.0, 1.0, 1.0`) combination of `Gy`, `Gx`, `GD` magnitudes in `CV_32F` normalized to `0..255`. |
| `main.cpp` (last) | BGR to Grayscale & Save | `operations/basics/grayscale_conversion.py` | Image Basics | BGR to Grayscale Conversion | Converts BGR to Grayscale (`cv2.COLOR_BGR2GRAY`) and defaults save dialog filename to `gray_image.jpg`. |
| `ideal_low_pass_dft.cpp` | Ideal Circular Low-Pass Filter (DFT) | `operations/frequency_domain/ideal_low_pass.py` | Frequency Domain | Ideal Low-Pass Filter (DFT) | Optimal even zero-padded `cv2.dft`, cached quadrant-shifted complex spectrum, circular mask `H(u,v) = 1 if D(u,v) < D0 else 0` (`D0 = 30`), inverse shift + `cv2.idft(DFT_SCALE \| DFT_REAL_OUTPUT)`, `[0, 1]` normalization, output crop, and **YCrCb luminance color preservation** (with optional Academic Grayscale toggle). |
| Lab 15 & `02_median_dilation_erosion.cpp` | Median Filter | `operations/smoothing/median_filter.py` | Smoothing Filters | Median Filter | Shared `order_statistics.sorted_window()` Academic Manual `3×3` border-preserving default, plus Legacy OpenCV `ksize=7` preset and Extended Color Mode. |
| Lab 15 (`Image_Processing_Labs_Results.pdf`) | Min Filter | `operations/smoothing/min_filter.py` | Smoothing Filters | Min Filter | Shared `order_statistics.sorted_window()` minimum (`ksize=3` default, borders preserved). |
| Lab 15 (`Image_Processing_Labs_Results.pdf`) | Max Filter | `operations/smoothing/max_filter.py` | Smoothing Filters | Max Filter | Shared `order_statistics.sorted_window()` maximum (`ksize=3` default, borders preserved). |
| `02_median_dilation_erosion.cpp` / Lab 17 | Morphological Dilation | `operations/morphology/dilation.py` | Morphological Operations | Morphological Dilation | Grayscale -> `THRESH_BINARY (T=128)` (Legacy Demo preset `50`) -> `9×9 CV_8U ones SE` -> `cv2.dilate`; shows Binary Input stage + SE preview. |
| `02_median_dilation_erosion.cpp` / Lab 16 | Morphological Erosion | `operations/morphology/erosion.py` | Morphological Operations | Morphological Erosion | Grayscale -> `THRESH_BINARY (T=128)` (Legacy Demo preset `50`) -> `9×9 CV_8U ones SE` -> `cv2.erode` with independent state. |
| `01_edge_threshold_segmentation.cpp` / Lab 18 | LoG Edge-Based Segmentation | `operations/segmentation/log_segmentation.py` | Segmentation | LoG Edge-Based Segmentation | Exact 5×5 kernel (`center=16`, `sum=0`): Academic `CV_8UC1 + NORM_MINMAX` default + Signed Polarity `CV_32F` view. |
| `01_edge_threshold_segmentation.cpp` / Lab 18 | Threshold-Based Segmentation | `operations/segmentation/threshold_segmentation.py` | Segmentation | Threshold-Based Segmentation | Strict `pixel > T -> 255 else 0` via `cv2.THRESH_BINARY` (`T = 128` across `0..255` + Legacy Demo preset `T = 100` in `0..200`). |

## Shared Core, GUI & Verification Modules

- **Core**: `core/validation.py`, `core/image_io.py`, `core/image_state.py`, `core/capabilities.py` (33-tool matrix), `core/sample_images.py`.
- **Editor Domain (`editor/`)**: Isolated Editor Studio backend (`editor/document.py`, `editor/selection.py`, `editor/basic_edits.py`, `editor/noise.py` standalone 4-model Noise engine, and `editor/operation_adapter.py` exposing the exact 25 classic operations).
- **Applied AI — Arabic Plate Recognition (`anpr/`, `ui/anpr/`, `ui/pages/plate_recognition_page.py`)**: Isolated offline ONNX workspace (`YOLOv9-T-384` plate detector + `PP-OCRv5` DBNet & Arabic CTC recognizer, perspective fix, normalization, Egyptian format validator; documented in [../ARABIC_PLATE_RECOGNITION.md](../ARABIC_PLATE_RECOGNITION.md)).
- **GUI Shell & Widgets**: `ui/main_window.py` (3-workspace permanent switcher + contextual sidebars + `Ctrl+K` global search), `ui/pages/base_tool_page.py`, `ui/pages/dashboard_page.py` (`9` categories / `33` tools in `3×3` grid), category pages, `ui/pages/editor_page.py` (3-column layout, Noise Inspector, redesigned PixelLab Ops), and `ui/pages/plate_recognition_page.py`.
- **Tests**: Includes `tests/test_noise_tool.py`, `tests/test_workspace_navigation_and_ops.py`, `tests/test_gaussian_filter.py`, `tests/test_order_statistics_filters.py`, `tests/test_labs_coverage_gaps.py`, `tests/test_anpr_unit.py`, `tests/test_anpr_integration.py`, `tests/test_anpr_gui.py`, and all existing core, morphology, segmentation, Editor Studio, and GUI integration suites.
