# PixelLab | Image Processing Toolbox

A modern **PySide6** desktop workstation implementing all classical image processing algorithms from the eight academic C++ OpenCV source files in clean, modular Python.

## Features

- **33 Independent Operation Modules** organized across 9 academic categories:
  1. **Image Basics** (`image_info`, `grayscale_conversion`, `min_max_intensity`)
  2. **Geometric Transformations** (`translation`, `rotation`, `flipping`, `scaling`, `skewing`)
  3. **Histogram Processing** (`histogram_calculation`, `histogram_equalization`)
  4. **Intensity Transformations** (`negative`, `logarithmic`, `power_gamma`, `bit_plane_slicing`, `gray_level_slicing`)
  5. **Smoothing Filters** (`traditional_filter`, `pyramidal_filter`, `circular_filter`, `cone_filter`, `gaussian_filter`, `median_filter`, `min_filter`, `max_filter`)
  6. **Edge Detection** (`laplacian`, `sobel_horizontal`, `sobel_vertical`, `diagonal_edge`, `combined_edges`)
  7. **Frequency Domain** (`ideal_low_pass_dft`)
  8. **Morphological Operations** (`dilation`, `erosion`)
  9. **Segmentation** (`log_segmentation`, `threshold_segmentation`)
- **Strict Separation of Concerns**: Pure NumPy/OpenCV algorithms inside `operations/`, shared reactive immutable image state inside `core/`, and native Qt/Matplotlib UI inside `ui/`.
- **Optical Studio Dark Interface**: Dashboard with 9 category cards (`3×3` grid), clean RGB/Grayscale input toolbar (`Open Image`, `RGB`, `Grayscale`), HiDPI true-scale `ImageViewer`, lazy per-tool **Auto Run** with debounced updates and manual `Run Now` fallback, live kernel/matrix & structuring-element inspectors, embedded dark Matplotlib histograms (supporting CLAHE + Classic Global HE), **YCrCb luminance color preservation** across both Histogram Equalization and Ideal Low-Pass DFT, binary stage preview for morphological workflows, and an Academic Concept & Formula panel on every tool page.
- **Independent Editor Studio Workspace**: Separate non-destructive image editor (`editor/`, `ui/editor/`, `ui/pages/editor_page.py`) with its own `EditorDocument` isolated from Toolbox state, prominent empty-state Open CTA, grouped top toolbar & 8-tool grouped left rail (`Pan`, `Selection`, `Crop`, `Rotate`, `Flip`, `Resize`, `Adjust`, `PixelLab Ops`), interactive zoom/pan/crop canvas with aspect-ratio presets (`Free`, `1:1`, `4:3`, `16:9`, `Original`), Rectangular/Elliptical selections (move/resize/invert/feather), contextual 4-tab Inspector (`Tool`, `Adjust`, `Ops`, `History`), 9 LUT-accelerated **Light & Color** adjustments (including **Vibrance** and **Tint** with per-slider & group reset), live 25-operation search with collapsible Formula & Kernel details, clickable History step list (`MAX_HISTORY = 30`, `512 MB` RAM budget), background worker for large images (`>= 1 MP`), informative `EditorExportDialog` (`PNG`/`JPEG`/`BMP`), direct reuse of the 25 classic `operations/` algorithms via `editor/operation_adapter.py`, and explicit `Open in Editor` / `Send to Toolbox` transfers.
- **Applied AI — Arabic Vehicle License Plate Recognition (`anpr/`, `ui/anpr/`, `ui/pages/plate_recognition_page.py`)**: Dedicated offline workspace targeting Egyptian plates (`YOLOv9-T-384` ONNX plate detector + `PP-OCRv5` DBNet & Arabic CTC recognition via `onnxruntime` CPU, conditional perspective correction, adaptive preprocessing, Arabic/digit normalization, configurable Egyptian format validation, manual ROI selection, editable RTL correction preserving raw OCR, and background `QThreadPool` execution). See [ARABIC_PLATE_RECOGNITION.md](ARABIC_PLATE_RECOGNITION.md).
- **Strict Academic Scope**: Preserves every original kernel, normalization divisor, mathematical formula, and default parameter from the C++ sources without adding unauthorized algorithms.

## Project Structure

```text
ImageProcessingToolbox/
├── main.py                  # Desktop entry point
├── PixelLab.spec            # PyInstaller --windowed --onedir build spec
├── requirements.txt         # Runtime and test dependencies
├── README.md                # Setup and usage instructions
├── ARABIC_PLATE_RECOGNITION.md # Applied AI ANPR architecture, models, & evaluation
├── PROJECT_MAP.md           # C++ source -> Python module -> GUI mapping
├── anpr/                    # Isolated 9-stage Arabic License Plate Recognition package
├── assets/
│   ├── branding/            # Official logo PNG, square P icon PNG, and 7-size ICO
│   └── models/anpr/         # Verified offline ONNX weights + SHA-256 manifest
├── core/                    # Input validation, Unicode-safe I/O, capability matrix, built-in samples, ImageState
├── editor/                  # Isolated EditorDocument, Selection masks, BasicEdits, 25-operation adapter
├── operations/              # 33 standalone image processing modules (9 packages)
├── packaging/               # Icon generator, build, install, uninstall PowerShell scripts
├── ui/                      # PySide6 dark theme, reusable widgets, dashboard, 33 tool pages, Editor Studio, ANPR
├── docs/
│   └── CONCEPTS_GUIDE.md    # Academic formulas, kernels, parameters, and concepts
└── tests/                   # Unit tests and PySide6 GUI integration tests
```

## Installation & Launch

1. Ensure **Python 3.10+** is installed.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Launch the desktop application:

   ```bash
   python main.py
   ```

4. Run the test suite:

   ```bash
   python -m pytest -v
   ```

## Keyboard Shortcuts

- `Ctrl+O`: Load an image from disk
- `Ctrl+K`: Open Quick Tool Search palette
- `F5`: Run / Recalculate the currently open Toolbox tool operation
- `Ctrl+S`: Export the processed or edited output image
- `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`: Undo / Redo inside Editor Studio
- `Escape`: Cancel active Editor preview, Crop frame, or Selection mask
- `Ctrl+=` / `Ctrl+-` / `Ctrl+0` / `Ctrl+1`: Zoom In / Zoom Out / Fit to View / 1:1 Actual Size inside Editor Studio
- `V`, `M`, `C`, `R`, `F`, `S`, `A`, `P`, `B`: Quick-switch Editor Studio tools and Before/After split view (when no input box is focused)

## Official Branding & Windows Packaging

Official logo assets are stored under `assets/branding/` (`pixellab_logo.png`, `pixellab_icon.png`, and multi-resolution `pixellab_icon.ico` with sizes `16`–`256`). See [README_PACKAGING.md](packaging/README_PACKAGING.md) and [README_BRANDING.md](assets/branding/README_BRANDING.md) for icon regeneration and Windows build/install instructions:

```powershell
python packaging\generate_icon.py
powershell -ExecutionPolicy Bypass -File packaging\build_pixel_lab.ps1
powershell -ExecutionPolicy Bypass -File packaging\install_pixel_lab.ps1
```
