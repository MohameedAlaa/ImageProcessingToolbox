# PixelLab | Image Processing Toolbox

A modern **PySide6** desktop workstation implementing classical digital image processing algorithms from **11 authoritative C++ OpenCV source files** and **18 Digital Image Processing Labs** in clean, modular Python — organized around three permanent top-level workspaces: **Dashboard** (33 academic operations across 9 categories), **Editor Studio** (contextual three-column editor with standalone Noise synthesis and full 33-operation Dashboard feature parity), and **Plate OCR** (offline Applied AI bilingual Arabic & English ANPR).

![PixelLab Dashboard](docs/screenshots/pixellab_dashboard.png)

## Highlights & Capabilities

### 0. Unified 3-Workspace Navigation & Global Search (`Ctrl+K`)
- **Permanent Top-Level Workspace Switcher (`ui/main_window.py`):** Always-accessible switcher across **Dashboard**, **Editor Studio**, and **Plate OCR**, isolating `core.ImageState`, `editor.EditorDocument`, and `anpr/` state across workspace transitions, with a clean `58 px` collapsed icon-rail mode.
- **Contextual Left Sidebar:** Dynamically adapts to the active workspace — collapsible 9-category / 33-operation Toolbox browser in **Dashboard**, grouped Editor tools (`Canvas`, `Geometry`, `Adjustments`, `Effects`) plus the Dashboard-identical 9-category **`Classic Processing`** catalog (all `33` academic operations across `9` categories `[3, 5, 2, 5, 8, 5, 1, 2, 2]`) in **Editor Studio**, and offline ANPR quick actions in **Plate OCR**.
- **Global Command Palette (`Ctrl+K`):** Multi-word search across Dashboard tools, Editor Studio tools (`Noise`, `Light & Color`, `Crop`, `Rotate`, `Flip`, `Resize`, `Selection`, `History`, and `Classic Processing` ops), and **Plate OCR** (including backward-compatible `"Arabic Plate OCR"` aliases).

### 1. Academic Image Processing Toolbox (33 Modules · 9 Categories)
- **Image Basics (`3`):** `image_info`, `grayscale_conversion`, `min_max_intensity`
- **Geometric Transformations (`5`):** `translation`, `rotation`, `flipping`, `scaling` (Academic `2×` crop, Custom X/Y, and Lab 04 ROI Zoom), `skewing`
- **Histogram Processing (`2`):** `histogram_calculation` (with Lab 05 bright object highlight `detect_object`), `histogram_equalization` (Classic Global HE + CLAHE with `YCrCb` luminance color preservation)
- **Intensity Transformations (`5`):** `negative`, `logarithmic`, `power_gamma`, `bit_plane_slicing`, `gray_level_slicing` (Lab 11 `100..200` + Legacy `130..200`, Preserve & Suppress modes)
- **Smoothing Filters (`8`):** `traditional_filter` (`3×3 / 9`), `gaussian_filter` (Lab 12 `3×3 / 16`), `pyramidal_filter` (`5×5 / 81`), `circular_filter` (`5×5 / 21`), `cone_filter` (`5×5 / 25`), `median_filter` (Lab 15 Manual `3×3` + Legacy OpenCV `7×7`), `min_filter` (`3×3`), `max_filter` (`3×3`)
- **Edge Detection (`5`):** `laplacian`, `sobel_horizontal` (`Gy`), `sobel_vertical` (`Gx`), `diagonal_edge` (`GD`), `combined_edges` (signed `CV_32F` responses)
- **Frequency Domain (`1`):** `ideal_low_pass_dft` (optimal even zero-padded `cv2.dft`, cached quadrant-shifted spectrum, circular mask `D < D0`, `YCrCb` luminance color preservation & Academic Grayscale toggle)
- **Morphological Operations (`2`):** `dilation`, `erosion` (`9×9 CV_8U` structuring element, `T=128` binary threshold + Legacy Demo `T=50` preset, Binary Input stage preview)
- **Segmentation (`2`):** `log_segmentation` (`5×5` zero-sum LoG kernel, `CV_8UC1` Academic & signed `CV_32F` modes), `threshold_segmentation` (`T=128` across `0..255` + Legacy Demo `T=100` across `0..200`)
- **Strict Academic Integrity:** Preserves original mathematical formulas, kernels, normalization divisors, and default parameters from the C++ references without adding unauthorized algorithms (such as Editor Noise) to the Toolbox.

### 2. Independent Editor Studio Workspace (3-Column Layout · Noise · Full 33-Op Dashboard Parity)
![PixelLab Editor Studio](docs/screenshots/pixellab_editor_studio.png)
- **Three-Column Single-Canvas Architecture (`ui/pages/editor_page.py`):** Contextual left navigation (`Canvas`, `Geometry`, `Adjustments`, `Effects`, and all 9 Dashboard `Classic Processing` categories), **one central interactive image canvas** (`ui/editor/editor_canvas.py` with pan, zoom, Fit, 1:1, crop handles, selections, and draggable `Before/After` comparison), and persistent collapsible Right Inspector (`Tool` / `Adjust` / `History` for canvas tools, and authentic Dashboard `Parameters` / `Academic` / `Diagnostics` tabs + on-demand collapsible `Intermediate Stages` drawer via `ui/pages/tool_factory.py` bound strictly to Editor's isolated `_op_image_state` for all 33 Classic Processing operations).
- **Isolated `EditorDocument` (`editor/`):** Completely decoupled from Toolbox `ImageState`, with explicit `Open in Editor` / `Send to Toolbox` transfers, bounded Undo/Redo (`MAX_HISTORY = 30`, `512 MB`), clickable History jump list (with 1-click `History` toolbar shortcut), crop aspect presets, movable/resizable Rectangle/Ellipse selections with invert & feathering (`0..40 px`), BGRA alpha preservation, and `PNG`/`JPEG`/`BMP` export.
- **Dedicated Noise Tool (`editor/noise.py`):** Vectorized standalone synthesis under **`Effects → Noise`** supporting **Gaussian**, **Salt & Pepper** (pixel-level RGB-aligned impulses), **Uniform**, and **Speckle** models across `uint8`, `uint16`, `float32`, and `float64` with alpha preservation, stable preview seeds (never accumulating across drags), `New Random Sample`, exact preview-to-apply identity, and `QThreadPool` async execution (`>= 1 MP`). Note: Noise is an independent Editor feature and is never added as a 34th academic operation.

![Editor Studio Noise Tool](docs/screenshots/pixellab_editor_noise.png)

- **Full 33-Operation Dashboard Feature Parity in Editor Studio (`9` Categories · `[3, 5, 2, 5, 8, 5, 1, 2, 2]`):** Every Dashboard operation — including `Gaussian`, `Median` (Manual/OpenCV/Color), `Min`, `Max`, `Dilation` & `Erosion` (with Binary Input stage + SE preview), `LoG Segmentation`, `Threshold Segmentation`, `Scaling` (Academic 2×, Custom X/Y, and Lab 04 ROI Zoom), `Histogram` charts, and `DFT` spectrum — runs inside Editor Studio with identical **Parameters**, **Academic**, and **Diagnostics** Inspector tabs, **Side by Side / Original / Processed** comparison, and an **Editor Processing Commit Bar** (`Full Image` / `Selected Region` scope, `Cancel`, and `Apply to Document` committing one History entry). Quick one-click `Geometry → Flip` (Horizontal, Vertical, Both Axes 180°) remains alongside academic `Flipping` in Classic Processing.

![Editor Studio PixelLab Ops](docs/screenshots/pixellab_editor_ops.png)

### 3. Applied AI — Bilingual Arabic & English License Plate Recognition (`anpr/`)
![Arabic Plate OCR Workspace](docs/screenshots/pixellab_arabic_ocr_result.png)
- Completely isolated offline workspace under **`APPLIED AI → Plate OCR`**, running 100% locally on CPU via **ONNX Runtime** (`YOLOv9-T-384` plate detector + `PP-OCRv5` DBNet text detector + `PP-OCRv5` bilingual Arabic/Latin CTC recognizer with 747-token multilingual dictionary).
- Automatic script identification (`ARABIC`, `LATIN`, `MIXED`, `UNKNOWN`), dynamic Qt RTL/LTR layout switching, height-proportional DBNet unclipping + overlap deduplication + row-by-row LTR reading order for English/Mixed plates alongside RTL ordering for Arabic, explicit detection status (`DETECTED`, `FAILED`, `MANUAL_ROI`, `FULL_IMAGE_FALLBACK`), operational abstention (`ABSTAINED` / `UNREADABLE`), script-aware normalization preserving visually ambiguous glyphs (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`, `ح/ج`, `ت/ب`), selectable validation profiles (`Auto`, `Egyptian Arabic`, `International Latin`, `None`), manual ROI selection, and editable results preserving raw OCR output. See [ARABIC_PLATE_RECOGNITION.md](ARABIC_PLATE_RECOGNITION.md).

## Architecture Overview

```text
ImageProcessingToolbox/
├── main.py                       # Desktop entry point (HiDPI + Optical Studio Dark theme)
├── PixelLab.spec                 # PyInstaller --windowed --onedir build specification
├── requirements.txt              # Runtime and test dependencies
├── PROJECT_MAP.md                # C++ source -> Python module -> GUI mapping
├── ARABIC_PLATE_RECOGNITION.md   # Applied AI ANPR architecture, models, & evaluation
├── anpr/                         # Isolated 9-stage offline Arabic License Plate Recognition package
├── assets/
│   ├── branding/                 # Official logo PNG, square P icon PNG, and 7-size ICO
│   └── models/anpr/              # Verified offline ONNX weights + SHA-256 manifest + notices
├── core/                         # Input validation, Unicode-safe I/O, capability matrix, ImageState
├── editor/                       # Isolated EditorDocument, Selection masks, BasicEdits, Noise, 33-op adapter
├── operations/                   # 33 standalone image processing modules across 9 packages
├── packaging/                    # Icon generator, build, install, uninstall PowerShell scripts
├── ui/                           # PySide6 theme, widgets, shared tool_factory, Dashboard, 33 tool pages, Editor, ANPR
├── docs/                         # Concepts guide, code discussion index, Q&A, Visual QA screenshots
└── tests/                        # 26 pytest suites (unit, integration, 33-op parity, Noise, UI/UX, navigation, GUI, real-ONNX)
```

## Installation & Launch

1. Ensure **Python 3.10+** (verified on Python `3.11.9` on Windows 10/11).
2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Launch the desktop application:

   ```powershell
   python main.py
   ```

4. Run the full test suite (`310` tests across unit, Editor, 33-op Dashboard/Editor parity, Noise, UI/UX audit, navigation, GUI, real-ONNX bilingual ANPR, and audit regressions):

   ```powershell
   python -m pytest -v
   ```

## Keyboard Shortcuts

- `Ctrl+O`: Load an image into the active workspace (`Toolbox`, `Editor Studio`, or `Plate OCR`)
- `Ctrl+K`: Open Quick Tool Search command palette (multi-word search across all 33 tools & workspaces)
- `F5`: Run / Recalculate the active Toolbox operation or start `Plate OCR` recognition
- `Ctrl+S`: Export the processed, edited, or recognized output
- `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`: Undo / Redo inside Editor Studio
- `Escape`: Cancel active Editor preview, Crop frame, or Selection mask
- `Ctrl+=` / `Ctrl+-` / `Ctrl+0` / `Ctrl+1`: Zoom In / Zoom Out / Fit to View / 1:1 Actual Size inside Editor Studio
- `V`, `M`, `C`, `R`, `F`, `S`, `A`, `N`, `P`, `B`: Quick-switch Editor Studio tools (including Noise `N`) and Before/After split view (when no input box is focused)

## Offline ONNX Models & Integrity Verification

The three verified ONNX models (`19.66 MB` total) are stored locally in `assets/models/anpr/` alongside `manifest.json` and `LICENSE_NOTICES.md`, and are verified via SHA-256 checksums before inference:

| Model | Role | Size | License |
|---|---|---|---|
| `yolo-v9-t-384-license-plates-end2end.onnx` | License plate detection | 7.41 MB | MIT (training data CC BY 4.0) |
| `ch_PP-OCRv5_det_mobile.onnx` | In-plate text region detection | 4.60 MB | Apache-2.0 |
| `arabic_PP-OCRv5_rec_mobile.onnx` | Bilingual Arabic, Latin & digit CTC recognition | 7.65 MB | Apache-2.0 |

Runtime resolution order (`anpr/model_manager.py`): `PIXELLAB_ANPR_MODELS_DIR` → `%LOCALAPPDATA%\PixelLab\models\anpr` → PyInstaller `_MEIPASS\assets\models\anpr` → `assets\models\anpr`. No silent network downloads occur; if weights are removed, the UI requires explicit user confirmation before downloading over HTTPS with SHA-256 verification.

## Windows Packaging (Build from Source)

Pre-built `dist/` binaries are not committed to Git. To build a standalone Windows `--onedir` executable (`PixelLab.exe`) from source:

```powershell
python -m pip install pyinstaller
python packaging\generate_icon.py
powershell -ExecutionPolicy Bypass -File packaging\build_pixel_lab.ps1
powershell -ExecutionPolicy Bypass -File packaging\install_pixel_lab.ps1
```

See [packaging/README_PACKAGING.md](packaging/README_PACKAGING.md) and [assets/branding/README_BRANDING.md](assets/branding/README_BRANDING.md) for branding and uninstallation details.

## Known Limitations

- **Real-World Street OCR Accuracy (`NOT VERIFIED`):** Quantitative ANPR evaluation in this repository was measured on controlled synthetic Egyptian vehicle scenes (`anpr/evaluation.py`). Real-world street accuracy under heavy motion blur, glare, worn plates, or extreme oblique angles has **not** been benchmarked against an external labeled real-world dataset.
- **General vs. Plate-Fine-Tuned OCR:** `arabic_PP-OCRv5_rec_mobile.onnx` is a general Arabic OCR model; visually similar characters (`ح`/`ج`/`خ`, `١`/`ا`, `٢`/`٣`) under degradation should be checked using the editable RTL field (which preserves `raw_ocr_text`).
- **Windows Executable Signing:** Locally built `PixelLab.exe` bundles are unsigned (no Authenticode certificate).

## Documentation & Licensing

- [PROJECT_MAP.md](PROJECT_MAP.md) & [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) — C++ source to Python module to GUI mapping
- [docs/CONCEPTS_GUIDE.md](docs/CONCEPTS_GUIDE.md) — Academic formulas, kernels, capability matrix, and Studio architecture
- [docs/CODE_DISCUSSION_INDEX.md](docs/CODE_DISCUSSION_INDEX.md) — `PX:` code navigation tags and oral-defense Q&A
- [docs/DOCTOR_QUESTIONS_AND_ANSWERS.md](docs/DOCTOR_QUESTIONS_AND_ANSWERS.md) — Printable academic Q&A reference
- [ARABIC_PLATE_RECOGNITION.md](ARABIC_PLATE_RECOGNITION.md) — ANPR pipeline architecture and benchmark methodology
- [assets/models/anpr/LICENSE_NOTICES.md](assets/models/anpr/LICENSE_NOTICES.md) — Third-party ONNX model provenance and licenses (MIT / Apache-2.0)
