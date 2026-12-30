<div align="center">

![PixelLab: The Starry Night goes through Sobel edges, negative, threshold and opening](docs/banner.svg)

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PySide6-Qt6%20Desktop-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6"/>
  <img src="https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-3.8%2B-11557C?style=for-the-badge" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-Offline%20CPU-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/pytest-28%20Files%20%C2%B7%20173%20Tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest"/>
  <img src="https://img.shields.io/badge/PyInstaller-Windows%20onedir-F59E0B?style=for-the-badge" alt="PyInstaller"/>
</p>

<p>
  <a href="#workspaces--screenshots">Workspaces</a> •
  <a href="#42-academic-operations-across-9-categories">42 Operations</a> •
  <a href="#offline-bilingual-license-plate-ocr-anpr">Plate OCR</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#quick-start-windows">Quick Start</a> •
  <a href="#limitations--honest-evaluation">Limitations</a>
</p>

</div>

---

## Overview

**PixelLab** is a modular Windows desktop image-processing studio (~39,000 lines of Python across application modules and tests) built with **PySide6**, **OpenCV**, **NumPy**, **Matplotlib**, and **ONNX Runtime**. It unifies classical academic digital image processing (spanning all 11 university lecture decks W1&2–W12, 11 C++ OpenCV references, and 18 DIP labs) with a standalone visual editor and an offline bilingual license plate recognition workspace.

The application is organized into **three isolated top-level workspaces** accessible via a permanent switcher and global command palette (`Ctrl+K`):

| Workspace | Core Purpose | Isolated State Layer |
|---|---|---|
| **Dashboard** | Full catalog of **42 academic operations across 9 categories** with live parameters, academic notes, diagnostics, and intermediate stage inspection | `core.ImageState` |
| **Editor Studio** | Single-canvas three-column image editor featuring selections, crop/geometry, bounded undo/redo history, **4 standalone noise generators**, and full **42-operation** Dashboard parity | `editor.EditorDocument` |
| **Plate OCR** | **100% offline** bilingual Arabic & English Automatic Number Plate Recognition (ANPR) on CPU using integrated pre-trained ONNX models (`YOLOv9-T` + `PP-OCRv5`) | `anpr/` pipeline |

---

## Workspaces & Screenshots

### 1. Dashboard Workspace
Browse all **42 classical vision operations** across 9 collapsible categories, inspect intermediate pipeline stages, compare Original vs. Processed views, and jump to any tool with `Ctrl+K`.

![PixelLab Dashboard with a photo of Al-Azhar Mosque loaded](docs/screenshots/app/dashboard.png)

### 2. Editor Studio Workspace
A contextual three-column studio (`ui/pages/editor_page.py`) built around an interactive zoom/pan canvas (`Before/After` draggable split, Fit, 1:1, crop aspect presets, feathered Rectangle/Ellipse selections, BGRA alpha preservation, and bounded Undo/Redo history up to 30 snapshots / 512 MB).

| Interactive Canvas | Light & Color |
| :---: | :---: |
| ![Editor Studio with a photo of an apple on the canvas](docs/screenshots/app/editor_studio.png) | ![Contrast, vibrance and temperature changed on a photo of the Al-Azhar minarets](docs/screenshots/pixellab_editor_studio.png) |

**Standalone Noise Generators (`editor/noise.py`):** Vectorized synthesis supporting **4 noise models** — **Gaussian**, **Salt & Pepper** (pixel-level RGB-aligned impulses), **Uniform**, and **Speckle** — across `uint8`, `uint16`, `float32`, and `float64` with alpha preservation, deterministic preview seeds, and `QThreadPool` async execution for images ≥ 1 MP. Noise is an independent Editor Studio feature and is kept separate from the 42 academic operations.

![Salt & Pepper noise on a photo of the Al-Azhar minarets](docs/screenshots/pixellab_editor_noise.png)

**Full 42-Operation Parity Inside Editor Studio:** Every Dashboard algorithm runs inside Editor Studio through `ui/pages/tool_factory.py` with identical **Parameters**, **Academic**, and **Diagnostics** tabs, **Full Image / Selected Region** scope controls, and atomic History commits.

![Sobel edges of the same minarets photo in Editor Studio](docs/screenshots/pixellab_editor_ops.png)

### 3. Plate OCR Workspace (`APPLIED AI → Plate OCR`)
Dedicated bilingual Arabic/English license plate workspace with automatic multi-plate detection, interactive **Manual Select** ROI fallback, **Direct Plate Crop** mode, dynamic Qt RTL/LTR text alignment, separate Detection vs. OCR confidence reporting, and non-destructive editable results.

![Plate OCR reading V55 BML from a photo of a green car](docs/screenshots/app/plate_ocr.png)

<sub>A car photo: the plate is found, straightened and read as `V55 BML`.</sub>

![Plate OCR reading a real Egyptian plate](docs/screenshots/pixellab_arabic_ocr_result.png)

<sub>A real Egyptian plate, read as `ن ط ب ٣٩٥`. The automatic finder missed this close-up, so its Arabic line was marked with **Manual Select**.</sub>

<sub>Photos from Wikimedia Commons: Al-Azhar Mosque by CumaliOnal (CC0), Egyptian plate by A elalaily (public domain). Banner: Van Gogh, <em>The Starry Night</em>, 1889.</sub>

---

## 42 Academic Operations Across 9 Categories

| # | Category | Count | Included Modules (`operations/`) |
|:-:|:---|:---:|:---|
| 1 | **Image Basics** | `4` | `image_info` (intensity & dynamic range + click-to-inspect), `grayscale_conversion`, `min_max_intensity`, `connectivity_analysis` (4/8/m-adjacency, $D_e/D_4/D_8$, shortest m-path, 4-conn CCL) |
| 2 | **Geometric Transformations** | `5` | `translation`, `rotation`, `flipping`, `scaling` (Academic 2× crop, Custom X/Y, Lab 04 ROI Zoom), `skewing` |
| 3 | **Histogram Processing** | `3` | `histogram_calculation` (with bright-object highlight), `histogram_equalization` (Classic Global HE + CLAHE with `YCrCb` color preservation), `contrast_stretching` (piecewise-linear LUT + $L=8$ preset) |
| 4 | **Intensity Transformations** | `5` | `negative`, `logarithmic`, `power_gamma`, `bit_plane_slicing` (extraction & multi-plane reconstruction), `gray_level_slicing` (Preserve & Suppress modes) |
| 5 | **Smoothing Filters** | `8` | `traditional_filter` (3×3/9), `gaussian_filter` (3×3/16), `pyramidal_filter` (5×5/81), `circular_filter` (5×5/21), `cone_filter` (5×5/25), `median_filter` (Manual 3×3 + OpenCV 7×7), `min_filter` (3×3), `max_filter` (3×3) — all with selectable border handling (`Ignore`, `Reflection`, `Null`) |
| 6 | **Edge Detection** | `6` | `laplacian`, `sobel_horizontal` ($G_y$), `sobel_vertical` ($G_x$), `diagonal_edge` ($G_D$), `combined_edges`, `sobel_gradient_pipeline` (6-stage W9 pipeline) |
| 7 | **Frequency Domain** | `1` | `ideal_low_pass_dft` (optimal zero-padded `cv2.dft`, quadrant-shifted spectrum, circular mask $D < D_0$, `YCrCb` luminance or grayscale mode) |
| 8 | **Morphological Operations** | `5` | `dilation`, `erosion`, `opening` $(A \ominus B) \oplus B$, `closing` $(A \oplus B) \ominus B$, `morphological_gradient` $(A \oplus B) - (A \ominus B)$ — configurable SE dimensions, shape, and anchor |
| 9 | **Segmentation & Compression** | `5` | `log_segmentation`, `threshold_segmentation`, `iterative_thresholding` ($T = 0.5(\mu_1 + \mu_2)$), `region_growing` (4-way + tolerance), `huffman_compression` (deterministic binary encode/decode, CRC32, $L_{avg}$/CR/RMSE/PSNR) |

> **Total:** **42 operations** (`4 + 5 + 3 + 5 + 8 + 6 + 1 + 5 + 5 = 42`), plus **4 standalone Editor Studio noise generators** (`Gaussian`, `Salt & Pepper`, `Uniform`, `Speckle`).

---

## Offline Bilingual License Plate OCR (ANPR)

The `anpr/` package implements a 9-stage local CPU inference pipeline using **integrated pre-trained ONNX models** (credited to their upstream maintainers; **not** trained from scratch in this repository). Weights are stored locally in `assets/models/anpr/` (`19.66 MB` total) and validated via **SHA-256 checksums** (`manifest.json`) prior to inference, with zero silent network downloads.

| Pre-Trained Model (Integrated) | Role in Pipeline | Upstream Source | Size | License |
|---|---|---|---:|---|
| `yolo-v9-t-384-license-plates-end2end.onnx` | License plate bounding-box detection | `ankandrew/open-image-models` | 7.41 MB | MIT (data CC BY 4.0) |
| `ch_PP-OCRv5_det_mobile.onnx` | In-plate text line detection (DBNet) | `RapidAI/RapidOCR` v3.10.0 | 4.60 MB | Apache-2.0 |
| `arabic_PP-OCRv5_rec_mobile.onnx` | Bilingual Arabic, Latin & digit CTC recognition (747-token vocab) | `RapidAI/RapidOCR` v3.10.0 | 7.65 MB | Apache-2.0 |

**Pipeline Highlights (`anpr/`):**
- Script detection (`ARABIC`, `LATIN`, `MIXED`, `UNKNOWN`) and visual-LTR-to-logical Arabic reordering.
- Non-destructive normalization preserving ambiguous glyphs (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`, `ح/ج`, `ت/ب`) and explicit abstention states (`ABSTAINED`, `UNREADABLE`).
- Selectable validation profiles (`Auto`, `Egyptian Arabic`, `International Latin`, `None`).
- Runtime model lookup priority (`anpr/model_manager.py`): `PIXELLAB_ANPR_MODELS_DIR` → `%LOCALAPPDATA%\PixelLab\models\anpr` → PyInstaller `_MEIPASS\assets\models\anpr` → `assets\models\anpr`.

See [ARABIC_PLATE_RECOGNITION.md](ARABIC_PLATE_RECOGNITION.md) for the complete 9-stage engineering specification and model provenance.

---

## System Architecture

```mermaid
flowchart TB
    Entry["main.py · PySide6 Desktop Entry<br/>HiDPI + Optical Dark Theme"] --> Window["ui/main_window.py<br/>Workspace Switcher + Ctrl+K Palette"]

    Window --> WS1["Dashboard Workspace<br/>42 Academic Ops · 9 Categories"]
    Window --> WS2["Editor Studio Workspace<br/>3-Column Canvas · History · 4 Noise Models"]
    Window --> WS3["Plate OCR Workspace<br/>Bilingual RTL/LTR ANPR UI"]

    WS1 --> State1["core/ImageState<br/>Validation · Unicode I/O"]
    WS2 --> State2["editor/EditorDocument<br/>Selection · Noise · 42-Op Adapter"]
    WS3 --> Pipeline["anpr/ANPRPipeline<br/>9-Stage Offline CPU Orchestrator"]

    WS1 & WS2 --> Factory["ui/pages/tool_factory.py<br/>Shared Parameters · Academic · Diagnostics"]
    Factory --> Ops["operations/<br/>42 Standalone Vision Modules<br/>OpenCV · NumPy · Matplotlib"]

    Pipeline --> ONNX["ONNX Runtime CPU + SHA-256 Manifest<br/>YOLOv9-T + PP-OCRv5 Det/Rec"]
```

### Repository Layout

```text
ImageProcessingToolbox/
├── main.py                       # Desktop application entry point
├── PixelLab.spec                 # PyInstaller --windowed --onedir specification
├── requirements.txt              # Runtime and pytest dependencies
├── anpr/                         # Isolated 9-stage offline Arabic/English ANPR pipeline
├── assets/
│   ├── branding/                 # App logo PNG, square icon PNG, multi-size ICO
│   └── models/anpr/              # Local ONNX weights + SHA-256 manifest + LICENSE_NOTICES.md
├── core/                         # Validation, Unicode-safe I/O, capabilities, ImageState
├── editor/                       # EditorDocument, selections, basic edits, 4 noise models, 42-op adapter
├── operations/                   # 42 standalone image processing modules across 9 categories
├── packaging/                    # Icon generator and Windows build/install/uninstall PowerShell scripts
├── ui/                           # PySide6 dark theme, widgets, tool_factory, Dashboard, Editor, Plate OCR
├── docs/                         # Banner, screenshots, lecture matrix, concepts guide, oral-defense Q&A
└── tests/                        # 28 pytest test files (173 test functions)
```

---

## Quick Start (Windows)

### Prerequisites
- **Windows 10 / 11** with **Python 3.10+** (verified on Python 3.11)

### 1. Install Dependencies & Launch

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### 2. Run the Test Suite (`28` pytest files · `173` test functions)

```powershell
python -m pytest -v
```

### 3. Build a Standalone Windows Executable from Source (Optional)

Pre-built `dist/` binaries are not committed to Git. To package `PixelLab.exe` locally:

```powershell
python -m pip install pyinstaller
python packaging\generate_icon.py
powershell -ExecutionPolicy Bypass -File packaging\build_pixel_lab.ps1
powershell -ExecutionPolicy Bypass -File packaging\install_pixel_lab.ps1
```

### Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Load image into active workspace (`Dashboard`, `Editor Studio`, or `Plate OCR`) |
| `Ctrl+K` | Open global Quick Tool Search palette across all 42 tools & workspaces |
| `F5` | Execute / recalculate active Dashboard operation or run `Plate OCR` |
| `Ctrl+S` | Export processed image, edited document, or OCR output |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo inside Editor Studio |
| `Escape` | Cancel active Editor preview, Crop frame, or Selection mask |
| `Ctrl+=` / `Ctrl+-` / `Ctrl+0` / `Ctrl+1` | Zoom In / Zoom Out / Fit to View / 1:1 Actual Size (Editor Studio) |
| `V`, `M`, `C`, `R`, `F`, `S`, `A`, `N`, `P`, `B` | Quick-switch Editor Studio tools (`N` = Noise, `B` = Before/After split) |

---

## Limitations & Honest Evaluation

> [!IMPORTANT]
> **Synthetic vs. Real-World ANPR Accuracy:** The repository's quantitative ANPR sanity check (**7/7 Arabic** and **8/8 English** exact matches, `CER = 0.0000`) was measured strictly on **controlled synthetic test plates** generated by `anpr/evaluation.py`. **Real-world street accuracy** under motion blur, sun glare, mud/wear, stylized fonts, or extreme oblique angles has **not** been benchmarked against a labeled real-world dataset.

- **General vs. Plate-Fine-Tuned Recognizer:** `arabic_PP-OCRv5_rec_mobile.onnx` is a general-purpose multilingual OCR model rather than a network fine-tuned exclusively on regional license plate fonts; visually similar glyphs (`ح`/`ج`/`خ`, `١`/`ا`, `٢`/`٣`) under degradation should be verified using the editable text box (which retains raw OCR output).
- **Unsigned Local Windows Builds:** Locally packaged `PixelLab.exe` bundles via PyInstaller are unsigned (no Authenticode certificate).

---

## Further Documentation

- [PROJECT_MAP.md](PROJECT_MAP.md) — C++ OpenCV source → Python module → GUI page mapping
- [ARABIC_PLATE_RECOGNITION.md](ARABIC_PLATE_RECOGNITION.md) — ANPR 9-stage architecture, ONNX provenance, and synthetic benchmark details
- [docs/LECTURE_COVERAGE_MATRIX.md](docs/LECTURE_COVERAGE_MATRIX.md) — University lecture & lab coverage mapping
- [docs/CONCEPTS_GUIDE.md](docs/CONCEPTS_GUIDE.md) — Mathematical formulas, kernels, and studio architecture
- [docs/DOCTOR_DEMO_GUIDE.md](docs/DOCTOR_DEMO_GUIDE.md) & [docs/DOCTOR_QUESTIONS_AND_ANSWERS.md](docs/DOCTOR_QUESTIONS_AND_ANSWERS.md) — Academic demo walkthrough and Q&A reference
- [assets/models/anpr/LICENSE_NOTICES.md](assets/models/anpr/LICENSE_NOTICES.md) — Third-party ONNX model licenses (MIT / Apache-2.0)
