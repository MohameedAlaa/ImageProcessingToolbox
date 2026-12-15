# PixelLab Concepts Guide

Concise academic reference for all 33 Toolbox image processing operations implemented in PixelLab (covering all 18 Digital Image Processing Labs in `Image_Processing_Labs_Results.pdf`, plus Editor Studio's isolated 25-op workspace).

> For live code navigation, `PX:` VS Code search tags, GUI-to-algorithm execution tracing, and oral defense Q&A, see [docs/CODE_DISCUSSION_INDEX.md](CODE_DISCUSSION_INDEX.md).

---

## 1. Image Basics

### Image Information (`operations/basics/image_info.py`)
- **Concept**: Digital images are stored as 2D arrays `(rows, cols)` for grayscale or 3D arrays `(rows, cols, channels)` in BGR order for OpenCV color images.
- **Metrics**: Width (`cols`), Height (`rows`), Total Pixels (`rows × cols`), Storage Bytes (`size_bytes`), Channels (`1`, `3`, or `4`), Data Type / Bit Depth (`uint8` / 8-bit) and OpenCV Depth (`CV_8U=0` .. `CV_64F=6`), and pixel values at `(0, 0)` or `(row, col)`.

### BGR to Grayscale Conversion (`operations/basics/grayscale_conversion.py`)
- **Concept**: Reduces a 3-channel BGR color image to a single luminance channel using `cv2.COLOR_BGR2GRAY`.
- **Formula**: `Y = 0.299·R + 0.587·G + 0.114·B`.
- **Default Save Filename**: `gray_image.jpg`.

### Minimum & Maximum Intensity (`operations/basics/min_max_intensity.py`)
- **Concept**: Converts the image to grayscale first, then scans all pixel intensities to determine the darkest (`min`) and brightest (`max`) values, coordinates, and `dynamic_range = max - min`.

---

## 2. Geometric Transformations

### Translation (`operations/geometry/translation.py`)
- **Matrix**: `[[1, 0, Tx], [0, 1, Ty]]` applied via `cv2.warpAffine`.
- **Defaults**: `Tx = 50`, `Ty = 50`.

### Rotation (`operations/geometry/rotation.py`)
- **Concept**: Rotates around `(cols / 2, rows / 2)` using a manually constructed 2×3 matrix (without `cv2.getRotationMatrix2D`):
  `angle = angle_deg · π / 180`, `α = scale · cos(angle)`, `β = scale · sin(angle)`,
  `M = [[α, β, (1 - α)·cx - β·cy], [-β, α, β·cx + (1 - α)·cy]]`.
- **Defaults**: `angle = 45°`, `scale = 1.0`.

### Flipping (`operations/geometry/flipping.py`)
- **Concept**: Spatial reflection via `cv2.flip(image, flip_code)`.
- **Parameters**: `0` (X-axis), `1` (Y-axis), `-1` (both axes).

### Scaling (`operations/geometry/scaling.py`)
- **Academic Mode (default, C++ original)**: Crops the top-left quadrant `[0 : rows // 2, 0 : cols // 2]` and enlarges it by fixed `2.0×` using Nearest Neighbor interpolation (`cv2.INTER_NEAREST`).
- **Custom Mode**: Scales the full image with independent `scale_x` and `scale_y` factors in `[0.25, 4.0]` (with optional aspect-ratio lock in the GUI) using `cv2.INTER_NEAREST`.
- **ROI Zoom Mode (Lab 04, `zoom_image`)**: Crops the top-left ROI `[0 : rows // roi_div_y, 0 : cols // roi_div_x]` and resizes by `(scale_x, scale_y)` with `cv2.INTER_NEAREST`.

### Skewing (`operations/geometry/skewing.py`)
- **Concept**: Solves two 3×3 linear systems (`A·px = bx`, `A·py = by`) from three non-collinear point correspondences:
  `src = [(0, 0), (W - 1, 0), (offset, H - 1)]`, `dst = [(0, 0), (W - 1, 0), (0, H - 1)]`.
- **Default**: `skew_offset = 30.0`.

---

## 3. Histogram Processing

### Histogram Calculation (`operations/histogram/histogram_calculation.py`)
- **Formula**: `h[g] = #{(r, c) : Gray[r, c] = g}` for `g ∈ {0, ..., 255}`.
- **Bright Object Detection (`detect_object(image, threshold=150)`, Lab 05)**: Highlights pixels `>= threshold` to `255` while preserving pixels `< threshold` at their original grayscale intensities.

### Histogram Equalization (`operations/histogram/histogram_equalization.py`)
- **Classic Global HE (`mode="classic"`, original `main (4).cpp`)**: Flattens and stretches intensity contrast across `0..255` via whole-image Cumulative Distribution Function (CDF) mapping (`cv2.equalizeHist`). Can over-stretch uniform backgrounds and amplify noise in large flat regions.
- **Adaptive Histogram Equalization (AHE)**: Computes equalization locally over sub-tiles, improving local detail but amplifying uniform-tile noise if unconstrained.
- **CLAHE (`mode="clahe"`, Contrast Limited Adaptive Histogram Equalization)**: Clips each local `tile_grid_size × tile_grid_size` (default `8 × 8`, range `2..32`) histogram at `clip_limit` (default `2.0`, range `0.5..40.0`), redistributes excess counts uniformly, and applies bilinear interpolation across tile boundaries (`cv2.createCLAHE`).
- **Grayscale vs. Color Luminance Equalization**:
  - **Grayscale (`ndim == 2` or `preserve_color=False`)**: Equalizes the single intensity plane directly (`gray -> equalized`).
  - **Color (`preserve_color=True`)**: Equalizing independent R, G, B channels alters channel ratios and introduces severe hue shifts. Converting `BGR -> YCrCb`, equalizing only the `Y` luminance channel, and converting `(Y_eq, Cr, Cb) -> BGR` enhances brightness and local contrast while preserving natural color chrominance.

---

## 4. Intensity Transformations

### Negative (`operations/intensity/negative.py`)
- **Formula**: `Output = 255 - Input`.

### Logarithmic (`operations/intensity/logarithmic.py`)
- **Formula**: `Output = normalize(log(Input + 1), 0, 255, NORM_MINMAX)`.

### Power / Gamma (`operations/intensity/power_gamma.py`)
- **Formula**: `Output = normalize(Input ^ exponent, 0, 255, NORM_MINMAX)`.
- **Default**: `exponent = 1.5` (with Lab 09 quick presets `0.5`, `1.0`, `1.5`, `2.0`).

### Bit Plane Slicing (`operations/intensity/bit_plane_slicing.py`)
- **Formula**: `Output = 255 if (Input & mask) != 0 else 0`.
- **Default**: `mask = 64` (bit plane 6).

### Gray Level Slicing (`operations/intensity/gray_level_slicing.py`)
- **Formula (Preserve mode, default)**: `Output = 255 if (A < Input < B) else Input` (strict inequalities).
- **Formula (Suppress mode)**: `Output = 255 if (A < Input < B) else C` (default `C = 0`).
- **Defaults**: `lower = 100`, `upper = 200` (with Legacy preset `130–200`).

---

## 5. Smoothing Filters

All five linear filters use `cv2.filter2D` with high-precision `float64` kernels matching the exact C++ / Lab 12 kernels and divisors (`np.sum(KERNEL) == 1.0`, symmetric horizontally, vertically, and under 90° rotation, with `validate_image` rejecting non-numeric/unsupported dtypes and non-finite floats):

- **Traditional Filter** (`operations/smoothing/traditional_filter.py`): 3×3 all-ones, **Divisor = 9**.
- **Gaussian Filter** (`operations/smoothing/gaussian_filter.py`, Lab 12): 3×3 weighted kernel `[[1,2,1],[2,4,2],[1,2,1]]`, **Divisor = 16**.
- **Pyramidal Filter** (`operations/smoothing/pyramidal_filter.py`): 5×5 `[[1,2,3,2,1],[2,4,6,4,2],[3,6,9,6,3],[2,4,6,4,2],[1,2,3,2,1]]`, **Divisor = 81**.
- **Circular Filter** (`operations/smoothing/circular_filter.py`): 5×5 disk with zeroed corners, **Divisor = 21**.
- **Cone Filter** (`operations/smoothing/cone_filter.py`): 5×5 `[[0,0,1,0,0],[0,2,2,2,0],[1,2,5,2,1],[0,2,2,2,0],[0,0,1,0,0]]`, **Divisor = 25**.
- **Order Statistics Filters (Lab 15, shared `operations/smoothing/order_statistics.py` `sorted_window`)**:
  - **Median Filter** (`operations/smoothing/median_filter.py`): Defaults to Lab 15 **Academic Manual** (`ksize = 3`, border pixels preserved) via `sorted_window(img, r, c, offset)`, with Legacy OpenCV `cv2.medianBlur(ksize=7)` preset and **Extended Color Mode** option.
  - **Min Filter** (`operations/smoothing/min_filter.py`): Picks `sorted_window(...)[0]` (`ksize = 3` default, borders preserved) to remove bright salt specks.
  - **Max Filter** (`operations/smoothing/max_filter.py`): Picks `sorted_window(...)[-1]` (`ksize = 3` default, borders preserved) to remove dark pepper specks.

---

## 6. Edge Detection

All edge detectors convert to grayscale and convolve in signed `cv2.CV_32F` so negative responses are never truncated prior to visualization:

- **Laplacian** (`operations/edges/laplacian.py`): `[[1,1,1],[1,-8,1],[1,1,1]]`.
- **Horizontal Sobel `Gy`** (`operations/edges/sobel_horizontal.py`): `[[-1,-2,-1],[0,0,0],[1,2,1]]`.
- **Vertical Sobel `Gx`** (`operations/edges/sobel_vertical.py`): `[[-1,0,1],[-2,0,2],[-1,0,1]]`.
- **Diagonal Edge `GD`** (`operations/edges/diagonal_edge.py`): `[[2,1,0],[1,0,-1],[0,-1,-2]]`.
- **Combined Edges** (`operations/edges/combined_edges.py`): Equal-weight combination (`1.0 · |Gy| + 1.0 · |Gx| + 1.0 · |GD|`) normalized to `0..255`.

---

## 7. Frequency Domain

### Ideal Circular Low-Pass Filter (DFT) (`operations/frequency_domain/ideal_low_pass.py`)
1. **Color Preservation via YCrCb Luminance (`preserve_color=True`, default):** For BGR/BGRA images, PixelLab converts `BGR -> YCrCb`, runs the padded 2D DFT / mask / IDFT strictly on the `Y` luminance channel, and reconstructs `(Y_filtered, Cr, Cb) -> BGR` (preserving any alpha channel unchanged). Thus spatial color output preserves hue and saturation without channel distortion while FFT magnitude spectra and masks remain 2D grayscale frequency plots. Unchecking **Preserve Color via YCrCb Luminance** (`preserve_color=False`) executes the exact grayscale `ideal_low_pass_dft.cpp` pipeline.
2. **Discrete Fourier Transform (DFT):** Transforms spatial luminance intensities $f(x, y)$ into the 2D frequency domain $F(u, v)$ via `cv2.dft` after computing optimal even dimensions (`cv2.getOptimalDFTSize`, incremented if odd) and copying normalized `[0, 1]` float32 intensities into a zero-padded matrix.
3. **Complex Frequency Representation:** Stored as a 2-channel float32 matrix `(Real, Imaginary)` containing both cosine and sine basis coefficients.
4. **Magnitude Spectrum (`DFTSHOW`):** Combines complex planes via `Magnitude = sqrt(Real² + Imaginary²)` (`cv2.magnitude`).
5. **Logarithmic Spectrum Visualization:** Compresses extreme DC peaks using `log(Magnitude + 1)` (the `+1` avoids `log(0)`) normalized to `[0, 1]` before and after shifting.
6. **Quadrant Shifting (`swap_quadrants`):** Swaps `Q0 ↔ Q3` and `Q1 ↔ Q2` on even dimensions so the zero-frequency (DC) component sits at `(rows/2, cols/2)` during filtering, and swaps back prior to IDFT.
7. **Ideal Circular Low-Pass Mask:** Computes Euclidean distance `D(u, v) = sqrt((u - M/2)² + (v - N/2)²)` and applies strict inequality `H(u, v) = 1.0` if `D(u, v) < D0`, else `0.0`, multiplying both real and imaginary planes equally.
8. **Cutoff Frequency `D0`:** Defaults to `30` (`min(30, max_radius)`), bounded to `[0, max(1, min(M, N) // 2)]`. Smaller `D0` removes more high frequencies (stronger blur, stronger sharp-cutoff Gibbs ringing); larger `D0` preserves sharper detail. Forward DFT is cached so changing `D0` only rebuilds `H` and runs IDFT.
9. **Inverse DFT:** Calls `cv2.idft(..., cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)` to return real spatial values.
10. **Normalization:** Rescales reconstructed intensities to `[0, 1]` (`NORM_MINMAX`, guarded when flat) and converts to `uint8` `[0, 255]`.
11. **Output Cropping:** Crops the padded `(M, N)` reconstructed spatial image back to original source `(rows, cols)` so saved/displayed output aligns cleanly with the input image.

---

## 8. Morphological Operations (`02_median_dilation_erosion.cpp`)

- **Shared Pipeline (`operations/morphology/structuring_element.py`):** Converts color inputs to 2D `uint8` grayscale, applies `cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)` with Lab 16/17 default `T = 128` (and Legacy Demo preset `T = 50`), and constructs `SE = np.ones((9, 9), dtype=np.uint8)`. Optional custom dimensions (`1..21` in GUI), `ellipse`/`cross` shapes, and **Extended Grayscale Morphology** remain supported.
- **Morphological Dilation (`operations/morphology/dilation.py`, Lab 17):** `(B ⊕ SE)(y, x) = max_{(i,j) ∈ SE} B(y+i, x+j)`. Expands white foreground boundaries (`+4 px` per side for `9×9` SE).
- **Morphological Erosion (`operations/morphology/erosion.py`, Lab 16):** `(B ⊖ SE)(y, x) = min_{(i,j) ∈ SE} B(y+i, x+j)`. Shrinks white foreground boundaries (`-4 px` per side for `9×9` SE) and removes isolated small specks (`< 9×9`).

---

## 9. Segmentation (`01_edge_threshold_segmentation.cpp`)

- **LoG Edge-Based Segmentation (`operations/segmentation/log_segmentation.py`):** Convolves grayscale intensities with the exact 5×5 Laplacian-of-Gaussian kernel (`[[0,0,-1,0,0],[0,-1,-2,-1,0],[-1,-2,16,-2,-1],[0,-1,-2,-1,0],[0,0,-1,0,0]]`, `sum = 0`).
  - **Academic Reference Mode (default):** Matches C++ `filter2D(src, dstL, CV_8UC1, kernel_LOG)` + `cv2.normalize(dstL, dstL, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)`. Note carefully that `CV_8UC1` saturates negative convolution lobes to `0`, and that the reference computes an edge-response map rather than labeled connected-component regions.
  - **Signed Polarity View (`CV_32F`):** Convolves in signed 32-bit float and maps `0 -> 128` mid-gray so negative (`1..127`) and positive (`129..255`) zero-crossing lobes remain distinct.
- **Threshold-Based Segmentation (`operations/segmentation/threshold_segmentation.py`):** Global binarization `dst(y, x) = 255 if gray(y, x) > threshold else 0` via `cv2.threshold(..., cv2.THRESH_BINARY)`. Lab 18 default `threshold = 128` across `0..255` (with Legacy Demo preset `T = 100` in `0..200`).

---

## 10. Input Capability Matrix (All 33 Operations)

All 33 tools integrate with `core/capabilities.py` (`PX:CORE:CAPABILITIES`) and `InputModeBar` (`PX:GUI:INPUT_MODE_BAR`) so users can switch between RGB and Grayscale inputs non-destructively or inspect explicit luminance conversion notices:

| Operation | RGB Support | Grayscale Support | Required Input | Conversion Behavior |
|---|---|---|---|---|
| Image Information | Native | Native | RGB or Grayscale | No conversion; reads B/G/R channels for RGB or scalar intensity for Grayscale. |
| Grayscale Conversion | Primary (RGB → Gray) | Pass-through copy | RGB recommended (Grayscale accepted) | Converts BGR to luminance (`Y = 0.299R + 0.587G + 0.114B`); returns defensive copy if already Grayscale. |
| Min & Max Intensity | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale via `ensure_grayscale` before scanning global min/max intensities. |
| Translation | Native | Native | RGB or Grayscale | No conversion; warps all color or grayscale channels identically via `cv2.warpAffine`. |
| Rotation | Native | Native | RGB or Grayscale | No conversion; rotates RGB or Grayscale around center with identical channel structure. |
| Flipping | Native | Native | RGB or Grayscale | No conversion; mirrors RGB or Grayscale pixels directly via `cv2.flip`. |
| Scaling (2x Nearest) | Native | Native | RGB or Grayscale | No conversion; resizes RGB or Grayscale with `INTER_NEAREST` in Academic, Custom, or ROI Zoom mode. |
| Skewing (3-Point Affine) | Native | Native | RGB or Grayscale | No conversion; solves 3-point affine system and warps RGB or Grayscale directly. |
| Histogram Calculation | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale luminance before counting `0..255` intensity bins. |
| Histogram Equalization | Native (`YCrCb` luminance) | Native | RGB or Grayscale | When `Preserve Color` is enabled, equalizes `Y` luminance in `YCrCb` and preserves `Cr`/`Cb`; uncheck for grayscale mode. |
| Image Negative | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before applying `s = 255 - r`. |
| Logarithmic | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before applying `log(r + 1)` normalization. |
| Power (`x^1.5`) | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before applying `r ^ exponent` normalization. |
| Bit Plane Slicing | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D 8-bit Grayscale before extracting binary bit plane. |
| Gray Level Slicing | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before applying strict `(lower, upper)` intensity band. |
| Traditional (`3×3 / 9`) | Native | Native | RGB or Grayscale | No conversion; convolves every channel of RGB or Grayscale via `cv2.filter2D`. |
| Gaussian (`3×3 / 16`) | Native | Native | RGB or Grayscale | No conversion; convolves every channel with `3×3` Gaussian weights via `cv2.filter2D`. |
| Pyramidal (`5×5 / 81`) | Native | Native | RGB or Grayscale | No conversion; convolves every channel of RGB or Grayscale with `5×5` pyramidal weights. |
| Circular (`5×5 / 21`) | Native | Native | RGB or Grayscale | No conversion; convolves every channel of RGB or Grayscale with `5×5` disk kernel. |
| Cone (`5×5 / 25`) | Native | Native | RGB or Grayscale | No conversion; convolves every channel of RGB or Grayscale with `5×5` cone kernel. |
| Laplacian | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before signed `CV_32F` Laplacian convolution. |
| Horizontal Sobel (`Gy`) | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before signed `CV_32F` `Gy` gradient filtering. |
| Vertical Sobel (`Gx`) | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before signed `CV_32F` `Gx` gradient filtering. |
| Diagonal Edge (`GD`) | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before signed `CV_32F` `GD` gradient filtering. |
| Combined Edges | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before summing `|Gy| + |Gx| + |GD|`. |
| Ideal Low-Pass Filter (DFT) | Native (`YCrCb` luminance) | Native | RGB or Grayscale | By default (`preserve_color=True`), filters `Y` luminance in `YCrCb` and preserves `Cr`/`Cb` hues while spectra stay 2D grayscale; uncheck for Academic Grayscale. |
| Median Filter (`3×3`) | Academic Grayscale default (Extended Color optional) | Native | Grayscale (Extended Color optional) | Academic Manual converts RGB to Grayscale (`sorted_window`, borders preserved); optional Legacy OpenCV `7×7` or Extended Color Mode. |
| Min Filter (`3×3`) | Academic Grayscale default (Extended Color optional) | Native | Grayscale (Extended Color optional) | Academic default converts RGB to Grayscale before `sorted_window(...)[0]` (`3×3`, borders preserved); Extended Color optional. |
| Max Filter (`3×3`) | Academic Grayscale default (Extended Color optional) | Native | Grayscale (Extended Color optional) | Academic default converts RGB to Grayscale before `sorted_window(...)[-1]` (`3×3`, borders preserved); Extended Color optional. |
| Dilation | Auto-converted to Grayscale → Binary | Native (thresholded at `T=128`) | Grayscale (luminance → binary) | Explicitly converts RGB to 2D Grayscale, applies `THRESH_BINARY (T=128)`, then dilates with `9×9` `CV_8U` ones SE. |
| Erosion | Auto-converted to Grayscale → Binary | Native (thresholded at `T=128`) | Grayscale (luminance → binary) | Explicitly converts RGB to 2D Grayscale, applies `THRESH_BINARY (T=128)`, then erodes with `9×9` `CV_8U` ones SE. |
| LoG Edge-Based Segmentation | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before applying the `5×5` LoG kernel (`sum=0`, `center=+16`). |
| Threshold-Based Segmentation | Auto-converted to Grayscale | Native | Grayscale (luminance) | Explicitly converts RGB to 2D Grayscale before global strict binary thresholding (`pixel > T -> 255 else 0`). |

---

## 11. Studio Viewer Scaling, Clean Input Bar & Auto Run Architecture

- **True-Scale HiDPI Image Viewer (`ui/widgets/image_viewer.py`):** Uses `QStackedLayout` (placeholder vs full-bleed `QLabel`) with HiDPI `devicePixelRatioF()` scaling so images smaller than the viewer pane (`<=` viewport, e.g. `474×421`) render at **`100%` native size** instead of shrinking, larger images scale cleanly inside the frame while preserving aspect ratio, and tiny grid images (`< 200 px`) magnify crisply up to `4×`.
- **Clean Input Toolbar (`ui/widgets/input_mode_bar.py`):** Exposes **`Open Image`** alongside non-destructive **`RGB`** / **`Grayscale`** mode switching (`core/image_state.py`), with deterministic sample generators isolated in `core/sample_images.py` for automated verification.
- **Consistent Auto Run & Lazy Per-Tool Cache (`ui/pages/base_tool_page.py`):** `Auto Run` is enabled globally by default (`ImageState.auto_run_enabled`). Each tool executes lazily only when opened (never blocking Dashboard loads or unrelated pages), debounces rapid parameter edits (`60 ms`), caches results by `(revision, input_mode, tool_id, params_signature)` for instant revisit reuse, keeps forward DFT spectra cached across `D0` slider changes, and switches smoothly to a primary **`Run Now`** button whenever `Auto Run` is unchecked.

---

## 12. Editor Studio Workspace, Contextual UX & Selection Compatibility

**Editor Studio** (`ui/pages/editor_page.py` + `editor/`) is an independent non-destructive workspace alongside the 33-tool academic Toolbox, providing **full 33-operation Dashboard feature parity across all 9 categories** plus Editor-specific geometry, Light & Color adjustments, and standalone Noise synthesis:

- **Strict State Isolation & Memory-Bounded History:** `EditorDocument` (`editor/document.py`) stores its own read-only `_original_image`, Undo/Redo stack (`MAX_HISTORY = 30`, `MAX_HISTORY_BYTES = 512 MB`), `jump_to_history(index)`, uncommitted live preview buffer, and image-coordinate `SelectionState` independently of Dashboard's `ImageState` and ANPR state. Embedded Classic Processing tool pages bind exclusively to Editor's private `EditorStudioPage._op_image_state` (never touching `MainWindow.image_state`). Transfer between workspaces occurs only on explicit **`Open in Editor`** or **`Send to Toolbox`** actions.
- **Three-Column Single-Canvas Layout & Contextual Routing:** A permanent 3-workspace switcher in `MainWindow` transitions the left sidebar to Editor's tool sections (`Canvas`: Pan, Selection; `Geometry`: Crop, Rotate, Flip, Resize; `Adjustments`: Light & Color; `Effects`: Noise) plus all 9 expandable Dashboard-identical **`Classic Processing`** categories (`33` operations: `[3, 5, 2, 5, 8, 5, 1, 2, 2]`). Every tool — Canvas, Geometry, Light & Color, Noise, and all 33 Classic Processing operations — previews and edits directly on **one central interactive `EditorCanvas`** (with draggable `Before/After` comparison against the committed working image or original image). The persistent collapsible Right Inspector switches cleanly between `Tool` / `Adjust` / `History` tabs for canvas tools and the authentic Dashboard `Parameters` / `Academic` / `Diagnostics` tabs (lazily instantiated via `ui/pages/tool_factory.py`) plus an on-demand collapsible **Intermediate Stages** drawer (Binary Input, DFT spectra/mask, Luminance Histograms) for Classic Processing operations. Crop supports `Free`, `1:1`, `4:3`, `16:9`, and `Original` presets, and `Geometry → Flip` offers quick Horizontal, Vertical, and Both Axes (180°) mirroring.
- **Dedicated Noise Synthesis (`editor/noise.py`):** Implements four vectorized NumPy models using `numpy.random.Generator` (leaving global `np.random` untouched) across `uint8`, `uint16`, `float32`, and `float64` with byte-exact BGRA alpha preservation and selection mask compositing:
  - **Gaussian:** $I_{\text{out}}(x, y) = I(x, y) + \mathcal{N}(\mu, \sigma^2)$ with $\mu \in [-100, 100]$, $\sigma \ge 0$ (`0.0..128.0`), default $\mu=0.0, \sigma=20.0$.
  - **Salt & Pepper:** Pixel-level aligned impulse replacement ($P(\text{salt}) = d \cdot r_{\text{salt}}$, $P(\text{pepper}) = d \cdot (1 - r_{\text{salt}})$) with `density` $d \in [0, 1]$ (`0.05` default) and `salt_ratio` $r_{\text{salt}} \in [0, 1]$ (`0.50` default).
  - **Uniform:** $I_{\text{out}}(x, y) = I(x, y) + U(a, b)$ with validated $a \le b$ (`-25.0..25.0` default).
  - **Speckle:** $I_{\text{out}}(x, y) = I(x, y) + I(x, y) \cdot \mathcal{N}(0, \sigma^2)$ with dimensionless multiplicative $\sigma \ge 0$ (`0.20` default), leaving zero-intensity pixels unchanged.
  - Previews always compute from `document.get_working_image()` with a stable preview seed (never accumulating noise across parameter drags), expose `New Random Sample`, commit the exact displayed preview via `EditorDocument`, and run on `QThreadPool` (`>= 1 MP`) with stale-token cancellation. Noise stays outside the 33-operation academic Toolbox.
- **LUT-Accelerated Light & Color Pipeline (`editor/basic_edits.py`):** Evaluates **Light** (`brightness`, `exposure`, `contrast`, `gamma`) and **Color** (`saturation`, `vibrance`, `hue`, `temperature`, `tint`) in 256-entry `cv2.LUT` passes (`13.3 ms` at `1267×660` RGB) while preserving BGRA alpha and grayscale invariants.
- **Unified Classic Processing Sidebar & Zero-Duplication 33-Op Parity (`editor/operation_adapter.py` + `ui/pages/tool_factory.py`):** Editor's left sidebar presents all 9 Dashboard categories in canonical order (`EDITOR_DASHBOARD_CATEGORIES`, `[3, 5, 2, 5, 8, 5, 1, 2, 2]` = all `33` operations), unified multi-word search auto-expanding matches while preserving pre-search state, and direct selection routing any Classic operation to its authentic Dashboard `BaseToolPage` inside Editor's `mode_stack` (preserving BGRA alpha and selection mask compositing on preview and Apply).
- **Full Image vs. Selected Region Classification (`33` Operations):**
  - **25 Operations Support Both Full Image & Selected Region** (`rect` / `ellipse`, movable/resizable, invert, Gaussian feather `0..40 px`): `grayscale_conversion`, `histogram_equalization`, `negative`, `logarithmic`, `power_gamma`, `bit_plane_slicing`, `gray_level_slicing`, `traditional_filter`, `gaussian_filter`, `pyramidal_filter`, `circular_filter`, `cone_filter`, `median_filter`, `min_filter`, `max_filter`, `laplacian`, `sobel_horizontal`, `sobel_vertical`, `diagonal_edge`, `combined_edges`, `ideal_low_pass_dft`, `dilation`, `erosion`, `log_segmentation`, `threshold_segmentation`.
  - **8 Operations Require Full Image Only** (selection disabled with explicit explanation): global analysis (`image_info`, `min_max_intensity`, `histogram_calculation`) and global geometric coordinate/canvas warps (`translation`, `rotation`, `flipping`, `scaling`, `skewing`).

---

## 13. Applied AI Appendix: Bilingual Vehicle License Plate Recognition (`Plate OCR` / `anpr/`)

Separated cleanly from Sections 1–9 (the 18 academic Labs), PixelLab includes an offline **Plate OCR** workspace (`anpr/` + `ui/pages/plate_recognition_page.py`) for bilingual Arabic and English recognition:

1. **License Plate Detection (`anpr/detector.py`)**: `YoloV9OnnxPlateDetector` runs `yolo-v9-t-384-license-plates-end2end.onnx` (`384×384` letterboxed RGB tensor, `[N, 7]` detections) on ONNX Runtime CPU to localize one or more plate bounding boxes without relying on generic vehicle detectors.
2. **Plate Extraction & Conditional Perspective (`anpr/extractor.py`, `anpr/perspective.py`)**: Extracts crops with a safe `4%` boundary-clamped margin and checks for quadrilateral perspective skew (`cv2.getPerspectiveTransform`) or Hough-line tilt (`cv2.warpAffine`), leaving already-aligned plates untouched.
3. **Adaptive Preprocessing & Header Separation (`anpr/preprocessor.py`)**: Produces upscaled, YCrCb CLAHE + bilateral-denoised, morphological illumination-normalized, and Egyptian top-header-stripped variants while keeping the original crop unchanged.
4. **DBNet Text Localization & Arabic CTC OCR (`anpr/ocr_engine.py`)**: `ch_PP-OCRv5_det_mobile.onnx` locates text regions inside the plate via pure OpenCV contour unclipping, filters top `"مصر"`/`"EGYPT"` header regions, and runs `arabic_PP-OCRv5_rec_mobile.onnx` (747-token CTC dictionary). `visual_ltr_to_logical()` converts visual left-to-right CTC Arabic runs and right-to-left Arabic letter boxes into logical Unicode order while retaining character-level softmax probabilities.
5. **Normalization & Format Validation (`anpr/normalizer.py`, `anpr/validator.py`)**: Separates raw OCR output from NFC normalization, digit mapping (`٠-٩` / `۰-۹` <-> `0-9`), and configurable Egyptian plate rules (Cairo `3d+3l`, Giza `4d+2l`, Governorates `4d+3l`, 17-letter restricted alphabet) without ever mutating recognized Arabic letters.



