# PixelLab | Doctor Demonstration Guide (W1&2 through W12)

Ordered live demonstration script for presenting PixelLab to the university doctor, mapped directly to all 11 CMPn332 / CMPN332 / CMP432 lecture PDFs.

## Quick Architecture Talking Points

- **42 Academic Operations across 9 Categories** (all 33 baseline tools preserved + 9 new lecture-completing operations).
- **3 Permanent Workspaces**:
  1. **Dashboard** — Independent academic exploration with Parameters, Academic (Formula / Concept / Parameters / Output), and Diagnostics tabs.
  2. **Editor Studio** — Single interactive zoom/pan canvas with non-destructive Preview, Apply/Cancel, Undo/Redo, Selection masking, Adjustments, Noise, and 100% pixel-exact parity with all 42 Dashboard operations.
  3. **Plate OCR** — Independent offline bilingual Arabic & English ANPR pipeline (`YOLOv9-T-384` + `PP-OCRv5`).

---

## Ordered 10-Minute Live Demo Sequence

### 1. Image Fundamentals & Pixel Inspection (W1&2, W3)
- **Open:** *Image Basics → Image Information*
- **Action:** Load a sample image and click directly on pixels in the viewer.
- **Verify & Highlight:**
  - Width × Height, Total Pixels, Channels/Color Space, Data Type/OpenCV Depth (`CV_8U = 0`), **Intensity Range `[min, max]`**, and **Dynamic Range (`max - min`)**.
  - Click-to-inspect updates `(row, col)` and reads explicit `(B, G, R)` or `Gray` intensity.
  - Mention W1&2/W3 theory (analog vs digital, sampling, quantization, Fig. 1.23/1.24) is preserved as documentation rather than fake tools.

### 2. Connectivity, Distances, Shortest m-Path & CCL (W4, W5)
- **Open:** *Image Basics → Connectivity & Labeling (W4)*
- **Action:** Click **Verify Lecture W5 Example (5×8, V={26..89})** and also run CCL on the active image.
- **Expected Numerical Output (W5 pp. 1–2):**
  - 4-Connectivity CCL: **1 merged component** (`L1 = L2`, 13 foreground pixels).
  - Chessboard `D8((2,0), (0,2)) = 2`, City Block `D4((1,2), (3,3)) = 3`, Euclidean `De((3,2), (2,5)) = 3.16`.
  - Shortest m-path: `Dm((2,0),(0,2))` = **`Not Possible`**, `Dm((1,1),(2,3))` = **length 3** (`[(1,1), (2,1), (2,2), (2,3)]`).
- **Formula Talking Point:** Diagonal neighbors are m-adjacent **only** when their common 4-neighborhood contains no pixel in `V`.

### 3. Geometric Transformations (W5)
- **Open:** *Geometric Transformations → Rotation* or *Skewing (3-Point Affine)*
- **Highlight:** Manual trigonometric rotation matrix and 3-point affine linear solver preserved without duplicates.

### 4. Histogram Equalization & Piecewise Contrast Stretching (W6)
- **Open:** *Histogram Processing → Contrast Stretching (Piecewise)*
- **Action:** Click **Lecture W6 Preset (L=8, 3,5→2,6)**.
- **Expected Output (W6 pp. 1–3):**
  - Slopes: `α = 0.6667`, `β = 2.0000`, `γ = 0.5000`.
  - Discrete LUT: `[0, 1, 1, 2, 4, 6, 7, 7]` (exact match to W6 p. 3 output matrix `[[4,2,6,1],[2,7,4,7],[1,1,7,6],[7,7,4,1]]`).
  - Input vs. Stretched histograms displayed side-by-side.

### 5. Intensity Transformations & Bit-Plane Reconstruction (W7)
- **Open:** *Intensity Transformations → Bit Plane Slicing*
- **Action:** Show single bit plane (`mask = 64`, Bit 6), then enable **Bit-Plane Reconstruction Mode** with Bits 4–7 checked to show visual compression using the 4 MSBs.
- **Also show:** *Gray Level Slicing* (both **Preserve** and **Suppress to constant C** modes).

### 6. Low-Pass Kernels & Border Handling (W8)
- **Open:** *Smoothing Filters → Traditional Filter (3×3 / 9)* (and *Gaussian 3×3 / 16*)
- **Action:** Switch **Border Handling** between **Ignore (Preserve Border)**, **Reflection (Mirror)**, and **Null (Zero Padding)**.
- **Talking Point:** All 5 exact lecture kernels (`/9`, `/16`, `/21`, `/81`, `/25`) plus Median/Min/Max support all 3 W8 border modes.

### 7. Complete 6-Stage Sobel Edge Pipeline (W9)
- **Open:** *Edge Detection → Sobel Gradient Pipeline (6-Stage)*
- **Action:** Inspect the stage tabs: **Gx & Gy Derivatives** and **Magnitude & Thresholded**, and check the Diagnostics tab showing signed `CV_32F` `Gx`/`Gy` min/max ranges (never prematurely clipped to `uint8`).
- **Formula:** `M = sqrt(Gx² + Gy²)`, min-max normalized to `0..255`, then binary thresholded.

### 8. Frequency Domain DFT Ideal Low-Pass Filter (W10)
- **Open:** *Frequency Domain → Ideal Low-Pass Filter (DFT)*
- **Action:** Inspect the **Padded Input**, **DFT Spectra (Before vs. Centered)**, and **Mask & Filtered Spectrum** tabs, then drag cutoff radius `D0` interactively (reusing cached forward DFT).

### 9. Morphology: Anchor, Opening, Closing & Gradient (W11)
- **Open:** *Morphological Operations → Morphological Gradient* (and *Opening* / *Closing*)
- **Action:** Adjust **SE Width/Height**, **SE Shape**, and non-centered **Anchor X/Y** (highlighted in amber on the SE preview grid).
- **Talking Point:** Explain **Fit** (Erosion), **Hit** (Dilation), **Miss**, Opening `(A ⊖ B) ⊕ B`, Closing `(A ⊕ B) ⊖ B`, and Gradient `(A ⊕ B) - (A ⊖ B)`.

### 10. Segmentation & Real Huffman Compression Workbench (W12)
- **Open:** *Segmentation → Iterative Global Thresholding* → show automatic convergence `T = 0.5·(μ1 + μ2)` and per-iteration history.
- **Open:** *Segmentation → Region Growing* → click a seed pixel on the image, show 4-way connectivity default and `|candidate − seed| ≤ T` rule.
- **Open:** *Segmentation → Huffman Compression Workbench*:
  - Click **Verify Lecture W12 Example (L_avg = 2.2, CR ≈ 3.63)** -> confirms exact counts `{10:36, 50:90, 75:54, 100:270, 180:90, 200:360}`, `L_avg = 2.2000 bits/symbol`, `CR_theoretical = 3.6364×`, `RMSE = 0.0000`, `PSNR = ∞`.
  - Run on the active image -> real serialized `PXHF` binary bitstream with CRC32 validation and exact lossless reconstruction.
  - Optionally switch to **Educational Quantization Extension** (clearly labeled as an educational extension, not lecture-specified Huffman lossy) to contrast non-zero `RMSE` and finite `PSNR`.

### 11. Editor Studio Parity & Plate OCR (Bonus Showcase)
- Switch to **Editor Studio** → open any new operation (e.g., *Contrast Stretching* or *Morphological Gradient*) from the left sidebar → demonstrate non-destructive **Preview**, **Apply**, **Undo/Redo**, and zoom/pan.
- Switch to **Plate OCR** → confirm the independent bilingual Arabic & English ANPR workspace remains intact.
