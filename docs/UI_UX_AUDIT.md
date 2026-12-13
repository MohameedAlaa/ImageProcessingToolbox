# PixelLab Studio — UI/UX Audit & Visual Verification Report

## 1. Baseline UI/UX Problems Identified (Before Redesign)

1. **Brand / Accent Mismatch:** The earlier interface used an arbitrary cyan (`#22D3EE`) / amber (`#F59E0B`) accent scheme rather than the official PixelLab logo blue pixel (`#2860E8`) and charcoal `#111318`.
2. **Below-the-Fold Parameter & Formula Placement:** `BaseToolPage` stacked `Parameters & Diagnostics` and `Academic Concept & Formula` in a bottom row beneath the image viewers, forcing vertical scrolling on smaller displays (`1180 × 740`, `1366 × 768`) to tune parameters while comparing results.
3. **No Quick Search or Collapsible Navigation:** Users had to scan 24 items across 6 categories manually with no keyboard command palette (`Ctrl + K`), no sidebar filter, and no collapsed icon-rail mode to maximize canvas width.
4. **No View Mode Switching or Fit-Zoom Telemetry:** `Original` and `Processed` previews were fixed side-by-side with no option to focus strictly on `Original` or `Processed` on compact screens and no live fit-percentage readout.
5. **No Drag-and-Drop Loading or Contextual Header Export:** Opening required menu/button clicks only, and the top header lacked a contextual `Export` action synchronized with active processed results.
6. **Inspector Control Crowding (Caught During First Studio QA Pass):**
   - `QTabWidget#InspectorTabs` showed `◀` / `▶` tab scroll buttons at `1366 × 768` (`"Diagnostics"` truncated to `"D"`).
   - `RotationPage` paired spinboxes (`Angle` + `Scale`) and `Manual Rotation Matrix (2×3)` clipped the right-most column inside the `~310 px` Inspector.
   - `ImageInfoPage`'s `"Selected Pixel"` card wrapped across two lines and clipped slightly inside its 2-column cell.
   - `GrayLevelSlicingPage` paired spinboxes (`Lower` + `Upper`) sat tight against the Inspector right border.

---

## 2. Modifications Implemented

- **Studio Color & Design System (`ui/styles/theme.py`):** Adopted charcoal `#111318` / `#0D0F14` Studio surfaces paired with official logo blue (`#2860E8`) primary CTAs and restrained academic purple (`#8B5CF6`) formula rails and comparison histogram bars; defined explicit `:hover`, `:pressed`, `:focus`, `:disabled`, and `[active="true"]` states across all inputs, tabs, segments, and nav items.
- **Unified SVG Icon Set (`ui/widgets/icons.py`):** Expanded the minimal `24 × 24` stroke SVG library with Studio chrome glyphs (`search`, `panel_left`, `panel_right`, `columns`, `image`, `info`, `sliders`, `book`, `activity`, `chevron_right`, `x`).
- **Four-Region Application Shell (`ui/main_window.py`, `main.py`):**
  - Compact `52 px` top `HeaderBar` with sidebar toggle, official `pixellab_icon.png`, `STUDIO` badge, active tool breadcrumb, `Ctrl+K` Search trigger, active document filename/dimensions pill, `Home`, `Open Image`, contextual `Export`, and `About PixelLab Studio` modal.
  - Collapsible left sidebar (`248 px` expanded ↔ `58 px` icon rail with full tooltips) and live in-place `Filter tools…` search box.
  - Global drag-and-drop image opening across all supported extensions (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`) and `PassThrough` High-DPI scaling in `main.py`.
- **Keyboard-First Command Palette (`ui/widgets/tool_search.py`):** Modal `ToolSearchDialog` (`Ctrl + K`) searching all 24 operations by title, category, description, and keywords with `↑`/`↓`/`Enter`/`Esc` keyboard control.
- **Comparison Workspace & 3-Tab Right Inspector (`ui/widgets/comparison_canvas.py`, `ui/widgets/image_viewer.py`, `ui/pages/base_tool_page.py`):**
  - Added `ComparisonCanvas` with `Side by Side`, `Original`, and `Processed` segmented views, live execution status pill, and right Inspector visibility toggle.
  - Added fit-to-view zoom percentage readout (`· XX%`) inside tool viewers and explicit running feedback (`"Processing…"`) during execution.
  - Replaced bottom stacked cards with a resizable horizontal `QSplitter` docking a 3-tab right Inspector (**Parameters**, **Academic**, **Diagnostics**) across all 24 tools.
- **Dashboard Redesign (`ui/pages/dashboard_page.py`):** Streamlined Hero card featuring `pixellab_logo.png`, workflow strip (`Open Image → Select Tool → Tune Parameters → Run → Compare → Export`), `Active Workspace Image` preview, and responsive `3 × 2` category cards fitting cleanly with zero horizontal overflow at `1180 × 740`.
- **Defect Remediations Applied After Initial Visual Inspection:**
  - Enabled `tabBar().setExpanding(True)` + `setUsesScrollButtons(False)` and `padding: 7px 6px` on `InspectorTabs` so all 3 tab labels render in full without scroll arrows at `1366 × 768`.
  - Laid out paired spinboxes (`TranslationPage`, `RotationPage`, `ScalingPage`, `GrayLevelSlicingPage`) in 2-column `QGridLayout` rows (`label` above `spinbox`) and tightened `KernelMatrixView` cell padding so `2×3` float matrices and spinboxes never clip.
  - Spanned `ImageInfoPage` wide metadata fields (`Data Type / Depth`, `Pixel at (0, 0)`, `Selected Pixel`) across both columns (`grid.addWidget(..., row, 0, 1, 2)`).
  - Stacked `CombinedEdgesPage` matrices (`Gy`, `Gx`, `GD`) vertically inside the Inspector.

---

## 3. Screenshots Reviewed & Visual QA Findings

16 screenshots were generated via `capture_studio_qa.py` and visually inspected using `read_file`:

| Screenshot | Verified Result |
|---|---|
| `01_dashboard_empty_1366x768.png` | Official logo, workflow strip, `Open Image` / `Find Tool` CTAs, clear empty preview state, and all 6 category cards cleanly framed. |
| `02_dashboard_loaded_1366x768.png` | Active `1267×660 · BGR` preview and header telemetry updated cleanly with zero label truncation. |
| `03_basics_image_info_1366x768.png` | Single-image inspection canvas active; `Row`/`Col` spinboxes and full-width `Selected Pixel` `(120, 120): B=232 G=96 R=40` completely unclipped. |
| `04_geometry_rotation_1366x768.png` | Side-by-side rotated output, `Angle (°)` / `Uniform Scale` grid, and full 6-cell `Manual Rotation Matrix (2×3)` cleanly legible. |
| `05_scaling_academic_1366x768.png` | Academic Mode (`Half Crop + 2×`) displays crisp `633×330 → 1266×660` zoomed top-left output. |
| `06_scaling_custom_1366x768.png` | Custom Mode (`0.50× X, 1.50× Y`, Aspect Ratio unchecked) shows full `634×990` output and exact telemetry. |
| `07_histogram_equalization_1366x768.png` | Side-by-side before/after grayscale images plus blue/purple dark-themed Matplotlib histograms clearly aligned. |
| `08_smoothing_pyramidal_1366x768.png` | `5×5` Pyramidal kernel with `÷ 81` badge fits crisply inside the Inspector Parameters tab. |
| `09_edges_combined_1366x768.png` | Edge magnitude output beside vertically stacked `Gy`, `Gx`, `GD` `3×3` matrices. |
| `10_intensity_gray_slicing_1366x768.png` | `Lower (>): 130` and `Upper (<): 200` grid controls and sliced band preview clearly framed. |
| `11_responsive_1180x740_scaling.png` | Minimum window size renders side-by-side comparison and Inspector controls with zero horizontal page overflow. |
| `12_responsive_1600x900_histogram.png` | Spacious dual-image + dual-histogram view with wide Inspector. |
| `13_responsive_1920x1080_dashboard.png` | Full HD desktop proportions with all 6 category cards visible without vertical scrolling. |
| `14_sidebar_collapsed_1180x740.png` | Left sidebar cleanly collapsed to `58 px` icon rail maximizing image canvas space. |
| `15_inspector_academic_tab_1366x768.png` | `Academic Concept & Formula` tab displays wrapped explanations and purple-accent formula box. |
| `16_inspector_diagnostics_tab_1366x768.png` | `Diagnostics` tab shows real-time input/output dimensions, runtime latency, depth, and formula cards. |

---

## 4. Responsive Matrix & Functional Regression Results

- **Compile Verification:** `python -m compileall -q core operations ui main.py tests` — **0 errors**.
- **Automated Pytest Suite:** `python -m pytest -v` — **24 passed in 26.24s** (`tests/test_operations.py` + `tests/test_gui_integration.py`), verifying all 6 categories, all 24 operations, color & grayscale workflows, Scaling Academic/Custom modes, official branding assets (`7` ICO sizes), collapsible/filterable sidebar, `Ctrl+K` tool search, `ComparisonCanvas` view switching, and **zero horizontal overflow** across **`1180×740`**, **`1366×768`**, **`1600×900`**, and **`1920×1080`**.

---

## 5. Remaining Limitations

- All 24 classical OpenCV/NumPy algorithms run synchronously on the Qt thread (millisecond-scale for typical desktop images: `0.4 ms`–`22 ms`, `~450 ms` for Matplotlib histogram rendering). Extremely large multi-megapixel inputs (e.g., `> 4000 × 4000`) could briefly pause UI redraw during `run_operation`.
- `ComparisonCanvas` side-by-side zoom reflects automatic fit-to-well scaling rather than interactive pinch/wheel pan-zoom inspection.
- The Windows executable (`PixelLab.exe`) remains unsigned (no Authenticode certificate).

---

## 6. 2026-12-08 Comprehensive 25-Tool Audit, CLAHE Upgrade & RGB/Grayscale Input Flow

### Identified Issues & Severity Classification

| # | Severity | Component | Defect / Limitation Identified | Resolution Implemented |
|---|---|---|---|---|
| 1 | High | `ui/pages/histogram_pages.py` | Histogram Equalization forced RGB inputs through `ensure_grayscale` and overwrote `original_viewer` with grayscale (`res["gray_image"]`), hiding the true color source and using unconstrained global CDF (`cv2.equalizeHist`) only. | Added **CLAHE** + **Classic Global HE** modes and `Preserve Color via YCrCb Luminance` (`BGR -> YCrCb -> equalize(Y) -> BGR`); preserved true RGB/Grayscale input in `original_viewer`; labeled comparison histograms accurately (`Y` luminance vs grayscale). |
| 2 | High | Workspace Input Flow | No unified UI to test **RGB** vs **Grayscale** built-in samples, switch modes non-destructively, or warn users when RGB images undergo implicit conversion inside Grayscale-only tools. | Created `core/capabilities.py` (all 25 tools), `core/sample_images.py`, non-destructive `ImageState.set_input_mode`, and `InputModeBar` across Dashboard and all 25 tool pages. |
| 3 | High | `ui/pages/base_tool_page.py`, `ui/styles/theme.py` | At minimum resolution `1180 × 740`, the 3-tab Right Inspector header clipped `"Diagnostics"` (`tabRect(2).right() = 304 > 273`). | Increased `inspector_panel.setMinimumWidth(308)`, `setSizes([690, 315])`, `12px` tab icons, and compact tab padding/font so all 3 tabs fit unclipped at `1180 × 740`. |
| 4 | Medium | `ui/widgets/image_viewer.py` | Compact viewer headers hard-clipped titles on `1180 × 740`, `_empty_icon_label` was created then left permanently hidden, small pixel grids blurred via `SmoothTransformation`, and 3-channel status pill read `BGR` rather than `RGB`. | Added dynamic `QFontMetrics` `ElideRight` with full-title tooltips, visible centered empty-state camera icon, crisp `FastTransformation` upscaling for small images (`<= 128 px`), clear `RGB`/`RGBA`/`GRAY` tags, and removed dead `_zoom_label`. |
| 5 | Medium | `ui/styles/theme.py` | Missing explicit `:disabled` styles for `QSpinBox`, `QDoubleSpinBox`, `QComboBox`, `QSlider`, `QRadioButton`, and `segment` buttons; missing `:focus` styles on radios, checkboxes, sliders, and tabs. | Added high-contrast `:focus` indicators and muted `:disabled` QSS states across all form controls and segmented toggles. |
| 6 | Medium | Interactive Cursors & Labels | Clickable action/navigation/pill buttons lacked `PointingHandCursor`; Qt mnemonic `"&&"` appeared literally in several sidebar/card tooltips (`Min && Max Intensity`); `HeaderBar` filename could crowd narrow layouts. | Applied `PointingHandCursor` consistently, stripped `"&&"` → `"&"` in tooltips, elided filename in `_image_status_pill` while preserving dimensions + `RGB/GRAY` readout and full tooltip. |
| 7 | Medium | `ui/pages/histogram_pages.py` | `HistogramCalculationPage` `QTableWidget` cells were double-click editable despite showing read-only frequency data. | Set `QAbstractItemView.EditTrigger.NoEditTriggers` and row selection. |
| 8 | Low | `ui/pages/intensity_pages.py` | `GrayLevelSlicingPage` gave no inline feedback if user set `Lower >= Upper` before clicking Run. | Added inline red validation notice whenever `lower_spin >= upper_spin`. |
| 9 | Low | `ui/pages/base_tool_page.py`, `frequency_domain_pages.py` | `BaseToolPage.run_operation()` briefly reset `Prepare Spectrum` CTA back to `"Run Operation"` in `finally:`. | Added `_run_button_label` so custom CTA text persists cleanly without flicker. |
| 10 | Low | `ui/pages/dashboard_page.py`, `ui/main_window.py`, `tool_search.py` | Stale comments/hero text referenced 24 tools / 6 categories (`all 24 tool pages`, Dashboard intro omitted frequency-domain DFT). | Updated copy and docstrings cleanly across all shell modules. |

### Verified 4-Resolution Layout Results (All 25 Tools + Dashboard)

- Expanded `tests/test_gui_integration.py` to test **every single page** (`dashboard` + all `25` tools = `26` pages × `4` resolutions = `104` layout checks) at **`1180×740`**, **`1366×768`**, **`1600×900`**, and **`1920×1080`** — **zero** horizontal overflow and **zero** Inspector tab clipping at `1180×740`.

---

## 7. Smoothing Audit, DFT Color Preservation, Viewer Scaling, Auto Run & Clean Input Bar

### Root Causes Fixed & Enhancements Delivered

| Area | Root Cause / Gap | Fix & Verification Implemented |
|---|---|---|
| Smoothing Filters (`traditional`, `pyramidal`, `circular`, `cone`) | Kernels needed float64 normalization verification, symmetry checks, and explicit dtype/non-finite rejection on bad inputs. | Verified exact match against `main (6).cpp` divisors (`9, 81, 21, 25`), promoted `KERNEL` to exact `float64` ratio (`sum == 1.0`), hardened `validate_image` (`TypeError`/`ValueError`), and added `tests/test_smoothing_filters.py` comparing against independent pure-NumPy convolution. |
| Ideal Low-Pass DFT RGB Color Loss | `prepare_dft` forced 3-channel RGB images through `ensure_grayscale`, turning filtered output grayscale even when user loaded a color photo. | Upgraded `operations/frequency_domain/ideal_low_pass.py` to filter `Y` in `YCrCb` when `preserve_color=True` (default), reconstructing RGB color (plus untouched alpha) while keeping magnitude spectra & masks 2D grayscale; added **Preserve Color via YCrCb Luminance** checkbox to toggle Academic Grayscale (`preserve_color=False`). |
| ImageViewer ~30% Shrinking Bug | `ImageWell` placed `_image_label` inside `QVBoxLayout` with `setAlignment(AlignCenter)`, collapsing the label to its `minimumSizeHint()` (`140×130`, ~22–30% zoom) inside larger viewports. | Replaced layout with `QStackedLayout` (page 0 placeholder, page 1 full-bleed `_image_label`) and HiDPI `devicePixelRatioF()` scaling: images fitting within the viewport (e.g. `474×421`) display at **`100%` native size**, oversized images scale smoothly inside bounds, and tiny `< 200 px` grids magnify cleanly up to `4×`. Verified in `tests/test_image_viewer_scaling.py`. |
| Consistent Auto Run & Lazy Cache | Users had to click `Run Operation` on every tool/parameter change, and batch-running all 25 tools on image load would waste CPU. | Implemented global `Auto Run` (`auto_run_enabled=True` default) with lazy first-entry execution, `(revision, input_mode, tool_id, params_signature)` caching on revisit, `60 ms` debounced parameter updates, cached DFT reuse on `D0` changes, invalid-threshold guard on `GrayLevelSlicingPage`, and manual **`Run Now`** fallback when unchecked. Verified in `tests/test_auto_run.py`. |
| Unwanted Sample Buttons | User-facing `RGB Test` and `Grayscale Test` buttons cluttered the main input bar alongside `Open Image` and `RGB` / `Grayscale` mode controls. | Removed `btn_rgb_sample` and `btn_gray_sample` from `InputModeBar`, leaving **`Open Image`** and non-destructive **`RGB`** / **`Grayscale`** switches (disabled cleanly when empty, and `RGB` disabled on native 1-ch grayscale uploads). Programmatic test helpers stay in `core/sample_images.py`. |

---

## 8. Editor Studio Workspace & Responsive Visual QA

- **Independent Workspace (`ui/pages/editor_page.py`, `ui/editor/editor_canvas.py`):** Added top toolbar (`Open`, `Undo`, `Redo`, `Reset`, `Before/After`, Zoom `-`/`%`/`+`, `Fit`, `1:1`, `Send to Toolbox`, `Export`), left tool rail (`Pan`, `Crop`, `Rotate`, `Flip`, `Resize`, `Select`), interactive `QPainter` center canvas with checkerboard alpha, crop/marquee overlays, and draggable Before/After divider, plus 2-tab Right Inspector (`Basic Editing` & `PixelLab Ops`).
- **Visual QA & Remediation Across 4 Resolutions (`1180×740`, `1366×768`, `1600×900`, `1920×1080`):**
  - Fixed `1180×740` toolbar wrapping on `DashboardPage` (preview min width `250px`) and `BaseToolPage` (`Ignored` word-wrapped title policy with `Open in Editor`), plus split 5 Transform quick-buttons into a 2-row grid and compacted `Angle` / `Crop` / `Adjustments` controls inside Editor Tab 0 (`330px` min panel width) with `76px` adjustment spinboxes so `.00` decimals never clip and footer text elides cleanly.
  - Visually verified 45 captures via `capture_studio_qa.py`, confirming clean rendering across Empty/Loaded Editor, Crop rules-of-thirds overlay, Elliptical selection local op preview, YCrCb DFT preview, Before/After curtain, and all 4 target screen sizes.

---

## 9. 2026-12-09 Editor Studio Professional UX/UI Audit & Control Refinement

### Baseline Audit & Severity-Classified Issues

| # | Severity | Issue & Evidence | Root Cause | User Impact | Implemented Correction & Risk |
|---|---|---|---|---|---|
| 1 | High | **Empty State Clutter & Weak Open CTA** (`37_editor_empty_1366x768.png`): Inactive `TRANSFORM` controls rendered disabled on the right while the canvas only showed tiny static text. | `EditorCanvas.paintEvent()` only drew plain text, and `EditorStudioPage` rendered the full form even with `has_image() == False`. | First-time users faced dozens of grayed-out spinboxes without a clear primary Open action inside the canvas. | Added `inspector_stack` (`Getting Started` vs workspace) + centered `EditorEmptyCard` with prominent `Open Image` CTA (`canvas.btn_empty_open`). Low risk. |
| 2 | High | **Unclear Non-Contextual Inspector Crowding** (`38_editor_loaded_basic_1366x768.png`): Transform, Crop, Resize, Adjustments, and Selection all stacked inside one long scroll column with two simultaneous primary blue CTAs (`Apply Rotate` & `Apply Crop`). | `Basic Editing` packed every tool panel vertically into Tab 0 regardless of left rail selection. | Heavy vertical scrolling, competing blue buttons, and poor focus on active task. | Refactored left rail into 3 logical groups (`Pan`/`Select`, `Crop`/`Rotate`/`Flip`/`Resize`, `Adjust`/`Ops`) driving contextual 4-tab Inspector (`Tool` `QStackedWidget`, `Adjust`, `Ops`, `History`). Low risk. |
| 3 | High | **Synchronous UI Blocking & Large 4K Snapshot Memory** (`1267×660` adj `200.4 ms`, `4000×3000` adj `3547.6 ms`, `4K` 30-snap RAM `1373.3 MB`). | Full-frame `float32` `np.power` recomputed per pixel in Python/NumPy; uncompressed `MAX_HISTORY=30` on 4K RGBA exceeded 1.3 GB; large ops blocked main thread. | Noticeable slider lag on >1 MP photos, excessive memory growth, frozen UI on heavy 4K ops. | Converted 9 Light/Color adjustments to 256-entry `cv2.LUT` (`13.3 ms` @ `1267×660`, `469.3 ms` @ `4000×3000`), added binary selection fast path (`616.2 ms` vs `2509.9 ms`), capped history at `MAX_HISTORY_BYTES = 512 MB`, and offloaded `>= 1 MP` previews to `_EditorOpTask` (`QThreadPool` + stale token drop). Low risk (all outputs verified). |
| 4 | Medium | **Missing Adjustments & Reset Ambiguity**: `Vibrance` and `Tint` absent; adjustments ungrouped without per-slider reset or active indicator. | `AdjustmentParams` only had 7 controls in a flat list; one global Reset button existed. | Users couldn't tell which adjustments were active or reset one slider individually. | Added `vibrance` and `tint`, split into `LIGHT` & `COLOR` cards with group reset, per-slider `↺` reset, blue changed-label highlights, and `N active` pill. Low risk. |
| 5 | Medium | **25-Op Discovery & Theory Density**: Combo dropdowns required browsing 7 categories without search or concise kernel summaries. | `_build_operations_tab` only had Category + Operation dropdowns and capability badges. | Slow tool discovery for users unfamiliar with exact category placement. | Added live `op_search_input` (`search_editor_operations()`), 1-line summary, parameter units/tooltips, and collapsible `Formula && Kernel Details` `FormulaBox`. Zero algorithm duplication. |
| 6 | Medium | **Crop Presets & Interactive History Missing**: Crop had no aspect-ratio presets; History was only a passive `History: 1 / 2` string; Export had no pre-save summary. | `EditorCanvas` lacked aspect constraints; no `QListWidget` exposed `EditorDocument._history`; `export_dialog` went straight to OS save prompt. | Users couldn't inspect/jump to history steps, enforce 1:1/16:9 crops, or verify alpha preservation before saving. | Added `Free/1:1/4:3/16:9/Original` crop presets + on-canvas dimension pills + dynamic hover cursors, clickable `History` tab (`jump_to_history`), `EditorExportDialog`, inline error banner, and scoped shortcuts (`Ctrl+Z/Y`, `Esc`, `V/M/C/R/F/S/A/P/B`). Low risk. |
| 7 | Low | **Visual QA Remediations Caught During Inspection**: `paintEvent` drew ghost text behind empty card; `&` became Qt mnemonic on details toggle; `FormulaBox` clipped 4th DFT detail line; `sel_rect_btn`/`sel_feather_spin` lagged programmatic selection updates. | Qt mnemonic parsing on `&`, missing `FormulaBox` min height, and missing UI sync lines. | Minor text clipping and stale button highlight on programmatic ellipse selection. | Fixed empty check in `EditorCanvas.paintEvent`, escaped `&&`, placed `op_details_label` inside `FormulaBox` (`minHeight=80`, `AlignTop`), and synced selection shape/feather in `_sync_ui_state()`. |

### Full Control Inventory (Editor Studio)

| Control Group | Control(s) | Current Behavior | Priority Fixed |
|---|---|---|---|
| Top Toolbar | `Open`, `Undo`, `Redo`, `Reset All`, `Before/After`, `Zoom -/%/+`, `Fit`, `1:1`, `Send to Toolbox`, `Export` | Grouped utility/primary hierarchy; triggers file I/O, history nav, Before/After curtain, zoom controls, Toolbox handoff, and `EditorExportDialog`. | High |
| Empty Overlay | `canvas.btn_empty_open`, `btn_inspector_open` | Centered empty-state card with direct `Open Image` CTA; hides automatically once an image opens. | High |
| Left Tool Rail | `Pan (V)`, `Select (M)`, `Crop (C)`, `Rotate (R)`, `Flip (F)`, `Resize (S)`, `Adjust (A)`, `Ops (P)` | 3 logical tool groups with active highlights, tooltips, and scoped single-key shortcuts switching canvas mode and contextual Inspector panel. | High |
| `Tool` Inspector | Contextual `tool_props_stack` (`Pan` overview, `Crop` aspect/X/Y/W/H/Reset/Cancel/Apply, `Rotate` 90°/free/expand, `Flip` H/V, `Resize` W/H/lock/interp, `Selection` shape/feather/invert/clear/jump) | Displays only controls relevant to the active canvas tool; preserves active selection when switching tools/tabs. | High |
| `Adjust` Inspector | **Light** (`Brightness`, `Exposure`, `Contrast`, `Gamma`) + **Color** (`Saturation`, `Vibrance`, `Hue`, `Temperature`, `Tint`), per-slider `↺`, group & full reset, `Cancel`, `Apply` | Live debounced `cv2.LUT` preview (`13.3 ms` @ `1267×660`), non-destructive preview banner, active count badge, and grayscale guard on color sliders. | High |
| `Ops` Inspector | `op_search_input`, `op_category_combo`, `op_combo`, `btn_toggle_op_details`, `scope_full_radio`, `scope_sel_radio`, dynamic `ParamSpec` widgets, `Preview`, `Apply`, `Cancel`, `Reset Params`, `op_diag_label` | Live 25-op search across 7 categories, collapsible math/kernel box, 17-vs-8 Full/Selection gating, cached DFT, sync/async execution, and clear readout. | High |
| `History` Inspector | `history_list`, `history_mem_label`, `btn_hist_undo`, `btn_hist_redo`, `btn_hist_reset` | Displays numbered states + active dot + RAM usage (`MAX_HISTORY=30`, `512 MB` cap); clicking any row jumps without erasing Redo states. | Medium |
| Canvas & Telemetry | `EditorCanvas`, `preview_banner`, `error_banner`, `doc_info_label`, `processing_pill`, `history_info_label`, `EditorExportDialog` | Interactive drag/zoom/pan/handles/pills, dismissible inline error banner, `Processing…`/`Ready` indicator, and pre-save format/alpha summary. | Medium |

### Measured Performance Before vs. After Optimization

| Workload | Before | After | Speedup / Cap |
|---|---|---|---|
| `1267×660 RGB` Adjustments (`apply_adjustments`) | `200.4 ms` | `13.3 ms` | `~15.1×` faster (real-time LUT) |
| `2400×1600 RGB` Adjustments (`apply_adjustments`) | `1102.2 ms` | `44.3 ms` | `~24.9×` faster |
| `4000×3000 RGBA` Adjustments (`apply_adjustments`) | `3547.6 ms` | `469.3 ms` | `~7.6×` faster (with 9 sliders incl. vibrance/tint) |
| `4000×3000 RGBA` Unfeathered Selection Composite | `2509.9 ms` | `616.2 ms` | `~4.1×` faster (binary mask path) |
| `4000×3000 RGBA` History Memory Footprint (16 commits) | `~732 MB` (up to `1373.3 MB` @ 30) | `503.5 MB` (`11` snaps) | Bounded under `MAX_HISTORY_BYTES = 512 MB` |

### Read-Only C++ Academic Reference Audit Summary

- Inspected all 9 attached C++ files (`main.cpp`, `main (1)..(7).cpp`, `ideal_low_pass_dft.cpp`) as read-only academic baselines.
- Confirmed all 25 Python `operations/` modules and `editor/operation_adapter.py` preserve original kernels (`9`, `81`, `21`, `25`, `Laplacian -8`, `Sobel Gy/Gx/GD`), formulas, and defaults (`D0=30`, `exponent=1.5`, `mask=64`, `lower=130`, `upper=200`), while retaining previously documented Python bug fixes (multi-channel `image_info`, grayscale `min_max_intensity` scan, signed `CV_32F` edges, optional `YCrCb` color preservation for HE/DFT). No existing algorithm math was altered during this UX mission.

---

## 10. 2026-12-11 Five Verified Toolbox Operations Expansion (30 Tools / 9 Categories)

- **Scope:** Added **Median Filter** (`operations/smoothing/median_filter.py` into Smoothing Filters), **Morphological Dilation & Erosion** (`operations/morphology/` into Morphological Operations), and **LoG Edge-Based & Threshold-Based Segmentation** (`operations/segmentation/` into Segmentation) from `01_edge_threshold_segmentation.cpp` and `02_median_dilation_erosion.cpp` strictly inside the Toolbox while leaving **Editor Studio** intact at 25 operations.
- **Dashboard `3×3` Balance:** Expanding `CATEGORIES` from 7 to **9** turned the bottom row from a single card into a balanced `3×3` Studio grid (`TOTAL_MODULES = 30`, `TOTAL_CATEGORIES = 9`) with dynamic module/category counters and dedicated `morphology` and `segmentation` vector glyphs in `ui/widgets/icons.py`.
- **Visual QA Findings & Fixes (`capture_5ops_qa.py` across `1180×740`, `1366×768`, `1600×900`, `1920×1080`):**
  1. **Minimum-Width Toolbar Subtitle Squeeze (`1180×740`):** Longer reference filenames (`01_edge_threshold_segmentation.cpp`, `02_median_dilation_erosion.cpp`) in `BaseToolPage`'s shared horizontal `meta_line` squeezed `_subtitle_label` and `_title_label` into narrow vertical columns at `1180×740`. Fixed in `ui/pages/base_tool_page.py` by stacking `_title_label`, `_source_pill`, and `_subtitle_label` across full `title_col` width.
  2. **Right Inspector Combo & Note Wrapping (`1180×740`):** `LoGSegmentationPage` and `_MorphologyBasePage` dropdowns/muted helper notes slightly touched the `308 px` Inspector right edge at `1180×740`. Added `setMinimumWidth(0)` + `AdjustToMinimumContentsLengthWithIcon`, concise labels (`"Academic (CV_8UC1 + Min-Max)"`, `"Academic Binary (T → Morph)"`), and `QSizePolicy.Policy.Ignored` word-wrapping, then re-captured and visually verified zero clipping across all 4 resolutions.
- **Automated Regression Suite:** `compileall` + `pytest -v` (**201 passed, 0 failed, 0 skipped**) covering unit tests (`test_median_filter.py`, `test_morphological_operations.py`, `test_log_segmentation.py`, `test_threshold_segmentation.py`), 30-tool capability & RGB/Grayscale matrix tests, Auto Run tests, 4-resolution overflow checks across all 30 tool pages + Dashboard, and Editor Studio isolation tests.


