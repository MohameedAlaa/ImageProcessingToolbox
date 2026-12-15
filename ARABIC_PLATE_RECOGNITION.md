# Bilingual Arabic & English Vehicle License Plate Recognition (ANPR) in PixelLab

## 1. Feature Overview

PixelLab includes a dedicated, locally executable **Bilingual Arabic & English Vehicle License Plate Recognition** workspace (**`Plate OCR`** — keeping legacy `"Arabic Plate OCR"` search aliases) supporting Arabic plates (including Egyptian formats), English/Latin plates (`A–Z`, `0–9`), and mixed-script plates while keeping normalization and validation extensible.

It is an **Applied AI and Computer Vision** workspace completely isolated from the 18 completed academic Labs, the 33 academic Toolbox operations across 9 categories, and the independent Editor Studio workspace. All detection, preprocessing, and Arabic OCR inference run **100% locally offline** on CPU using **ONNX Runtime** without uploading user images to external services.

---

## 2. System Architecture & Separation of Responsibilities

The subsystem lives in `anpr/` (core services and pipeline) and `ui/anpr/` + `ui/pages/plate_recognition_page.py` (PySide6 desktop UI), integrated into `ui/main_window.py` as a top-level workspace (`"plate_recognition"`):

```text
Vehicle / Crop Image
  │
  ▼
[Stage 1] anpr/input_validator.py       load_and_validate_image() -> immutable uint8 BGR/Gray + ImageMetadata
  │
  ▼
[Stage 2] anpr/detector.py              PlateDetector protocol -> YoloV9OnnxPlateDetector (or Manual ROI / Direct Crop)
  │
  ▼
[Stage 3] anpr/extractor.py             extract_plate_crop() -> boundary-safe crop with 4% margin + padded bbox
  │
  ▼
[Stage 4] anpr/perspective.py           correct_plate_perspective() -> conditional 4-point warp or affine deskew
  │
  ▼
[Stage 5] anpr/preprocessor.py          build_preprocessing_variants() -> upscaled, CLAHE, illumination norm, header-stripped
  │
  ▼
[Stage 6] anpr/ocr_engine.py            ArabicOCREngine / BilingualOCREngine -> PaddleOnnxArabicOCREngine (DBNet RETR_EXTERNAL + overlap NMS + bilingual CTC)
  │
  ▼
[Stage 7] anpr/normalizer.py            normalize_plate_text() -> identify_script() (ARABIC/LATIN/MIXED/UNKNOWN), NFC Unicode, non-destructive script normalization
  │
  ▼
[Stage 8] anpr/validator.py             validate_plate_text() -> selectable ValidationProfile (auto, egypt_arabic, international_latin, none)
  │
  ▼
[Stage 9] anpr/pipeline.py              ANPRPipeline -> PlateRecognitionResult & PipelineResult (detection_status, recognition_status, abstained, warnings)
```

---

## 3. Selected Detection & OCR Models

### Selected Stack (Pure ONNX Runtime CPU)

| Component | Model File | Source & Version | Size | SHA-256 | License |
|---|---|---|---|---|---|
| **Plate Detection** | `yolo-v9-t-384-license-plates-end2end.onnx` | `ankandrew/open-image-models` (`v0.5.1+` assets) | 7.41 MB (`7,771,218 B`) | `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8` | MIT (training data CC BY 4.0) |
| **In-Plate Text Detection** | `ch_PP-OCRv5_det_mobile.onnx` | `RapidAI/RapidOCR` `v3.10.0` | 4.60 MB (`4,819,576 B`) | `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae` | Apache-2.0 |
| **Bilingual Text Recognition** | `arabic_PP-OCRv5_rec_mobile.onnx` | `RapidAI/RapidOCR` `v3.10.0` | 7.65 MB (`8,023,828 B`) | `c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295` | Apache-2.0 |

Total model storage footprint: **19.66 MB** (`20,614,622` bytes).

### Technical Justification & Rejected Alternatives

1. **Plate Detector (`YoloV9OnnxPlateDetector`)**:
   - Dedicated end-to-end license plate detector (`(1, 3, 384, 384)` input, `[N, 7]` `[batch, x1, y1, x2, y2, cls, score]` output) rather than a generic COCO vehicle detector.
   - Runs directly on `onnxruntime` CPU (`52.4 ms` mean warm latency) without PyTorch or Ultralytics runtime dependencies.
   - `OpenCVHeuristicPlateDetector` is retained only as an explicit non-ML baseline/fallback interface (`confidence=None`).
2. **Arabic OCR (`PaddleOnnxArabicOCREngine`)**:
   - **Selected**: PP-OCRv5 DBNet (`ch_PP-OCRv5_det_mobile.onnx` using `RETR_EXTERNAL`, height-proportional `pad_x` unclipping, and overlap suppression) + PP-OCRv5 mobile CTC recognizer (`arabic_PP-OCRv5_rec_mobile.onnx`, 747-character dictionary embedded in ONNX `character` metadata containing `37` Arabic letters, `20` Arabic-Indic/Persian digits, `26` uppercase Latin `A–Z`, `26` lowercase `a–z`, and `10` Western digits `0–9`). DBNet per-row reading and direct single-line recognition compete transparently using script-neutral candidate scoring.
   - **Rejected**:
     - *Tesseract (`pytesseract`)*: Poor accuracy on non-document stylized plate glyphs, requires external native executable packaging, and breaks easily on two-column Egyptian plates.
     - *EasyOCR*: Requires bundling `torch` + `torchvision` (hundreds of MB in PyInstaller) and exhibits slow CPU latency.
     - *Native PaddlePaddle (`paddlepaddle` + `paddleocr`)*: Heavy C++/MKL/OpenVINO DLL graph with severe PyInstaller Windows bundling issues; ONNX Runtime achieves identical inference using `onnxruntime` (`34.52 MB` bundled) and pure OpenCV DBNet contour postprocessing (zero `pyclipper`/`shapely` dependencies).
     - *`arabic_PP-OCRv4_rec_mobile.onnx`*: Empirically tested on tight synthetic Egyptian plates and observed dropping/interleaving digits with Arabic letters (`'12ب34 ج  '`), whereas `arabic_PP-OCRv5_rec_mobile.onnx` achieved clean character separation (`92–99.8%` confidence) once its visual-LTR CTC ordering is decoded properly.

---

## 4. Bilingual Script Identification, Directionality & Normalization

1. **Empirical CTC Output Direction & Box Ordering (`anpr/ocr_engine.py`)**:
   - Probing `arabic_PP-OCRv5_rec_mobile.onnx` directly proved that its CTC decoder emits tokens in visual left-to-right image column order (`x=0` to `x=W`).
   - Digit and Latin runs (`A-Z`, `0-9`, `٠-٩`) are already left-to-right; contiguous Arabic letter runs appear reversed visually (e.g., `'ج ب أ'` for logical `'أ ب ج'`).
   - `visual_ltr_to_logical()` reverses only contiguous Arabic-letter segments and preserves Latin/digit runs verbatim without altering characters.
   - Pure-Arabic DBNet boxes order Arabic letter boxes right-to-left (`-x1`) before digit boxes (`x1`); Latin and Mixed DBNet boxes sort top-to-bottom by row and left-to-right (`x1`) within each row.
2. **Script Identification & Normalization (`anpr/normalizer.py :: identify_script`, `normalize_plate_text`)**:
   - Classifies plate output explicitly as `ARABIC`, `LATIN`, `MIXED`, or `UNKNOWN`.
   - Applies `unicodedata.normalize("NFC", text)` and strips diacritics/tatweel/BiDi formatting controls.
   - Strips `"EGYPT"`/`"مصر"` banner tokens only when Arabic context is present (never wiping standalone English plates).
   - Arabic script preserves Arabic-Indic display (`display_arabic_text = "أ ب ج ٤٥٢١"`) and Western canonical `normalized_text` (`"أ ب ج 4521"`); Latin and Mixed scripts preserve uppercase `A–Z`, Western `0–9`, internal hyphens `-`, and logical character order without converting digits to Arabic-Indic or substituting visually ambiguous characters (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`, `ح/ج`, `ت/ب`).
3. **Script-Aware Format Validation (`anpr/validator.py :: validate_plate_text`)**:
   - Profiles: `auto` (routes Arabic -> Egyptian rules; Latin/Mixed -> `"unverified"` generic check without rejection), `egypt_arabic` (Cairo `3+3`, Giza `4+2`, Governorates `4+3`, 17-letter set), `international_latin`, and `none`.
   - Emits `status` (`"valid"`, `"unverified"`, `"unknown"`, or `"invalid"`) and warnings without ever altering OCR text.
4. **Qt Bidirectional & Responsive UI (`ui/pages/plate_recognition_page.py`, `ui/anpr/plate_canvas.py`)**:
   - Dynamically switches display/edit `QLabel` & `QLineEdit` direction between `RightToLeft` (Arabic plates + default empty state) and `LeftToRight` (English `LATIN` & `MIXED` plates), keeping copied text clean without extra BiDi control marks.
   - Separates `Detection Status` (`DETECTED`, `FAILED`, `MANUAL_ROI`, `FULL_IMAGE_FALLBACK`), `Detection Confidence`, `OCR Confidence`, `Script` pill, `Recognition Status` (`RECOGNIZED`, `LOW_CONFIDENCE`, `ABSTAINED`, `UNREADABLE`), and `Validation Profile`.
   - Adapts cleanly across `1180×740`, `1366×768`, `1600×900`, `1703×900`, and `1920×1080` with `0 px` horizontal overflow: wraps toolbar/options rows cleanly, switches `main_splitter` between horizontal (`>= 820 px`) and vertical (`< 820 px`), elides long filenames (`ElideMiddle`), and wraps multi-line validation telemetry inside the right inspector.

---

## 5. Key Source Code Map

| Responsibility | Module Path | Key Symbols |
|---|---|---|
| Domain Exceptions | `anpr/exceptions.py` | `ANPRError`, `InvalidImageError`, `ModelNotFoundError`, `ModelIntegrityError`, `ModelLoadError`, `InferenceError` |
| Structured Data Models | `anpr/models.py` | `BoundingBox`, `ImageMetadata`, `PlateDetection`, `PerspectiveResult`, `OCRResult`, `NormalizationResult`, `ValidationResult`, `PlateRecognitionResult`, `PipelineResult` |
| Verified Model Registry | `anpr/model_manager.py` | `VERIFIED_MODELS`, `ModelManager`, `compute_sha256`, `verify_model_integrity` |
| Stage 1: Input Validation | `anpr/input_validator.py` | `load_and_validate_image` |
| Stage 2: Plate Detection | `anpr/detector.py` | `PlateDetector`, `YoloV9OnnxPlateDetector`, `OpenCVHeuristicPlateDetector` |
| Stage 3: Plate Extraction | `anpr/extractor.py` | `extract_plate_crop` |
| Stage 4: Perspective Fix | `anpr/perspective.py` | `correct_plate_perspective` |
| Stage 5: Preprocessing | `anpr/preprocessor.py` | `upscale_if_small`, `detect_egyptian_header_split_y`, `build_preprocessing_variants` |
| Stage 6: Arabic OCR | `anpr/ocr_engine.py` | `ArabicOCREngine`, `PaddleOnnxArabicOCREngine`, `visual_ltr_to_logical` |
| Stage 7: Normalization | `anpr/normalizer.py` | `normalize_plate_text`, `to_western_digits`, `to_arabic_indic_digits`, `is_arabic_letter` |
| Stage 8: Validation | `anpr/validator.py` | `PlateFormatRule`, `EGYPT_OFFICIAL_LETTERS`, `EGYPT_STANDARD_RULES`, `validate_plate_text` |
| Stage 9: Orchestrator | `anpr/pipeline.py` | `ANPRPipeline.recognize_image`, `recognize_manual_region`, `recognize_plate_crop_directly` |
| Evaluation & Fixtures | `anpr/evaluation.py` | `evaluate_predictions`, `character_error_rate`, `levenshtein_distance`, `generate_synthetic_vehicle_scene`, `render_egyptian_plate_crop` |
| Interactive Plate Canvas | `ui/anpr/plate_canvas.py` | `PlateImageCanvas`, `CanvasBoxOverlay` |
| ANPR Workspace & Worker | `ui/pages/plate_recognition_page.py` | `PlateRecognitionPage`, `_ANPRRecognitionTask`, `_ModelDownloadTask` |

---

## 6. Installation, Offline Models, and Usage

### Development Setup

```powershell
pip install -r requirements.txt
python main.py
```

Verified ONNX weights reside in `assets/models/anpr/` alongside `manifest.json` and `LICENSE_NOTICES.md`. At runtime, `ModelManager` resolves model paths in priority order without making silent network requests:

1. `PIXELLAB_ANPR_MODELS_DIR` environment variable (if set)
2. `%LOCALAPPDATA%\PixelLab\models\anpr`
3. `<PyInstaller _MEIPASS>\assets\models\anpr` (frozen Windows executable)
4. `<repo>\assets\models\anpr`

If models are intentionally absent, the GUI displays `Models Missing` and an explicit **`Download Verified Models`** button requiring user confirmation and verifying SHA-256 checksums before installation.

### Workspace Usage

1. Scroll to the **`APPLIED AI`** section in the left sidebar and click **`Arabic Plate OCR`** (or press `Ctrl+K` and search `Arabic Plate OCR`, `OCR`, `ANPR`, `Plate`, or `License Plate` under **`Applied AI`**).
2. Click **`Open Image`** (`Ctrl+O`) or drag-and-drop a vehicle image.
3. Click **`Run Recognition`** (`F5`) for automatic multi-plate detection, or:
   - Toggle **`Manual Select`** and drag a box over a plate when automatic detection misses or an oblique crop needs refinement.
   - Check **`Direct Plate Crop`** when uploading an image that is already a cropped license plate.
4. Inspect the 3 processing stage viewers (`Original Crop`, `Perspective Fixed`, `Preprocessed OCR`), switch among multiple detected plates, review separate Detection vs. OCR vs. Character confidences and Format Validation status, edit the recognized text manually if needed (without overwriting raw OCR), and click **`Copy Plate Text`** or **`Export`** (`JSON` + plate crop PNGs).

---

## 7. Measured Evaluation & Performance Results

### Controlled Synthetic Bilingual Benchmarks (Arabic & English)

> **Important Honesty Notice:** No authorized real-world street Arabic or English license plate dataset exists inside this repository. All quantitative metrics below were measured by running the **real ONNX models** (`yolo-v9-t-384-license-plates-end2end.onnx`, `ch_PP-OCRv5_det_mobile.onnx`, `arabic_PP-OCRv5_rec_mobile.onnx`) on controlled synthetic benchmarks generated via `anpr/evaluation.py`. Real-world accuracy under heavy glare, dirt, stylized fonts, or steep perspective remains **NOT VERIFIED**.

#### Synthetic Arabic Benchmark (`6` scenes, `7` plates: clean, low-light, Gaussian noise, uneven illumination, multi-vehicle)
- **Detection Precision / Recall:** `1.0000` (`7/7`), Mean IoU: `0.8186`
- **Character Error Rate (CER):** `0.0000` | **Exact Plate Match / End-to-End Accuracy:** `1.0000` (`7/7`)
- **Mean End-to-End Latency:** `1347.7 ms` per scene

#### Synthetic English Benchmark (`7` scenes, `8` plates: UK `BD51 SMR`, US `7TRJ244`, EU/Plain `M EV 332E` blur, `NYK-8492` low-light, `DXB A 45210` noise, `ABC 1234`, multi-vehicle)
- **Detection Precision / Recall:** `1.0000` (`8/8`), Mean IoU: `0.7690`
- **Character Error Rate (CER):** `0.0000` | **Exact Plate Match / End-to-End Accuracy:** `1.0000` (`8/8`)
- **Script Identification (`LATIN`):** `8/8` | **Mean End-to-End Latency:** `1018.4 ms` per scene

#### Synthetic Mixed-Script Crop (`DXB 4521 أ ب ج`)
- **Recognized Logical Output:** `DXB 4521 أ ب ج` (`script_type="MIXED"`, `ocr_confidence=0.99412`, `1787.0 ms`)

### Measured Windows CPU Initialization Time
- **Cold YOLOv9 Detector Init:** `730.4 ms`
- **Cold PP-OCRv5 DBNet + Bilingual Rec Init:** `1419.6 ms`

---

## 8. Known Limitations & Troubleshooting

1. **General Arabic OCR vs. Plate-Specific Fine-Tuning**: `arabic_PP-OCRv5_rec_mobile.onnx` is trained on general Arabic text, not fine-tuned specifically on Egyptian Square Kufic plates. Visually similar characters (`ح`/`ج`/`خ`, `١`/`ا`, `٢`/`٣`) under motion blur or dirt may have lower confidence or require manual correction in the editable field.
2. **Extreme Perspective or Small Plates**: YOLOv9-T (`384×384`) can miss tiny distant plates or steep oblique angles. Use **`Manual Select`** or **`Direct Plate Crop`** as immediate fallbacks.
3. **Multi-Line Non-Standard Plates**: Egyptian standard 1-row main-body plates (letters + digits side-by-side) are supported directly; multi-line trailer/military plates may return `"unknown"` validation status with a warning while preserving OCR output.
4. **Missing Models Error**: Ensure `assets/models/anpr/` (or `%LOCALAPPDATA%\PixelLab\models\anpr`) contains all 3 `.onnx` files matching `manifest.json` SHA-256 digests, or click **`Download Verified Models`** while connected to the internet.

---

## 9. Visual QA Screenshots

Captured directly from live PySide6 + real ONNX model execution in `docs/screenshots/anpr/`:

- `01_empty_workspace.png` — Empty OCR workspace
- `02_uploaded_vehicle.png` — Uploaded vehicle image
- `03_detected_plate_bbox.png` — Detected plate bounding box overlay
- `04_original_plate_crop.png` — Extracted original plate crop
- `05_corrected_preprocessed_plate.png` — Corrected and preprocessed OCR crop
- `06_arabic_ocr_result.png` — Arabic OCR result with RTL display & confidence breakdown
- `07_manual_crop_selection.png` — Interactive manual plate ROI selection
- `08_manual_text_correction.png` — Manual text edit preserving raw OCR output
- `09_multiple_plates.png` — Multiple vehicle plates detected and selectable
- `10_low_conf_or_no_detection.png` — Clear no-detection feedback banner
