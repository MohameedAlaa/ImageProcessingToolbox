# Arabic Vehicle License Plate Recognition (ANPR) in PixelLab

## 1. Feature Overview

PixelLab includes a dedicated, locally executable **Arabic Vehicle License Plate Recognition** workspace (`Arabic Plate OCR`) targeting Egyptian vehicle license plates while keeping normalization and validation extensible to other Arabic formats.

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
[Stage 6] anpr/ocr_engine.py            ArabicOCREngine protocol -> PaddleOnnxArabicOCREngine (DBNet + Arabic CTC + visual->logical)
  │
  ▼
[Stage 7] anpr/normalizer.py            normalize_plate_text() -> NFC Unicode, noise strip, Arabic-Indic/Persian/Western digits
  │
  ▼
[Stage 8] anpr/validator.py             validate_plate_text() -> configurable Egyptian rules (Cairo 3+3, Giza 4+2, Governorates 4+3)
  │
  ▼
[Stage 9] anpr/pipeline.py              ANPRPipeline -> PlateRecognitionResult & PipelineResult (separate confidences & warnings)
```

---

## 3. Selected Detection & OCR Models

### Selected Stack (Pure ONNX Runtime CPU)

| Component | Model File | Source & Version | Size | SHA-256 | License |
|---|---|---|---|---|---|
| **Plate Detection** | `yolo-v9-t-384-license-plates-end2end.onnx` | `ankandrew/open-image-models` (`v0.5.1+` assets) | 7.41 MB (`7,771,218 B`) | `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8` | MIT (training data CC BY 4.0) |
| **In-Plate Text Detection** | `ch_PP-OCRv5_det_mobile.onnx` | `RapidAI/RapidOCR` `v3.10.0` | 4.60 MB (`4,819,576 B`) | `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae` | Apache-2.0 |
| **Arabic Text Recognition** | `arabic_PP-OCRv5_rec_mobile.onnx` | `RapidAI/RapidOCR` `v3.10.0` | 7.65 MB (`8,023,828 B`) | `c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295` | Apache-2.0 |

Total model storage footprint: **19.66 MB** (`20,614,622` bytes).

### Technical Justification & Rejected Alternatives

1. **Plate Detector (`YoloV9OnnxPlateDetector`)**:
   - Dedicated end-to-end license plate detector (`(1, 3, 384, 384)` input, `[N, 7]` `[batch, x1, y1, x2, y2, cls, score]` output) rather than a generic COCO vehicle detector.
   - Runs directly on `onnxruntime` CPU (`52.4 ms` mean warm latency) without PyTorch or Ultralytics runtime dependencies.
   - `OpenCVHeuristicPlateDetector` is retained only as an explicit non-ML baseline/fallback interface (`confidence=None`).
2. **Arabic OCR (`PaddleOnnxArabicOCREngine`)**:
   - **Selected**: PP-OCRv5 DBNet (`ch_PP-OCRv5_det_mobile.onnx`) + PP-OCRv5 Arabic mobile CTC recognizer (`arabic_PP-OCRv5_rec_mobile.onnx`, 747-character dictionary embedded in ONNX `character` metadata covering all Arabic letters, Arabic-Indic digits `٠-٩`, and Western digits `0-9`).
   - **Rejected**:
     - *Tesseract (`pytesseract`)*: Poor accuracy on non-document stylized plate glyphs, requires external native executable packaging, and breaks easily on two-column Egyptian plates.
     - *EasyOCR*: Requires bundling `torch` + `torchvision` (hundreds of MB in PyInstaller) and exhibits slow CPU latency.
     - *Native PaddlePaddle (`paddlepaddle` + `paddleocr`)*: Heavy C++/MKL/OpenVINO DLL graph with severe PyInstaller Windows bundling issues; ONNX Runtime achieves identical inference using `onnxruntime` (`34.52 MB` bundled) and pure OpenCV DBNet contour postprocessing (zero `pyclipper`/`shapely` dependencies).
     - *`arabic_PP-OCRv4_rec_mobile.onnx`*: Empirically tested on tight synthetic Egyptian plates and observed dropping/interleaving digits with Arabic letters (`'12ب34 ج  '`), whereas `arabic_PP-OCRv5_rec_mobile.onnx` achieved clean character separation (`92–99.8%` confidence) once its visual-LTR CTC ordering is decoded properly.

---

## 4. Arabic Unicode, Reading Direction, and Normalization

1. **Empirical CTC Output Direction (`anpr/ocr_engine.py :: visual_ltr_to_logical`)**:
   - Probing `arabic_PP-OCRv5_rec_mobile.onnx` directly proved that its CTC decoder emits tokens in **visual left-to-right** image column order (`x=0` to `x=W`).
   - Digit runs (`0-9`, `٠-٩`) are already left-to-right; contiguous Arabic letter runs appear reversed visually (e.g., `'ج ب أ'` for logical `'أ ب ج'`).
   - Furthermore, when DBNet splits wide-spaced Egyptian Arabic letters into separate bounding boxes, Arabic boxes must be ordered **right-to-left** (descending `bbox.x1`) while digit boxes remain left-to-right (ascending `bbox.x1`).
   - `visual_ltr_to_logical()` reverses only contiguous Arabic-letter segments and aligns character confidences in sync—never blindly reversing mixed strings.
2. **Deterministic Normalization (`anpr/normalizer.py :: normalize_plate_text`)**:
   - Applies `unicodedata.normalize("NFC", text)`.
   - Strips Arabic diacritics (`U+064B..U+065F`, `U+0670`), tatweel (`U+0640`), invisible BiDi control marks (`\u200B-\u200F`, `\u202A-\u202E`, `\u2066-\u2069`, `\uFEFF`), and punctuation noise.
   - Maps Arabic-Indic (`٠..٩`) and Persian (`۰..۹`) digits to Western ASCII (`0..9`) for canonical `normalized_text` (`"أ ب ج 4521"`) and provides `display_arabic_text` with Arabic-Indic digits (`"أ ب ج ٤٥٢١"`).
   - **Zero Silent Character Substitution**: Never rewrites one Arabic letter into a visually similar letter (e.g., `ح` is never silently converted to `ج`).
   - Preserves `raw_ocr_text` separately from `normalized_text` and `edited_text`.
3. **Egyptian Format Validation (`anpr/validator.py :: validate_plate_text`)**:
   - Checks only verified Wikipedia / Egyptian Traffic Law (2008 & 2022) rules:
     - Restricted 17-letter Arabic set: `أ ب ج د ر س ص ط ع ف ك ل م ن ه و ي` (with configurable `allow_bare_alef=True` warning note for `ا`).
     - `egypt_cairo`: 3 digits + 3 allowed Arabic letters.
     - `egypt_giza`: 4 digits + 2 allowed Arabic letters.
     - `egypt_governorates`: 4 digits + 3 allowed Arabic letters.
   - Emits `status` (`"valid"`, `"unknown"`, or `"invalid"`) and clear warnings without modifying recognized text.
4. **Qt Bidirectional UI Rendering (`ui/pages/plate_recognition_page.py`)**:
   - Both the large plate readout `QLabel` and the editable `QLineEdit` use `Qt.LayoutDirection.RightToLeft` with `AlignRight` and `"Tahoma"` font, allowing native Arabic typing, cursor navigation, and mixed Arabic/digit display.
   - Per-character confidence chips wrap each token in Unicode LTR isolates (`\u2066...\u2069`) so `%` symbols do not jump visually across Arabic characters.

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

### Controlled Synthetic Egyptian Plate Benchmark

> **Important Honesty Notice:** No authorized real-world street Egyptian license plate dataset exists inside this repository. All quantitative metrics below were measured by running the **real ONNX models** (`yolo-v9-t-384-license-plates-end2end.onnx`, `ch_PP-OCRv5_det_mobile.onnx`, `arabic_PP-OCRv5_rec_mobile.onnx`) on a controlled synthetic benchmark (`8` vehicle scenes, `9` Egyptian plates across clean, low-light, Gaussian noise, uneven illumination, and multi-vehicle conditions, generated via `anpr/evaluation.py`). These numbers verify end-to-end model execution, pipeline integration, and decoding correctness; they **do not** establish real-world street accuracy under heavy occlusion, glare, worn plates, or extreme perspective.

- **Detection Precision**: `1.0000` (`9 TP / 9 predicted`)
- **Detection Recall**: `1.0000` (`9 TP / 9 ground truth`)
- **Mean Bounding-Box IoU**: `0.8220`
- **Missed Plate Rate**: `0.0000` | **False Detection Rate**: `0.0000`
- **Character Error Rate (CER)**: `0.0000` | **Character Accuracy**: `1.0000`
- **Exact Plate Match Accuracy**: `1.0000` | **End-to-End Accuracy**: `1.0000`
- **Tilted Synthetic Plate (`6°`) Fallback**: Automatic YOLOv9 detection missed the rotated synthetic bumper plate (`conf < 0.25`); **`recognize_manual_region()`** corrected the tilt (`affine deskew rotation`, `-5.4°`) and recognized the plate cleanly (`95.2%` OCR confidence).

### Measured Windows CPU Resource Usage

- **Cold ONNX Model Load Time**: `626.1 ms` total (`323.4 ms` YOLOv9 detector + `302.8 ms` PP-OCRv5 DBNet/Arabic Rec)
- **Warm Mean Detection Latency**: `52.4 ms` per image
- **Warm Mean OCR + Postprocess Latency**: `902.8 ms` per image (evaluates up to 4 preprocessing variants)
- **Warm End-to-End Latency**: `955.7 ms` per image
- **Process RSS RAM**: `63.90 MB` baseline -> `134.18 MB` with all 3 ONNX sessions loaded (`+70.28 MB` delta)
- **CPU Utilization**: `349.4%` single-core equivalent during parallel ONNX Runtime CPU inference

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
