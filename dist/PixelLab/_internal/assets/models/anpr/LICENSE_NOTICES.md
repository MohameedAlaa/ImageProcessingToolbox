# ANPR Model Weights — Provenance & License Notices

The ONNX models in `assets/models/anpr/` are verified, locally stored inference weights used by PixelLab's offline Arabic License Plate Recognition feature.

1. **`yolo-v9-t-384-license-plates-end2end.onnx`** (7,771,218 bytes / 7.41 MB)
   - **Source**: `ankandrew/open-image-models` (`https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx`)
   - **SHA-256**: `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8`
   - **License**: MIT License (code and weights); upstream plate training datasets CC BY 4.0.

2. **`ch_PP-OCRv5_det_mobile.onnx`** (4,819,576 bytes / 4.60 MB)
   - **Source**: `RapidAI/RapidOCR` v3.10.0 (`https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx`)
   - **SHA-256**: `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae`
   - **License**: Apache-2.0 License (PaddleOCR / RapidOCR).

3. **`arabic_PP-OCRv5_rec_mobile.onnx`** (8,023,828 bytes / 7.65 MB)
   - **Source**: `RapidAI/RapidOCR` v3.10.0 (`https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/arabic_PP-OCRv5_rec_mobile.onnx`)
   - **SHA-256**: `c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295`
   - **License**: Apache-2.0 License (PaddleOCR / RapidOCR).
