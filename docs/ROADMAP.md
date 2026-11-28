# Lộ Trình Code Theo Phase — Đồ Án Cuối Kỳ Xử Lý Ảnh Số (HCM-UTE)

- **Đề tài**: Nhận dạng chữ trong ảnh tài liệu (*Text Detection & OCR*)
- **Thành viên**:
  - **Nguyễn Thành Tiến** (`24110352`)
  - **Nguyễn Đặng Cao Tường** (`24110375`)
- **Dataset**: ICDAR 2015 Scene Text Dataset + ảnh tài liệu / hóa đơn / biển quảng cáo thực tế
- **Huấn luyện**: Kaggle GPU (`configs/kaggle.yaml`) → tải weights `.pth` & biểu đồ về máy
- **Demo**: `PyQt6` Desktop (Ảnh / Video / Camera + ảnh trung gian từng bước)

---

## Tổng Quan Luồng Chạy Theo Phase

```text
Phase 1 (Chốt đề & Phân công) ──▶ Phase 2 (Core OOP/SOLID)
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
       Phase 3A: Tiền xử lý DIP                        Phase 3B: Dataset ICDAR2015
       (1.2, 1.4 - Tường)                              (2.1, Kaggle - Tường)
                 └───────────────────────┬───────────────────────┘
                                         ▼
                        Phase 4A: Detection & OCR Models
                        (Classical, EAST, CRNN, Tesseract - Tiến)
                                         │
                                         ▼
                        Phase 4B: Train Kaggle GPU & Xuất Ảnh
                        (Weights .pth, loss/acc charts, ảnh 1.2)
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
       Phase 5A: Eval, So sánh & Ablation              Phase 5B: Demo PyQt6
       (2.2, 2.3, 2.4 Tiến + 2.5 Tường)                (1.5 - Tường)
                 └───────────────────────┬───────────────────────┘
                                         ▼
                        Phase 6: Báo cáo ≥ 40 trang & Video vấn đáp
                        (3.1, 3.3 Tiến + 3.2, 3.4, 3.5 Tường)
```

---

## Chi Tiết Từng Phase

### Phase 1 — Chốt Đề Tài, Phân Công & Công Nghệ `[ĐÃ XONG]`
- **Phụ trách**: Tiến & Tường
- **Đầu ra**:
  - Chốt bảng phân chia Phiếu điểm (`165đ` Tiến / `165đ` Tường → đều đạt trần `40/40/40`, tổng `100đ`).
  - Chốt pipeline: Tiền xử lý DIP + EAST/Classical Detection + CRNN/Tesseract OCR.
  - Chốt Demo `PyQt6` và hướng train mô hình trên Kaggle GPU.

---

### Phase 2 — Bộ Khung Dự Án & Core OOP/SOLID `[ĐÃ XONG — commit e343ab7]`
- **Phụ trách**: Cả nhóm dùng chung
- **Files đã tạo**:
  - `requirements.txt`, `configs/default.yaml`
  - `src/core/models.py` (`BoundingBox`, `PipelineStageArtifact`, `RecognizedText`, `PipelineResult`, `EvaluationMetrics`)
  - `src/core/interfaces.py` (`BasePreprocessor`, `BaseTextDetector`, `BaseTextRecognizer`, `BaseEvaluator`)
  - `src/core/image_utils.py` (`to_float32`, `ensure_uint8`, `ensure_bgr`, `to_grayscale`, `bgr_to_rgb`, `crop_bounding_box`, `draw_ocr_overlay`)
  - `src/pipeline/ocr_pipeline.py` (`TextDetectionOCRPipeline`)
  - `tests/test_core.py` (**9/9 tests OK**)

---

### Phase 3A — Tiền Xử Lý & Tăng Cường Ảnh Cổ Điển `[ĐÃ XONG — commit ac285c5]`
- **Phụ trách chính**: **Tường** (`1.2`, `1.4`)
- **Kiến thức bám slide `MATERIAL/`**: Lọc không gian, xử lý kênh sáng `L` không lệch màu, DFT `2M × 2N`, Otsu, Morphology, chỉnh nghiêng.
- **Files đã tạo**:
  - `src/preprocessing/base.py` (`LuminancePreprocessor`)
  - `src/preprocessing/denoise.py` (`MedianDenoisePreprocessor`, `BilateralDenoisePreprocessor`)
  - `src/preprocessing/contrast.py` (`ClaheContrastPreprocessor`, `HomomorphicIlluminationPreprocessor`)
  - `src/preprocessing/binarization.py` (`OtsuThresholdPreprocessor`, `AdaptiveThresholdPreprocessor`, `MorphologyCleanupPreprocessor`)
  - `src/preprocessing/geometry.py` (`DeskewPreprocessor`)
  - `tests/test_preprocessing.py` (**9/9 tests OK**)

---

### Phase 3B — Dataset ICDAR 2015, Augmentation & Kaggle Config `[ĐÃ XONG — commit 68c33f4]`
- **Phụ trách chính**: **Tường** (`2.1`, chuẩn bị `2.5`)
- **Files đã tạo**:
  - `src/evaluation/dataset.py` (`ICDAR2015DatasetLoader`: đọc quad + nhãn, tự nhận cấu trúc Kaggle & local, split `train/val/test`, xuất `dataset_summary.json` & `dataset_splits.csv`)
  - `src/preprocessing/augmentation.py` (`DocumentAugmentor`: `resize_with_pad`, `normalize_zero_one`, `adjust_brightness_contrast`, `rotate`, `add_salt_pepper_noise`, `add_motion_blur`)
  - `configs/kaggle.yaml`
  - `tests/test_dataset.py` (**5/5 tests OK**)

---

### Phase 4A — Xây Dựng Mô Hình Detection & Recognition `[TIẾP THEO]`
- **Phụ trách chính**: **Tiến** (`1.3`, `2.4`)
- **Mục tiêu**: Code đơn giản đúng mức SV năm 3, kế thừa chuẩn `BaseTextDetector` & `BaseTextRecognizer`.
- **Files cần tạo**:
  - `src/detection/classical.py`: `ClassicalMorphologyTextDetector` (Sobel/Canny → Otsu → `MORPH_CLOSE` ngang → `findContours` → lọc box cho Baseline `2.4`)
  - `src/detection/east.py`: `EASTNet` + `EASTLoss` + `EASTTextDetector` (hỗ trợ cả `.pth` train từ Kaggle lẫn `.pb` qua `cv2.dnn.readNet` + `NMSBoxes`)
  - `src/recognition/crnn.py`: `CTCLabelCodec` + `CRNNNet` (CNN + BiLSTM + `CTCLoss`) + `CRNNTextRecognizer`
  - `src/recognition/tesseract_ocr.py`: `TesseractTextRecognizer` (bọc `pytesseract`)
  - `tests/test_models.py`: Test detector cổ điển trên ảnh chữ giả lập, test forward/loss/decode EAST & CRNN
- **Điều kiện xong Phase 4A**: Toàn bộ unit test cũ + `test_models.py` đều pass, commit `feat(models): add classical, EAST, CRNN, and Tesseract modules`.

---

### Phase 4B — Pipeline Train Kaggle GPU & Sinh Ảnh Minh Họa
- **Phụ trách song song**:
  - **Tiến**: Train mô hình EAST & CRNN trên Kaggle GPU (`1.3`, yêu cầu biểu đồ PDF mục 2)
  - **Tường**: Script xuất ảnh minh họa tiền xử lý & thống kê dataset (`1.2`, `2.1`, `3.3`)
- **Files cần tạo**:
  - `src/pipeline/config_loader.py`: Load và merge `configs/default.yaml` + `configs/kaggle.yaml`
  - `src/pipeline/train_east.py` & `src/pipeline/train_crnn.py`: Train trên Kaggle, lưu `best_east.pth` / `best_crnn.pth`, `history.csv`, vẽ biểu đồ `loss` & `accuracy/IoU`
  - `src/evaluation/visualize_steps.py`: Xuất lưới ảnh trước/sau tiền xử lý và biểu đồ phân bố dataset vào `outputs/`
- **Điều kiện xong Phase 4B**: Chạy train xong trên Kaggle, tải `.pth` + `history.csv` + ảnh biểu đồ về `outputs/`.

---

### Phase 5A — Bộ Đánh Giá, So Sánh Baseline & Ablation
- **Phụ trách song song**:
  - **Tiến** (`2.2`, `2.3`, `2.4`): Code `metrics.py` và chạy so sánh 3 cấu hình + phân tích ca đúng/sai
  - **Tường** (`1.4`, `2.5`): Chạy đánh giá độ bền vững (nhiễu, mờ, ánh sáng, nghiêng) & thí nghiệm ablation bỏ từng bước DIP
- **Files cần tạo**:
  - `src/evaluation/metrics.py` (`OCREvaluator`: `IoU`, `Precision`, `Recall`, `F1`, `mAP`, `Word Accuracy`, `CER`, `WER`, `FPS`)
  - `src/evaluation/benchmark.py`: Chạy batch trên tập test, xuất bảng CSV so sánh Baseline vs EAST gốc vs Pipeline cải tiến DIP + ảnh ca đúng/sai vào `outputs/`
  - `tests/test_evaluation.py`

---

### Phase 5B — Ứng Dụng Demo Desktop `PyQt6` *(Có thể làm song song với Phase 5A)*
- **Phụ trách chính**: **Tường** (`1.5`)
- **Files cần tạo**:
  - `src/app/worker.py`: `PipelineWorker(QThread)` chạy `TextDetectionOCRPipeline` tách luồng để video/camera không giật
  - `src/app/qt_app.py`: `MainWindow` tối giản gồm chọn nguồn (**Ảnh / Video / Camera**), chọn chế độ (**Baseline / Deep gốc / Cải tiến DIP**), khung video kết quả + FPS, dải ảnh trung gian từng bước, bảng text OCR
- **Điều kiện xong Phase 5B**: Mở app `PyQt6`, nạp ảnh/video/camera chạy mượt, hiển thị đủ ảnh trung gian và kết quả OCR.

---

### Phase 6 — Báo Cáo Khoa Học (≥ 40 Trang) & Video Vấn Đáp
- **Phụ trách**:
  - **Tiến** (`3.1`, `3.3`): Hoàn thiện cấu trúc 8 chương báo cáo Word + chèn/đánh số toàn bộ sơ đồ, bảng biểu, ảnh từ `outputs/`
  - **Tường** (`3.2`, `3.4`, `3.5`): Viết phần khảo sát/đánh giá giải pháp, chuẩn hóa trích dẫn **IEEE**, kiểm tra định dạng & canh lề Word
- **Hoàn tất nộp bài**:
  - Quay video vấn đáp riêng cho từng nội dung (`1.1`–`3.5`) và điền link + Đề tài + Nhóm vào `PHIẾU ĐIỂM ĐỒ ÁN CUỐI KỲ`.

---

## Phân Công Nhanh Theo Người & Nhánh Git Gợi Ý

| Giai đoạn | Tiến (`24110352`) | Tường (`24110375`) |
| :--- | :--- | :--- |
| **Phase 4A** | Code Baseline, EAST, CRNN, Tesseract (`feat/models`) | Chuẩn bị ảnh tài liệu/hóa đơn thực tế bổ sung cho tập test |
| **Phase 4B** | Chạy train EAST & CRNN trên Kaggle GPU (`feat/kaggle-train`) | Code `visualize_steps.py` xuất ảnh `1.2` & `2.1` (`feat/visuals`) |
| **Phase 5A & 5B** | Code `metrics.py` + `benchmark.py` (`feat/evaluation`) | Code Demo `PyQt6` + chạy thí nghiệm `2.5` (`feat/pyqt-demo`) |
| **Phase 6** | Ghép báo cáo 8 chương + hình bảng (`3.1`, `3.3`) | Khảo sát, IEEE, định dạng Word (`3.2`, `3.4`, `3.5`) |

## Lệnh Chạy Kiểm Thử Chung

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```
