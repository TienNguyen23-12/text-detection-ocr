# Lộ Trình Code Theo Phase — Đồ Án Cuối Kỳ Xử Lý Ảnh Số (HCM-UTE)

- **Đề tài**: Nhận dạng chữ trong ảnh tài liệu (*Text Detection & OCR*)
- **Thành viên**:
  - **Nguyễn Thành Tiến** (`24110352`) — `170đ` thô (`1.1, 1.3, 2.1, 2.3, 2.4, 3.2, 3.4, 3.5`) → đạt trần `40/40/40`, tổng `100đ`
  - **Nguyễn Đặng Cao Tường** (`24110375`) — `160đ` thô (`1.2, 1.4, 1.5, 2.2, 2.5, 3.1, 3.3`) → đạt trần `40/40/40`, tổng `100đ`
- **Giáo trình bám sát**: `../digital-image-processing-agent-handbook.md` (14 mục chuẩn Gonzalez & Woods, phù hợp SV năm 3 mới học Xử lý ảnh số)
- **Dataset (lần train v11: nạp 27.830 ảnh từ 9 nguồn, còn 26.577 ảnh sau làm sạch và cộng 2 ảnh feedback; chia train 19.136 / validation 2.126 / test 5.315)**:
  1. **ICDAR 2015** (`icdar`) — chữ trong cảnh tự nhiên / biển hiệu ngoài trời
  2. **SROIE 2019** (`sroie`) — ảnh hóa đơn scan thực tế
  3. **FUNSD** (`funsd`) — ảnh biểu mẫu / tài liệu scan nhiều trường văn bản
  4. **TextOCR** (`textocr`, `max_samples=8000`) — tập chữ cảnh tự nhiên quy mô lớn nhiều mật độ/kích thước
  5. **COCO-Text v2.0** (`cocotext`, `max_samples=6000`) — chữ ngoài trời trên nền phức tạp, chữ nhỏ/xa
  6. **SCUT-CTW1500** (`ctw1500`) — chữ uốn cong, nhãn đa giác nhiều đỉnh (có trong cấu hình nhưng v11 không nạp được)
  7. **Total-Text** (`totaltext`) — chữ nghiêng / uốn cong trong cảnh tự nhiên (v11 nạp 1.255 ảnh nhưng bước làm sạch loại hết)
  8. **IIIT5K-Words** (`word_crop`) — từ cắt sẵn đa kiểu chữ / phông nền
  9. **SynthText Cropped** (`word_crop`, `max_samples=5000`) — dữ liệu chữ tổng hợp tăng cường đa ánh sáng/góc nhìn
  10. **CORD** — 800 ảnh hóa đơn
  11. **Feedback Dataset** (`icdar`, `train_only: true`) — 2 mẫu lưu từ app `PyQt6`. Hóa đơn trong `data/samples/` là ảnh lấy từ mạng (watermark Foody), chỉ dùng để thử; nhóm chưa có ảnh tự chụp
- **Huấn luyện**: Kaggle GPU `T4 x2` (`configs/kaggle.yaml`) cho mạng **Deep CNN cơ bản (Mục 12.2)** dùng bộ đệm `uint8` RAM-pool + **Sobel Hard-Negative Mining (Mục 3.4)** + cân bằng tối đa `150,000` patch/nguồn → tải weights `.pth` & biểu đồ `loss/accuracy` về máy
- **Đối chiếu nâng cao**: Bổ sung **OpenCV Pretrained EAST (`.pb`)** qua `cv2.dnn` chỉ để chạy so sánh benchmark & hỗ trợ Demo trên ảnh cảnh ngoài trời nền rối (không tự code/train EAST hay CRNN/CRAFT)
- **Demo**: `PyQt6` Desktop (Ảnh / Video / Camera + dải ảnh trung gian từng bước DIP)

---

## Bảng Ánh Xạ 15 Tiêu Chí Phiếu Điểm → Người Phụ Trách

| Mục | Nội dung chính | Người phụ trách | Phase liên quan |
| :--- | :--- | :--- | :--- |
| **1.1** | Đặt vấn đề, phân tích bài toán & kiến trúc hệ thống | **Tiến** (`24110352`) | Phase 1, Phase 2 |
| **1.2** | Tiền xử lý & tăng cường ảnh cổ điển DIP (HSI-I, lọc không gian/tần số, Otsu, Morphology, Deskew) | **Tường** (`24110375`) | Phase 3A, Phase 4B |
| **1.3** | Mô hình Detection & OCR (Classical Morphology + Deep CNN Mục 12.2 + Tesseract + OpenCV EAST `.pb` đối chiếu) | **Tiến** (`24110352`) | Phase 4A, Phase 4B |
| **1.4** | Cải tiến lai DIP kết hợp mô hình (tối ưu tiền xử lý ảnh & ROI trước OCR, ablation từng bước DIP) | **Tường** (`24110375`) | Phase 3A, Phase 5A |
| **1.5** | Ứng dụng Demo Desktop `PyQt6` (Ảnh / Video / Camera + ảnh trung gian + kết quả OCR) | **Tường** (`24110375`) | Phase 5B |
| **2.1** | Hệ thống đa tập dữ liệu, **26.577 ảnh** ở lần train v11 (**ICDAR 2015, SROIE 2019, FUNSD, CORD, TextOCR, COCO-Text v2, IIIT5K, SynthText Cropped, Feedback**; ảnh tự chụp chưa có), thống kê, split `train/val/test`, Resize/Normalize/Augmentation | **Tiến** (`24110352`) | Phase 3B, Phase 4B |
| **2.2** | Bộ chỉ số đánh giá định lượng (`IoU`, `Precision`, `Recall`, `F1`, `mAP`, `Word Accuracy`, `CER`, `WER`, `FPS`) | **Tường** (`24110375`) | Phase 5A |
| **2.3** | Phân tích trực quan ca đúng / ca sai & hạn chế của dữ liệu / thuật toán | **Tiến** (`24110352`) | Phase 5A |
| **2.4** | So sánh định lượng các cấu hình (Baseline cổ điển vs DIP cổ điển vs DIP + Deep CNN vs OpenCV EAST `.pb`) | **Tiến** (`24110352`) | Phase 4A, Phase 5A |
| **2.5** | Thí nghiệm độ bền vững (nhiễu muối tiêu, nhiễu Gauss, mờ chuyển động, thiếu sáng, nghiêng) & Ablation DIP | **Tường** (`24110375`) | Phase 3B, Phase 5A |
| **3.1** | Cấu trúc báo cáo khoa học 8 chương (`>= 40` trang) & trình bày phần thuật toán / thực nghiệm | **Tường** (`24110375`) | Phase 6 |
| **3.2** | Khảo sát tổng quan, so sánh & đánh giá các giải pháp hiện có | **Tiến** (`24110352`) | Phase 6 |
| **3.3** | Hệ thống sơ đồ pipeline, bảng biểu, biểu đồ train & ảnh trung gian đánh số chuẩn từ `outputs/` | **Tường** (`24110375`) | Phase 6 |
| **3.4** | Chuẩn hóa trích dẫn tài liệu tham khảo theo chuẩn **IEEE** | **Tiến** (`24110352`) | Phase 6 |
| **3.5** | Định dạng, canh lề, mục lục tự động & kiểm duyệt chất lượng văn bản Word | **Tiến** (`24110352`) | Phase 6 |

---

## Tổng Quan Luồng Chạy Theo Phase

```text
Phase 1: Chốt đề & Phân công (1.1 Tiến | Chung: Tiến & Tường)
                           │
                           ▼
Phase 2: Core OOP/SOLID (Tiến: models/interfaces/pipeline | Tường: image_utils/configs)
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
 Phase 3A: Tiền xử lý DIP         Phase 3B: Dataset ICDAR2015
 (1.2, 1.4 - Tường)               (2.1 - Tiến | 2.5 - Tường)
           └───────────────┬───────────────┘
                           ▼
     Phase 4A: Detection & OCR theo giáo trình .md + EAST .pb
     (Classical, Deep CNN Mục 12.2, Tesseract, EAST .pb - Tiến)
                           │
                           ▼
     Phase 4B: Train Deep CNN Kaggle GPU & Xuất Ảnh Minh Họa
     (Tiến: config_loader + train CNN | Tường: visualize_steps + ảnh tự chụp)
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
 Phase 5A: Eval, Benchmark & Ablation   Phase 5B: Demo PyQt6
 (Tiến: 2.3, 2.4 | Tường: 1.4, 2.2, 2.5)   (1.5 - Tường)
           └───────────────┬───────────────┘
                           ▼
     Phase 6: Báo cáo >= 40 trang & Video vấn đáp
     (Tiến: 3.2, 3.4, 3.5 | Tường: 3.1, 3.3)
```

---

## Chi Tiết Từng Phase & Người Phụ Trách Từng File

### Phase 1 — Chốt Đề Tài, Phân Công & Công Nghệ `[ĐÃ XONG]`
- **Phụ trách chính**: **Tiến** (`1.1` phân tích bài toán & kiến trúc) & **Tường** (chốt phân công, công nghệ Demo & dataset).
- **Đầu ra**:
  - Chốt bảng phân chia Phiếu điểm (`170đ` Tiến / `160đ` Tường, điều chỉnh ngày 2026-12-23 từ `165đ` / `165đ` → đều đạt trần `40/40/40`, tổng `100đ`).
  - Chốt kiến thức bám sát `digital-image-processing-agent-handbook.md` (HSI, lọc không gian/tần số, Hình thái học, Canny/Otsu, Deep CNN Mục 12.2) kết hợp Tesseract OCR và OpenCV Pretrained EAST (`.pb`) đối chiếu.
  - Chốt Demo `PyQt6` và huấn luyện mạng Deep CNN trên Kaggle GPU.

---

### Phase 2 — Bộ Khung Dự Án & Core OOP/SOLID `[ĐÃ XONG]`
- **Phụ trách từng file**:
  - **Tiến** (`1.1`, `1.3`):
    - `src/core/models.py` (`BoundingBox`, `PipelineStageArtifact`, `RecognizedText`, `PipelineResult`, `EvaluationMetrics`)
    - `src/core/interfaces.py` (`BasePreprocessor`, `BaseTextDetector`, `BaseTextRecognizer`, `BaseEvaluator`)
    - `src/pipeline/ocr_pipeline.py` (`TextDetectionOCRPipeline`)
    - `tests/test_core.py`
  - **Tường** (`1.2`, `1.5`):
    - `src/core/image_utils.py` (`to_float32`, `ensure_uint8`, `ensure_bgr`, `to_grayscale`, `bgr_to_rgb`, `bgr_to_hsi`, `hsi_to_bgr`, `crop_bounding_box`, `draw_ocr_overlay`)
    - `configs/default.yaml`, `requirements.txt`

---

### Phase 3A — Tiền Xử Lý & Tăng Cường Ảnh Cổ Điển Bám Giáo Trình `.md` `[ĐÃ XONG — ĐỒNG BỘ HANDBOOK]`
- **Phụ trách chính**: **Tường** (`1.2`, `1.4`)
- **Kiến thức bám sát `digital-image-processing-agent-handbook.md`**:
  - Mục 6.1–6.2 & Mục 13: Xử lý ảnh màu trên **kênh `I` của không gian màu `HSI`**, giữ nguyên `H` và `S` để không lệch tông màu.
  - Mục 3.1, 3.2 & 3.4: Biến đổi Gamma ($s = c r^\gamma$), lọc trung vị (nhiễu muối tiêu), lọc Gaussian (`kernel >= ceil(6*sigma)` lẻ, `BORDER_REFLECT`), cân bằng lược đồ toàn cục (HE), CLAHE (Mục 13), Unsharp Masking / Highboost.
  - Mục 4.2 & 4.4: Lọc đồng cấu (Homomorphic Filtering) đệm `2M × 2N` xử lý chiếu sáng không đều.
  - Mục 5.3 & 5.4: Lọc trung vị thích nghi (Adaptive Median 2 cấp A/B) và khôi phục mờ chuyển động bằng lọc Wiener tham số $K$ đệm `2M × 2N`.
  - Mục 9.1, 9.3 & 10.2: Phân ngưỡng Otsu, phân ngưỡng cục bộ, Hình thái học (`open`, `close`, `tophat`, `blackhat`), chỉnh nghiêng (`Deskew`).
- **Files do Tường phụ trách**:
  - `src/preprocessing/base.py` (`LuminancePreprocessor` dùng không gian `HSI`)
  - `src/preprocessing/denoise.py` (`MedianDenoisePreprocessor`, `GaussianDenoisePreprocessor`, `AdaptiveMedianDenoisePreprocessor`)
  - `src/preprocessing/contrast.py` (`HistogramEqualizationPreprocessor`, `ClaheContrastPreprocessor`, `HomomorphicIlluminationPreprocessor`, `UnsharpMaskPreprocessor`, `GammaContrastPreprocessor`)
  - `src/preprocessing/restoration.py` (`WienerDeblurPreprocessor`)
  - `src/preprocessing/binarization.py` (`OtsuThresholdPreprocessor`, `AdaptiveThresholdPreprocessor`, `MorphologyCleanupPreprocessor`)
  - `src/preprocessing/geometry.py` (`DeskewPreprocessor`)
  - `tests/test_preprocessing.py`

---

### Phase 3B — Đa Dataset (26.577 Ảnh Ở Lần Train v11), Augmentation & Kaggle Config `[ĐÃ XONG]`
- **Phụ trách chính**: **Tiến** (`2.1`) & **Tường** (chuẩn bị `2.5`)
- **Files do Tiến phụ trách**:
  - `src/evaluation/dataset.py` (`ICDAR2015DatasetLoader`: hỗ trợ tự động **ICDAR 2015**, **SROIE 2019**, **FUNSD JSON**, **TextOCR JSON**, **COCO-Text v2**, **CTW1500**, **Total-Text YOLO**, **CORD JSON**, **IIIT5K / SynthText word-crop** qua `load_from_root` & `load_multiple`, duyệt thư mục `os.scandir` dừng sớm, giới hạn `max_samples`, split `train/val/test`, xuất `dataset_summary.json` theo từng nguồn & `dataset_splits.csv`)
  - `src/preprocessing/augmentation.py` (`DocumentAugmentor`: `resize_with_pad`, `normalize_zero_one`, `adjust_brightness_contrast`, `rotate`, `add_salt_pepper_noise`, `add_gaussian_noise`, `add_motion_blur` — đúng Mục 5.2 & 5.4)
  - `configs/kaggle.yaml`
  - `tests/test_dataset.py`

---

### Phase 4A — Xây Dựng Mô Hình Detection & Recognition `[ĐÃ XONG]`
- **Phụ trách chính**: **Tiến** (`1.3`, `2.4`) *(Tường song song thu thập bộ ảnh tài liệu/hóa đơn/biển hiệu thực tế tự chụp)*
- **Mục tiêu**: Bám sát 100% kiến thức SV năm 3 trong `digital-image-processing-agent-handbook.md` (Mục 3.4, 9, 10, 11.2, 12.1, 12.2) + 1 detector pretrained OpenCV EAST (`.pb`) đối chiếu; kế thừa chuẩn `BaseTextDetector` & `BaseTextRecognizer`.
- **Files do Tiến phụ trách**:
  - `src/detection/classical.py`: `ClassicalMorphologyTextDetector` (Mục 3.4, 9, 10: Sobel/Canny → Otsu → `MORPH_CLOSE` ngang → `findContours` / Connected Components → lọc box theo tỉ lệ hình học — dùng cho **Baseline `2.4`**)
  - `src/detection/text_region_cnn.py`: `TextRegionCNN` + `HybridCNNTextDetector` (Mục 12.2: mạng Deep CNN cơ bản gồm `Conv2D + ReLU + MaxPool2D` → `Flatten` → `Linear + Softmax`, `CrossEntropyLoss` + `Adam`; nhận vùng ứng viên cổ điển và phân loại `Text` vs `Non-Text` để loại bỏ false positives)
  - `src/detection/east_pretrained.py`: `OpenCVEastTextDetector` (chỉ nạp model pretrained `frozen_east_text_detection.pb` có sẵn qua `cv2.dnn.readNet` + `NMSBoxes` để chạy **so sánh benchmark** và hỗ trợ **Demo** trên ảnh cảnh ngoài trời phức tạp — không tự code/train kiến trúc EAST)
  - `src/recognition/tesseract_ocr.py`: `TesseractTextRecognizer` (bọc `pytesseract` đọc văn bản từ ROI đã tiền xử lý DIP)
  - `src/recognition/character_cnn.py` *(bám Mục 11.2, 12.1 & 12.2)*: `CharacterCNNNet` + `CharacterCNNRecognizer` (tách ký tự bằng Connected Components Mục 9.2 rồi phân loại bằng Deep CNN cơ bản Mục 12.2; kèm bộ phân loại cổ điển **7 Hu Moments + Minimum Distance Mục 11.2 & 12.1** để so sánh đối chiếu)
  - `tests/test_models.py`: Test detector cổ điển trên ảnh chữ giả lập, test forward/predict của `TextRegionCNN`, `HybridCNNTextDetector`, `CharacterCNNRecognizer`, và mock test cho `OpenCVEastTextDetector` & `TesseractTextRecognizer`
- **Điều kiện xong Phase 4A**: Toàn bộ unit test cũ + `test_models.py` pass, commit `feat(models): add classical, Deep CNN, Tesseract, and pretrained EAST modules`.

---

### Phase 4B — Pipeline Train Deep CNN Trên Kaggle GPU & Sinh Ảnh Minh Họa `[ĐÃ TRAIN v11 — CÒN THIẾU ẢNH TỰ CHỤP]`
- **Phụ trách song song theo file**:
  - **Tiến** (`1.3`, yêu cầu biểu đồ train của PDF mục 2):
    - `src/pipeline/config_loader.py`: Load và merge `configs/default.yaml` + `configs/kaggle.yaml`
    - `src/pipeline/train_text_cnn.py`: Trích patch `Text` / `Non-Text` dạng `uint8` RAM-pool + **Sobel Hard-Negative Mining (Mục 3.4)** + giới hạn `max_patches_per_source` từ các nguồn dữ liệu trong `configs/kaggle.yaml` (v11 dùng 26.577 ảnh), train `TextRegionCNN` (Mục 12.2) trên Kaggle GPU `T4 x2` (`nn.DataParallel`, `batch_size=128`) bằng `CrossEntropyLoss` + `Adam`, lưu `best_text_cnn.pth`, `history.csv`, vẽ biểu đồ `Train/Val Loss` & `Accuracy`
  - **Tường** (`1.2`, `3.3`, kèm hình phân bố dataset cho `2.1` của Tiến):
    - `src/evaluation/visualize_steps.py`: Xuất lưới ảnh trước/sau từng bước tiền xử lý DIP (HSI-I, Median/Gaussian, HE vs CLAHE, Homomorphic, Unsharp, Otsu, Morphology, Deskew) và biểu đồ thống kê phân bố dataset vào `outputs/`
    - Thu thập & chuẩn hóa ~20–30 ảnh tài liệu / hóa đơn / biển hiệu tự chụp để kiểm thử thực tế
- **Điều kiện xong Phase 4B**: Train xong `TextRegionCNN` trên Kaggle, tải `best_text_cnn.pth` + `history.csv` + ảnh biểu đồ và ảnh minh họa tiền xử lý về `outputs/`.
- **Kết quả v11**: epoch tốt nhất 25 (`val_loss` 0,1985); trên 177.067 patch test: accuracy 95,94%, precision 97,75%, recall 95,54%, F1 96,63%.
- **Trọng số đang dùng (từ 2026-12-25)**: lấy trọng số của lần train Kaggle có thêm khung do chính bộ tìm khung đề xuất (nhánh `train`, commit `fc5a8fc`), rồi train tiếp 4 epoch trên CPU, nửa mỗi batch là bản làm hỏng của 107 biểu mẫu training. Cùng code, F1 trên 50 biểu mẫu test từ 0,748 (v11) lên 0,815, CER đầu-cuối từ 0,462 xuống 0,416. Bản v11 lưu ở `outputs/best_text_cnn_v11.pth`; script và dữ liệu ở `outputs/text_cnn_finetune/` (không có trong Git). `train_text_cnn.py` không tạo lại được file này, và phiên Kaggle hoàn tất gần nhất (phiên 13) là bản khác, kém với ảnh mờ chuyển động.
- **Còn lại**: bộ 20–30 ảnh tự chụp có nhãn (hiện chưa có ảnh nào); chạy lại biểu đồ phân bố dataset (hiện chỉ tính 1.775 ảnh).

---

### Phase 5A — Bộ Đánh Giá, So Sánh 4 Cấu Hình & Ablation `[XONG CODE — ĐÃ ĐO 50 BIỂU MẪU FUNSD, CHƯA ĐO HÓA ĐƠN]`
- **Phụ trách song song theo file (tách file rõ để không xung đột git)**:
  - **Tiến** (`2.3`, `2.4`, viết code độ đo cho `2.2`):
    - `src/evaluation/metrics.py` (`OCREvaluator` kế thừa `BaseEvaluator`: `IoU`, `Precision`, `Recall`, `F1`, `mAP`, `Word Accuracy`, `CER`, `WER`, `FPS`)
    - `src/evaluation/benchmark.py`: Chạy batch trên tập test, xuất bảng CSV so sánh **4 cấu hình** + lưu ảnh trực quan ca đúng / ca sai vào `outputs/`:
      1. **Baseline cổ điển thuần**: `ClassicalMorphologyTextDetector` → `Tesseract` (không tiền xử lý nâng cao)
      2. **Cổ điển + Tiền xử lý DIP**: `DIP (HSI-I, Denoise, Contrast, Deskew)` → `ClassicalMorphologyTextDetector` → `Tesseract`
      3. **Lai DIP + Deep CNN (Mục 12.2)**: `DIP` → `HybridCNNTextDetector` (`TextRegionCNN`) → Tiền xử lý ROI → `Tesseract`
      4. **Đối chiếu Pretrained Deep Detector**: `DIP` → `OpenCVEastTextDetector (.pb)` → Tiền xử lý ROI → `Tesseract`
    - `tests/test_evaluation.py` (test `OCREvaluator` & `benchmark`)
  - **Tường** (`1.4`, `2.2`, `2.5`):
    - Nắm và vấn đáp mục `2.2`: các độ đo trong `src/evaluation/metrics.py` và kết quả thực nghiệm từ `src/evaluation/benchmark.py` (code do Tiến viết)
    - `src/evaluation/ablation.py`: Chạy thí nghiệm **Ablation** (bật/tắt từng bước tiền xử lý DIP để đo đóng góp của từng bước) và **Độ bền vững (Robustness)** trên ảnh bị thêm nhiễu muối tiêu, nhiễu Gauss, mờ chuyển động, thiếu sáng và xoay nghiêng
    - Unit test cho `ablation.py` trong `tests/test_ablation.py`
- **Cách chấm**: nhãn và dự đoán đều được gộp thành dòng bằng cùng một quy tắc; dự đoán nằm trên vùng `###` được bỏ qua; EAST chạy ở `1280×1280`.
- **Kết quả tìm khung ngày 2026-12-26** (IoU ≥ 0,5):

| Cấu hình | P / R / F1, 50 biểu mẫu FUNSD test | F1, 1 hóa đơn mẫu |
| :--- | :--- | :--- |
| 1. Baseline Sobel | 0,751 / 0,608 / 0,672 | 0,885 |
| 2. DIP + Sobel | 0,753 / 0,607 / 0,672 | 0,885 |
| 3. DIP + Deep CNN | **0,851** / **0,782** / **0,815** | **0,981** |
| 4. DIP + EAST `.pb` | 0,727 / 0,740 / 0,734 | 0,868 |

- **Độ bền của cấu hình 3 trên 50 biểu mẫu** (không DIP → có DIP): muối tiêu 0,288 → 0,799; nghiêng 8° 0,175 → 0,812; các điều kiện khác DIP không cải thiện rõ.
- **Chọn bộ lọc theo loại nhiễu (2026-12-26)**: bước khôi phục thích nghi dùng trung vị 3×3 cho muối tiêu và lọc Gauss nhẹ (σ = 0,5, kernel 3×3) cho nhiễu Gauss; trước đó dùng trung vị cho cả hai. Trên 50 biểu mẫu test có nhiễu Gauss, F1 của cấu hình 3 từ 0,784 lên 0,810 (thêm 0,011 đến 0,041), ngang với khi không dùng DIP (0,812); EAST từ 0,452 lên 0,631; cấu hình 2 không đổi. Bộ lọc được chọn trên 42 biểu mẫu training; chưa đo trên ảnh chụp thật có nhiễu.
- **Kết quả đọc chữ ngày 2026-12-26**, 50 biểu mẫu FUNSD test (cần `data/models/tessdata/eng.traineddata`):

| Cấu hình | CER đầu-cuối | CER dòng đã khớp | Tỉ lệ dòng khớp đọc đúng hết |
| :--- | :--- | :--- | :--- |
| 1. Baseline Sobel | 0,814 | 0,119 | **0,559** |
| 2. DIP + Sobel | 0,833 | **0,117** | 0,552 |
| 3. DIP + Deep CNN | **0,416** | 0,128 | 0,482 |
| 4. DIP + EAST `.pb` | 0,865 | 0,440 | 0,208 |

- **Cấu hình 3 so với baseline**: precision cao hơn 0,099, recall cao hơn 0,174, F1 cao hơn 0,143 (khoảng tin cậy 95%: 0,112 đến 0,175) và CER đầu-cuối thấp hơn 0,398, cả bốn đều chắc chắn.
- **Cấu hình 3 so với EAST**: precision cao hơn 0,123 (0,072 đến 0,174), recall cao hơn 0,042 (0,011 đến 0,073), F1 cao hơn 0,081 (0,044 đến 0,119), cả ba đều chắc chắn. Khi trình bày cần nói rõ: EAST dùng nguyên bản có sẵn, còn CNN được train trên phần training của cùng bộ biểu mẫu; 50 biểu mẫu test cũng được dùng để so các vòng train nên mức tăng có thể hơi lạc quan.
- **Cấu hình 3 thua ở đâu**: CER và tỉ lệ đọc đúng hết trên dòng đã khớp kém cấu hình 1 và 2 một chút. CER đầu-cuối 0,416 gồm chữ bỏ sót 0,169, khung thừa 0,140 và đọc sai 0,107.
- **Tách khối dính nhiều dòng** (`_separate_stacked_lines`, phép mở 24×1) và nâng giới hạn rộng/cao từ 40 lên 60: F1 của cấu hình 3 tăng từ 0,692 lên 0,746, CER đầu-cuối giảm từ 0,601 còn 0,474 (đo ngày 2026-12-23 với trọng số v11). Các giá trị được chọn trên biểu mẫu training.
- **Khối cao chỉ có một dòng chữ** (thường là mép giấy dính vào chữ): chỉ giữ dòng đó khi khối cao từ 8 lần dòng trở lên. F1 trên 149 biểu mẫu training từ 0,760 lên 0,762 (trọng số v11).
- **Phóng ảnh nhỏ** (`ResizeLongSidePreprocessor(min_long_side=640)`): ảnh có cạnh dài dưới 640 px được phóng lên 640 px. Trên vùng cắt từ biểu mẫu test thu nhỏ còn một nửa, F1 từ 0,659 lên 0,851 (thêm 0,126 đến 0,265); ảnh nhỏ mà chữ không nhỏ thì chưa thấy khác biệt chắc chắn.
- **Ablation tìm khung của cấu hình 3 trên 7 loại ảnh** (bảng đầy đủ trong `README.md`): bỏ chỉnh nghiêng thì F1 ảnh nghiêng còn 0,175; bỏ khôi phục thích nghi thì F1 ảnh muối tiêu còn 0,288; flat-field không đổi điểm nào, CLAHE đổi F1 nhiều nhất 0,002; lọc Wiener làm hỏng mọi loại trừ ảnh mờ chuyển động, ở đó hơn 0,008 nhưng chưa đủ chắc (0,782 → 0,789). Bước resize không tác động lên các biểu mẫu này vì chúng dài 1000 px.
- **Còn lại**: chạy benchmark có OCR trên phần test của hóa đơn; đo bước resize trên ảnh dài hơn 1200 px; xuất ma trận nhầm lẫn của CNN.

---

### Phase 5B — Ứng Dụng Demo Desktop `PyQt6` `[XONG CODE — CHƯA THỬ CAMERA THẬT]`
- **Phụ trách chính**: **Tường** (`1.5`)
- **Files do Tường phụ trách**:
  - `src/app/worker.py`: `PipelineWorker(QThread)` chạy `TextDetectionOCRPipeline` tách luồng để video/camera không giật
  - `src/app/qt_app.py`: `MainWindow` gồm chọn nguồn (**Ảnh / Video / Camera**), chọn cấu hình (**Baseline cổ điển / DIP + Cổ điển / DIP + Deep CNN / DIP + OpenCV EAST `.pb`**), khung ảnh/video kết quả + FPS, dải ảnh trung gian từng bước tiền xử lý DIP, bảng kết quả text OCR + độ tin cậy
- **Điều kiện xong Phase 5B**: Mở app `PyQt6`, nạp ảnh/video/camera chạy mượt, hiển thị đủ ảnh trung gian từng bước DIP và kết quả OCR.
- **Đã sửa ngày 2026-12-23**: khung bị lệch trên video/camera khi khung hình nghiêng; thiếu weights CNN hoặc lỗi Tesseract không được báo; cấu hình 2 và 4 khác benchmark (với ảnh tĩnh); app hỏi trước khi tải mẫu lên Kaggle.
- **Còn lại**: thử với camera thật. Video/camera vẫn chạy EAST ở `320×320`.

---

### Phase 6 — Báo Cáo Khoa Học (`>= 40` Trang) & Video Vấn Đáp `[TIẾP THEO]`
- **Phụ trách từng phần**:
  - **Tiến** (`3.2`, `3.4`, `3.5`): Viết phần khảo sát/đánh giá các giải pháp + phần mô hình/dataset/so sánh cấu hình của Tiến + chuẩn hóa trích dẫn **IEEE** + định dạng, canh lề, mục lục Word.
  - **Tường** (`3.1`, `3.3`): Hoàn thiện cấu trúc 8 chương báo cáo Word + viết phần tiền xử lý/độ đo/ablation/demo của Tường + chèn, đánh số toàn bộ sơ đồ pipeline, biểu đồ loss/acc, bảng so sánh và ảnh trung gian từ `outputs/`.
- **Hoàn tất nộp bài (Tiến & Tường)**:
  - Mỗi thành viên quay video vấn đáp riêng cho đúng các mục được phân công (`Tiến`: `1.1, 1.3, 2.1, 2.3, 2.4, 3.2, 3.4, 3.5`; `Tường`: `1.2, 1.4, 1.5, 2.2, 2.5, 3.1, 3.3`).
  - Điền link video, tên đề tài, thông tin nhóm vào `PHIẾU ĐIỂM ĐỒ ÁN CUỐI KỲ`.

---

## Bảng Phân Công Nhanh Theo Giai Đoạn & Nhánh Git Gợi Ý

| Giai đoạn | Tiến (`24110352`) | Tường (`24110375`) |
| :--- | :--- | :--- |
| **Phase 1** *(Xong)* | Phân tích bài toán & kiến trúc (`1.1`) | Chốt dataset, tiền xử lý, Demo `PyQt6` |
| **Phase 2** *(Xong)* | `src/core/{models,interfaces}.py`, `src/pipeline/ocr_pipeline.py`, `tests/test_core.py` | `src/core/image_utils.py`, `configs/default.yaml`, `requirements.txt` |
| **Phase 3A** *(Xong)* | Review & tích hợp vào pipeline | Toàn bộ `src/preprocessing/` chuẩn giáo trình `.md` (`1.2`, `1.4`) |
| **Phase 3B** *(Xong)* | `src/evaluation/dataset.py`, `augmentation.py`, `configs/kaggle.yaml` (`2.1`) | Chuẩn bị các dạng suy giảm ảnh cho `2.5` |
| **Phase 4A** *(Xong)* | Code `classical.py`, `text_region_cnn.py`, `east_pretrained.py`, `tesseract_ocr.py`, `character_cnn.py` (`feat/models`) | Thu thập ảnh tài liệu/hóa đơn/biển hiệu thực tế tự chụp |
| **Phase 4B** *(Còn ảnh tự chụp)* | Code `config_loader.py` + `train_text_cnn.py`, chạy train Kaggle GPU (`feat/kaggle-train`) | Code `visualize_steps.py` xuất ảnh `1.2` & `3.3`, hình phân bố dataset cho `2.1` (`feat/visuals`) |
| **Phase 5A** *(Xong code)* | Code `metrics.py` + `benchmark.py` so sánh 4 cấu hình & ca đúng/sai (`2.3`, `2.4`) (`feat/evaluation`) | Code `ablation.py` đánh giá độ bền vững & ablation DIP (`2.5`) (`feat/ablation`); vấn đáp độ đo (`2.2`) |
| **Phase 5B** *(Xong code)* | Hỗ trợ nối 4 cấu hình model vào UI | Code Demo `PyQt6` (`worker.py`, `qt_app.py`) (`feat/pyqt-demo`) |
| **Phase 6** *(Tiếp theo)* | Khảo sát, trích dẫn IEEE, định dạng Word (`3.2`, `3.4`, `3.5`) | Ghép báo cáo 8 chương + hình bảng (`3.1`, `3.3`) |

## Lệnh Chạy Kiểm Thử Chung

```bash
pip install -r requirements.txt
pytest -v
```
