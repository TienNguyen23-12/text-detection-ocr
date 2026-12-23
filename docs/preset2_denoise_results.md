# Preset 2 (DIP + Canny): vì sao F1 thấp và cách `dev` khắc phục

Đo ngày 2026-12-17 và 2026-12-18, chấm trên khung gốc (chưa gộp dòng). Từ 2026-12-23, cấu hình 2 dùng Sobel thay cho Canny, nên các số dưới đây chỉ mô tả bản cũ.

Chạy lại ngày 2026-12-23 từ commit `8d8ed75` và `ead9bf4`: Precision, Recall, F1, số khung, diện tích khung lớn nhất và cả bảng ảnh làm xấu của hai cột `main`, `dev` đều ra đúng như dưới đây. Hai cột có thêm Gaussian chưa kiểm lại được vì commit `131229b` không có trong kho chung. Hai dòng nhiễu nền và điểm cạnh cũng chưa kiểm được, vì kết quả phụ thuộc cách chọn vùng nền.

## Tóm tắt

- Trên `main` (`8d8ed75`), `dip_classical` chỉ đạt F1 0.32 trên ảnh mẫu, vì CLAHE khuếch đại nhiễu nền.
- `dev` (`ead9bf4`) đã sửa bằng cách chỉ chạy CLAHE khi ảnh thiếu tương phản, và khử nhiễu khi phát hiện nhiễu. F1 là 0.82.
- Một bản sửa khác (luôn Gaussian σ = 1.0 trước CLAHE, commit `131229b`) đã được thử nhưng **không đưa vào code**, để giữ một chuỗi DIP chung theo `dev`.

## Cách đo

- Ảnh: `data/samples/images/receipt_coopmart.jpg` (673×1200), ground truth 73 khung.
- Một khung được tính là đúng khi IoU ≥ 0.5 so với khung ground truth.
- Detector: `classical_canny` (ngưỡng 50/150, phép đóng 15×3).

## Trên ảnh gốc

| | `main` | Gaussian + CLAHE (không dùng) | `dev` |
|---|---|---|---|
| Precision | 0.59 | 0.83 | 0.76 |
| Recall | 0.22 | 0.86 | 0.88 |
| F1 | 0.32 | 0.85 | 0.82 |
| Số khung | 27 | 76 | 84 |
| Độ lệch chuẩn nhiễu trên nền giấy | 6.19 | 4.53 | 4.17 |
| Điểm cạnh Canny trên nền giấy | 1.68% | 1.23% | 1.14% |
| Diện tích khung lớn nhất / ảnh | **23.6%** | 2.5% | 2.0% |

Nhiễu nền được đo bằng độ lệch chuẩn của (ảnh xám − ảnh xám làm mờ σ = 2), trên vùng ngoài các khung ground truth.

## Vì sao F1 thấp trên `main`

CLAHE tăng tương phản cục bộ, nên tăng cả hạt nhiễu trên nền giấy. Canny dùng ngưỡng cố định bắt thêm cạnh giả ở nền. Phép đóng hình thái nối các cạnh đó với chữ, làm nhiều dòng dính thành một khung lớn. Khung lớn này không khớp được với khung ground truth nào, nên recall tụt.

## Vì sao `dev` hết lỗi

`dev` bỏ qua CLAHE khi dải sáng của ảnh (phân vị 98 trừ phân vị 2) từ 100 trở lên. Ảnh mẫu thuộc trường hợp này, nên nhiễu nền giữ nguyên 4.17 và các dòng chữ không bị dính.

Trên ảnh mẫu, cả ba bước DIP của `dev` gần như không đổi điểm ảnh nào. F1 0.82 bằng đúng khi chạy Canny trên ảnh gốc: `dev` tránh làm hỏng ảnh, chứ không làm ảnh tốt hơn.

## Ảnh bị làm xấu (giả lập)

F1 của `dip_classical`:

| Điều kiện | Cách tạo | `main` | Gaussian + CLAHE | `dev` | `dev` + Gaussian |
|---|---|---|---|---|---|
| Gốc | | 0.32 | 0.85 | 0.82 | 0.81 |
| Bóng đổ | nhân dốc sáng 0.25 → 1.0 theo chiều ngang | 0.50 | 0.81 | 0.72 | 0.65 |
| Mờ | Gaussian σ = 1.5 | 0.82 | 0.85 | 0.77 | 0.68 |
| Nhiễu | nhiễu Gauss σ = 20, seed 0 | 0.00 | 0.70 | 0.78 | 0.77 |
| Tương phản thấp | ảnh × 0.3 + 90 | 0.77 | 0.73 | 0.76 | 0.65 |

Thêm Gaussian lên trên chuỗi của `dev` làm kết quả kém đi ở mọi điều kiện, nên không gộp hai cách.

## Việc còn mở

- `dev` kém bản Gaussian + CLAHE ở ảnh gốc, ảnh bóng đổ và ảnh mờ.
- Với `dip_deep_cnn`, ảnh bóng đổ đạt F1 0.94 trên `main` nhưng 0.86 trên `dev`.
- Chỉ đo trên **một ảnh**. Cần đo lại trên 20–30 ảnh thật trước khi đưa vào báo cáo.
