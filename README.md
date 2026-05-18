# Nhận diện độ tươi thịt (Fresh / Rotten)

Dự án phân loại ảnh thịt **tươi** và **hỏng** bằng mạng học sâu (Transfer Learning). Pipeline gồm tiền xử lý ảnh (làm sạch, crop vùng thịt, QC rò rỉ dữ liệu), huấn luyện mô hình (EfficientNet-B0 / ResNet50 / MobileNet-V2), xuất báo cáo kèm biểu đồ

## Cấu trúc dữ liệu gốc

Dữ liệu đặt trong `Data_Raw`:

- `Data_Raw/train/fresh` — ảnh thịt tươi (train)
- `Data_Raw/train/rotten` — ảnh thịt hỏng (train)
- `Data_Raw/test/fresh` — ảnh thịt tươi (test)
- `Data_Raw/test/rotten` — ảnh thịt hỏng (test)

Sau tiền xử lý, cấu trúc tương tự được tạo trong `output/preprocessed/`.

## Cấu trúc mã nguồn (`src`)

Các file được đánh số thứ tự theo pipeline:

| File | Nội dung |
|------|----------|
| `0_split_meatscan.py` | Chia ngẫu nhiên MeatScan_Dataset thành train 80% / test 20% |
| `1_preprocess.py` | Tiền xử lý, QC ảnh, log |
| `2_train_config.py` | Cấu hình huấn luyện (`TrainConfig`) |
| `3_train_models.py` | Kiến trúc: `efficientnet_b0`, `resnet50`, `mobilenet_v2` |
| `4_train_data.py` | Dataset, DataLoader, tách validation |
| `5_train_engine.py` | Một epoch train / đánh giá |
| `6_train_report.py` | Metrics, `report.json`, `report.md`, biểu đồ PNG |
| `7_train_pipeline.py` | Ghép toàn bộ train → checkpoint → report |
| `8_test_meatscan.py` | Test model trên toàn bộ MeatScan_Dataset |
| `9_freshness_estimator.py` | Ứng dụng Streamlit để inference trực tiếp |

Điểm vào CLI chính: `main.py` (Data_Raw pipeline) và `main_meatscan_pipeline.py` (MeatScan pipeline).

## Chạy từ đầu
### Bước 1 — Tiền xử lý

Tạo `output/preprocessed`, log trong `output/log`, và (tùy chọn) ảnh QC trong `output/qc_review`.

```bash
python main.py preprocess --input Data_Raw --output output --size 224
```

Tham số hữu ích:

- `--qc-top-k` — số ảnh rủi ro cao xuất ra để xem tay (mặc định 150)
- `--qc-threshold` — ngưỡng điểm rủi ro QC (mặc định 0.45)
- `--no-clean` — không xóa `output/preprocessed` trước khi chạy

### Bước 2 — Huấn luyện

```bash
python main.py train --model efficientnet_b0 --data output/preprocessed --output output

python main.py train --model resnet50 --data output/preprocessed --output output

python main.py train --model mobilenet_v2 --data output/preprocessed --output output
```

Có thể chỉnh: `--epochs`, `--batch-size`, `--lr`, `--val-ratio`, `--num-workers`.

### Kết quả sau train

Mỗi lần chạy tạo một thư mục dạng:

`output/efficientnet_b0_<timestamp>/`

Trong đó:

- `checkpoints/best.pt` — trọng số tốt nhất theo độ chính xác validation
- `checkpoints/last.pt` — trọng số sau khi đánh giá test
- `report/report.json` — metrics, lịch sử epoch, ma trận nhầm lẫn
- `report/report.md` — bản tóm tắt đọc nhanh
- `report/training_curves.png` — đường cong loss / accuracy
- `report/confusion_matrix.png` — biểu đồ confusion matrix

### Bước 3 — Test chéo MeatScan

```bash
python src/8_test_meatscan.py
```

### Bước 4 — Chạy Web App

```bash
streamlit run app/app.py
```

---

## MeatScan Dataset Pipeline

Pipeline riêng để chia, tiền xử lý, huấn luyện và đánh giá trên **MeatScan_Dataset**.
Kết quả được lưu trong `output_meatscan/` để tách biệt khỏi pipeline `Data_Raw`.

Pipeline gồm 4 bước:

1. **split** — Chia ngẫu nhiên `MeatScan_Dataset/` thành 80% train / 20% test → `MeatScan_Dataset_Split/`
2. **preprocess** — Tiền xử lý ảnh (crop, resize 224×224, lọc nhiễu) → `output_meatscan/preprocessed/`
3. **train** — Huấn luyện 3 mô hình `efficientnet_b0`, `resnet50`, `mobilenet_v2` → `output_meatscan/runs/`
4. **test** — Đánh giá các model trên tập test đã tiền xử lý của `Data_Raw` → `output_meatscan/test_reports/`

### Chạy từng bước riêng lẻ

```bash
# Bước 1: Chia dữ liệu
python main_meatscan_pipeline.py split --meatscan-dir MeatScan_Dataset --test-ratio 0.20

# Bước 2: Tiền xử lý
python main_meatscan_pipeline.py preprocess --image-size 224

# Bước 3: Huấn luyện
python main_meatscan_pipeline.py train --models efficientnet_b0,resnet50,mobilenet_v2 --epochs 15

# Bước 4: Đánh giá trên tập test Data_Raw
python main_meatscan_pipeline.py test
```

### Chạy toàn bộ pipeline

Dùng subcommand `run` để chạy tất cả 4 bước liên tiếp:

```bash
python main_meatscan_pipeline.py run
```

Có thể bỏ qua từng bước bằng flag `--skip-*`:

```bash
# Bỏ qua split (đã làm trước đó), chỉ preprocess → train → test
python main_meatscan_pipeline.py run --skip-split

# Bỏ qua split và preprocess, chỉ train lại
python main_meatscan_pipeline.py run --skip-split --skip-preprocess

# Chỉ train 1 model để thử nhanh
python main_meatscan_pipeline.py run --skip-split --skip-preprocess \
    --models efficientnet_b0 --epochs 15 --batch-size 32

# Tùy chỉnh đầy đủ
python main_meatscan_pipeline.py run \
    --meatscan-dir MeatScan_Dataset \
    --split-output MeatScan_Dataset_Split \
    --test-ratio 0.20 \
    --seed 42 \
    --image-size 224 \
    --models efficientnet_b0,resnet50,mobilenet_v2 \
    --epochs 15 \
    --batch-size 16 \
    --lr 1e-4 \
    --val-ratio 0.20 \
    --num-workers 0
```

### Bảng tham số

| Tham số | Mặc định | Dùng cho | Mô tả |
|---------|----------|----------|-------|
| `--meatscan-dir` | `MeatScan_Dataset` | `split`, `run` | Thư mục nguồn MeatScan |
| `--split-output` | `MeatScan_Dataset_Split` | `split`, `preprocess`, `run` | Thư mục đích sau khi chia |
| `--test-ratio` | `0.20` | `split`, `run` | Tỉ lệ ảnh dành cho tập test |
| `--seed` | `42` | tất cả | Random seed |
| `--image-size` | `224` | `preprocess`, `train`, `run` | Kích thước ảnh đầu ra (px) |
| `--qc-threshold` | `0.45` | `preprocess`, `train`, `run` | Ngưỡng điểm rủi ro QC |
| `--disable-leakage-cleanup` | — | `preprocess`, `train`, `run` | Tắt kiểm tra rò rỉ train-test |
| `--models` | `efficientnet_b0,resnet50,mobilenet_v2` | `train`, `run` | Danh sách model cách nhau bởi dấu phẩy |
| `--epochs` | `15` | `train`, `run` | Số epoch tối đa |
| `--batch-size` | `16` | `train`, `run` | Batch size |
| `--lr` | `1e-4` | `train`, `run` | Learning rate |
| `--val-ratio` | `0.20` | `train`, `run` | Tỉ lệ validation từ tập train |
| `--num-workers` | `2` | `train`, `run` | Số worker của DataLoader |
| `--keep-last-runs` | `5` | tất cả | Số runs cần giữ lại |
| `--stop-after` | — | `train`, `run` | Dừng sau khi model chỉ định hoàn thành |
| `--no-clean` | — | tất cả | Không xóa output cũ trước khi chạy |
| `--skip-split` | — | `run` | Bỏ qua bước chia dữ liệu |
| `--skip-preprocess` | — | `run` | Bỏ qua bước tiền xử lý |
| `--skip-train` | — | `run` | Bỏ qua bước huấn luyện |
| `--skip-test` | — | `run` | Bỏ qua bước test trên Data_Raw |

### Chỉ chia dữ liệu (độc lập qua src)

```bash
python src/0_split_meatscan.py \
    --input MeatScan_Dataset \
    --output MeatScan_Dataset_Split \
    --test-ratio 0.20 \
    --seed 42
```