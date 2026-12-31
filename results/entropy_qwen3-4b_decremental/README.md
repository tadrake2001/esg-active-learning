# Entropy sampling, số câu giảm dần – Qwen3-4B + LoRA (bf16)

Active Learning theo cách chọn mẫu trong bản thảo (mục 3.3 và 4.3.2), chạy bằng `src/av6.py` trên 1× RTX 5090
(torch 2.14.1+cu132, transformers 4.57.6).

## Kết quả trên VAL (1500 câu)

| Round | Train | Số câu chọn thêm | Macro-F1 | Accuracy | F1 E | F1 S | F1 G | F1 N |
|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 150 | 0.7939 | 0.8153 | 0.8999 | 0.8306 | 0.8168 | 0.6283 |
| 2 | 650 | 150 | 0.8107 | 0.8313 | 0.9110 | 0.8375 | 0.8352 | 0.6591 |
| 3 | 800 | 100 | 0.8089 | 0.8313 | 0.9128 | 0.8325 | 0.8380 | 0.6524 |
| 4 | 900 | 100 | 0.8014 | 0.8267 | 0.9091 | 0.8339 | 0.8386 | 0.6241 |
| 5 | 1000 | 50 | 0.8093 | 0.8333 | 0.9185 | 0.8473 | 0.8393 | 0.6321 |
| 6 | 1050 | 50 | 0.8094 | 0.8313 | 0.9205 | 0.8387 | 0.8271 | 0.6513 |
| 7 | 1100 | 50 | 0.8113 | 0.8367 | 0.9256 | 0.8462 | 0.8385 | 0.6351 |
| 8 | 1150 | 50 | 0.8158 | 0.8407 | 0.9215 | 0.8541 | 0.8417 | 0.6459 |
| 9 | 1200 | – | 0.8035 | 0.8293 | 0.9258 | 0.8419 | 0.8275 | 0.6189 |

## Kết quả trên TEST

TEST chỉ chấm một lần, cho vòng có VAL macro-F1 cao nhất: **vòng 8**.

| Tập | Macro-F1 | Accuracy | F1 E | F1 S | F1 G | F1 N |
|---|---|---|---|---|---|---|
| TEST (1500 câu) | 0.7521 | 0.7993 | 0.8637 | 0.8566 | 0.7988 | 0.4893 |

## Cấu hình

- Dữ liệu: 15000 câu (train 500, VAL 1500, TEST 1500, pool 11500). So với `data/esg_master.csv`, tập TEST thêm 502 câu
  từ báo cáo BIDV 2024 và không có rid 1455, 7598. Train, VAL và pool giống nhau. Tệp 15000 câu không nằm trong repo.
- Chọn mẫu: Shannon entropy trên xác suất 4 lớp E/S/G/N, lấy các câu cao nhất trong toàn bộ POOL chưa gán nhãn.
- Số câu mỗi vòng: 150, 150, 100, 100, 50, 50, 50 theo bản thảo (8 vòng, 1150 câu có nhãn).
- Vòng 9 là phần chạy thêm ngoài lịch của bản thảo: chọn 50 câu bằng adapter vòng 8, train 1200 câu (`round --t-max`).
  Điều kiện dừng: vòng đầu tiên có VAL macro-F1 thấp hơn vòng liền trước. Vòng 9 giảm nên dừng ở đây.
- Vòng 9 chạy trên một máy RTX 5090 khác, cùng driver và phiên bản thư viện; chấm lại VAL bằng adapter vòng 8 trên máy
  này cho đúng điểm cũ.
- Base `Qwen/Qwen3-4B`, bf16 (không quantize). LoRA r=32, alpha=32, dropout=0.05, target q/k/v/o/gate/up/down.
- 4 epoch, lr 1e-4 cosine, warmup 6%, effective batch 20 (vòng 1–2: 10 × 2; từ vòng 3: 5 × 4).
- Khác bản thảo: bản thảo dùng Qwen3-14B, QLoRA r=16, dropout 0.01 và nhãn chuyên gia.

## Nguồn nhãn

Nhãn các câu thêm vào do **mô hình AI gán**, **không phải nhãn chuyên gia**. Câu nào đã được gán trong lần chạy
`uncertainty_qwen3-4b_k100` thì dùng lại nhãn đó.

## Nội dung thư mục

| File | Nội dung |
|---|---|
| `results.csv` | Điểm VAL mỗi vòng |
| `final_test.json`, `final_test_predictions.csv` | Điểm và dự đoán TEST của vòng tốt nhất (vòng 8) |
| `predictions/round_XX_val.csv` | `rid, label, pred` từng câu |
| `selections/round_XX_selected.csv` | Các câu được chọn mỗi vòng + nhãn đã gán |
| `selections/round_XX_pool_scores.csv` | Xác suất và entropy (cột `uncert`) của mọi câu trong POOL |
| `state_master.csv`, `state_meta.json` | Trạng thái; cột `sentence` của 502 câu BIDV được để trống |
| `round_XX/` | Cấu hình adapter + metadata train (không có trọng số) |
| `av6_log.jsonl`, `run.log` | Log các lệnh và log train (đã bỏ thanh tiến độ) |
