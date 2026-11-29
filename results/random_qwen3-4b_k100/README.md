# Random sampling – Qwen3-4B + LoRA (bf16), K = 100 câu/vòng

Kết quả 8 vòng Active Learning bằng **random sampling**, chạy bằng `src/av4.py` trên 1× RTX 5090
(torch 2.14.1+cu130, transformers 4.57.6).

## Kết quả

| Round | Train | VAL macro-F1 | VAL acc | TEST macro-F1 | TEST acc |
|---|---|---|---|---|---|
| 1 | 500 | 0.7892 | 0.8120 | 0.7599 | 0.8146 |
| 2 | 600 | 0.8040 | 0.8253 | 0.7702 | 0.8206 |
| 3 | 700 | 0.7971 | 0.8167 | 0.7589 | 0.8106 |
| 4 | 800 | 0.8023 | 0.8240 | 0.7667 | 0.8176 |
| 5 | 900 | 0.8041 | 0.8267 | 0.7723 | 0.8236 |
| 6 | 1000 | 0.8137 | 0.8353 | 0.7663 | 0.8206 |
| 7 | 1100 | 0.8114 | 0.8320 | 0.7688 | 0.8216 |
| 8 | 1200 | 0.8083 | 0.8307 | 0.7656 | 0.8176 |

VAL = 1500 câu, TEST = 998 câu (cố định, từ `data/esg_master.csv`). F1 từng lớp xem `results.csv`.

## Cấu hình

- Base: `Qwen/Qwen3-4B`, bf16 (không quantize), SDPA attention.
- LoRA r=32, alpha=32, dropout=0.05, target q/k/v/o/gate/up/down.
- 4 epoch, lr 1e-4 cosine, warmup 6%, effective batch 20
  (vòng 1–2: batch 10 × accum 2; vòng 3–8: batch 5 × accum 4), gradient checkpointing bật.
- Random seed 2025; mẫu vòng r bốc bằng `default_rng(2025*1000 + r)` trên POOL chưa gán nhãn.
- Chi tiết từng vòng (danh sách rid đã train, thời gian, phiên bản thư viện): `round_XX/av3_train_meta.json`.

## Nguồn nhãn

Nhãn 700 câu thêm vào (vòng 1–7, trong `selections/` và `label_bank.csv`) do **mô hình AI gán**
theo quy ước của dữ liệu gốc, **không phải nhãn chuyên gia**. Các câu mập mờ của vòng 4–7 được liệt kê
trong `selections/round_XX_review.csv` (cột `alt` = nhãn thay thế có thể).
`round_08_selected.csv` là mẫu đã bốc nhưng chưa gán nhãn (không dùng).

## Nội dung thư mục

| File | Nội dung |
|---|---|
| `results.csv` | Bảng điểm mỗi vòng: macro-F1, accuracy, F1 E/S/G/N cho VAL và TEST |
| `predictions/round_XX_{val,test}.csv` | `rid, label, pred` từng câu |
| `selections/round_XX_selected.csv` | 100 câu bốc ngẫu nhiên mỗi vòng + nhãn đã gán |
| `label_bank.csv` | Toàn bộ nhãn đã thêm (rid, label) |
| `state_master.csv`, `state_meta.json` | Trạng thái cuối (sau vòng 8) – dùng để chạy tiếp bằng av4 |
| `round_XX/` | Cấu hình adapter + metadata train (không có trọng số) |
| `av4_log.jsonl`, `run.log` | Log các lệnh và log train (đã bỏ thanh tiến độ) |

Trọng số adapter LoRA (~260MB/vòng) và model gốc **không** nằm trong repo.
