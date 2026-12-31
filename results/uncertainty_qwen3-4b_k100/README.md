# Uncertainty sampling – Qwen3-4B + LoRA (bf16), K = 100 câu/vòng

Kết quả 8 vòng Active Learning bằng **uncertainty sampling**, chạy từ đầu bằng `src/av5.py` trên 1× RTX 5090
(torch 2.14.1+cu132, transformers 4.57.6).

## Kết quả

| Round | Train | VAL macro-F1 | VAL acc | TEST macro-F1 | TEST acc |
|---|---|---|---|---|---|
| 1 | 500 | 0.7906 | 0.8120 | 0.7702 | 0.8220 |
| 2 | 600 | 0.7948 | 0.8173 | 0.7692 | 0.8230 |
| 3 | 700 | 0.8038 | 0.8240 | 0.7659 | 0.8190 |
| 4 | 800 | 0.8119 | 0.8353 | 0.7835 | 0.8340 |
| 5 | 900 | 0.8161 | 0.8380 | 0.7700 | 0.8240 |
| 6 | 1000 | 0.8027 | 0.8260 | 0.7684 | 0.8230 |
| 7 | 1100 | 0.8073 | 0.8327 | 0.7680 | 0.8200 |
| 8 | 1200 | 0.8066 | 0.8307 | 0.7720 | 0.8250 |

VAL = 1500 câu, TEST = 1000 câu (cố định, từ `data/esg_master.csv`). F1 từng lớp xem `results.csv`.
Vòng có VAL macro-F1 cao nhất: vòng 5.

Lưu ý về TEST:
- Sau khi chạy xong, nhãn câu test rid 1455 được sửa từ G thành N. Bảng trên, `results.csv`, `predictions/`,
  `state_master.csv` và `state_meta.json` đã tính theo nhãn mới; `run.log` và `av5_log.jsonl` còn điểm TEST theo nhãn cũ.
- `results/random_qwen3-4b_k100` được chấm trên bản TEST 998 câu, nên cột TEST của hai thư mục không cùng tập câu.

### Vòng 5 trên tập TEST 1500 câu

Macro-F1 0.7647, accuracy 0.8073 (F1: E 0.8633, S 0.8571, G 0.8126, N 0.5257). Tập này gồm 998 câu của TEST ở trên
(không có rid 1455 và 7598) và 502 câu từ báo cáo BIDV 2024. Chi tiết trong `test1500/`; nội dung 502 câu BIDV
không nằm trong repo.

## Cấu hình

- Base: `Qwen/Qwen3-4B`, bf16 (không quantize), SDPA attention.
- LoRA r=32, alpha=32, dropout=0.05, target q/k/v/o/gate/up/down.
- 4 epoch, lr 1e-4 cosine, warmup 6%, effective batch 20
  (vòng 1–2: batch 10 × accum 2; vòng 3–8: batch 5 × accum 4), gradient checkpointing bật.
- Chọn mẫu: uncertainty = 1 − max(pE, pS, pG, pN) trên toàn bộ POOL chưa gán nhãn, lấy 100 câu cao nhất.
- Chi tiết từng vòng (danh sách rid đã train, thời gian, phiên bản thư viện): `round_XX/av3_train_meta.json`.

## Nguồn nhãn

Nhãn 700 câu thêm vào (vòng 1–7, trong `selections/round_XX_selected.csv`) do **mô hình AI gán**
theo quy ước của dữ liệu gốc, **không phải nhãn chuyên gia**.
`round_08_selected.csv` là mẫu đã chọn nhưng chưa gán nhãn (không dùng).

## Nội dung thư mục

| File | Nội dung |
|---|---|
| `results.csv` | Bảng điểm mỗi vòng: macro-F1, accuracy, F1 E/S/G/N cho VAL và TEST |
| `predictions/round_XX_{val,test}.csv` | `rid, label, pred` từng câu |
| `selections/round_XX_selected.csv` | 100 câu được chọn mỗi vòng + nhãn đã gán |
| `selections/round_XX_pool_scores.csv` | Xác suất và uncertainty của mọi câu trong POOL |
| `state_master.csv`, `state_meta.json` | Trạng thái cuối (sau vòng 8) – dùng để chạy tiếp bằng av5 |
| `round_XX/` | Cấu hình adapter + metadata train (không có trọng số) |
| `test1500/` | Điểm và dự đoán của vòng 5 trên tập TEST 1500 câu |
| `av5_log.jsonl`, `run.log` | Log các lệnh và log train (đã bỏ thanh tiến độ) |

Trọng số adapter LoRA (~260MB/vòng) và model gốc **không** nằm trong repo.
