# ESG Active Learning – Random vs Uncertainty (Qwen3-4B + LoRA)

So sánh hai chiến lược chọn mẫu trong Active Learning cho bài toán phân loại câu trong báo cáo ESG tiếng Việt thành 4 nhãn **E / S / G / N**:

- **random** – mỗi vòng bốc ngẫu nhiên K câu từ POOL (seed cố định, tái lập được)
- **uncertainty** – mỗi vòng chấm POOL bằng adapter hiện tại, lấy K câu model kém chắc chắn nhất

Hai chiến lược chạy cùng code, cùng dữ liệu và cùng hyper-params, nên chỉ khác nhau ở bước chọn mẫu.

## Cấu trúc

```
src/av3.py                 App Streamlit: train LoRA, đánh giá, chọn mẫu, gán nhãn, so sánh
env/setup_5090.sh          Cài môi trường trên máy RTX 5090 (driver, torch CUDA 13.0, thư viện, tải model)
env/requirements-5090.txt  Thư viện Python (torch cài riêng trong setup)
env/check_env.py           Kiểm tra driver / CUDA / sm_120 / bitsandbytes / model, đo tốc độ
env/save_4bit_base.py      (Tuỳ chọn, chỉ khi dùng 4-bit) lưu sẵn base dạng NF4
data/esg_master.csv        Dữ liệu: 500 train / 1500 val / 998 test có nhãn, 11 500 pool chưa nhãn
```

## Cài đặt (RTX 5090)

Yêu cầu: PyTorch 2.9–2.14 build **CUDA 13.0** (`cu130`), driver NVIDIA **≥ 580**, Python 3.10–3.13, ổ trống ≥ 40 GB.
Không cần cài CUDA toolkit riêng: wheel PyTorch đã kèm runtime CUDA 13.0, máy chỉ cần driver.
PyTorch đã ngừng build CUDA 13.0 từ 2.15; muốn torch mới hơn thì chạy `CUDA_TAG=cu132 bash env/setup_5090.sh` (driver ≥ 595).

```bash
bash env/setup_5090.sh                      # tạo .venv, cài thư viện, tải Qwen/Qwen3-4B, chạy kiểm tra
source .venv/bin/activate
python env/check_env.py --model Qwen3-4B --load   # load thử bf16, đo VRAM + tốc độ
```

## Chạy

```bash
streamlit run src/av3.py --server.headless true --server.port 8501
# máy thuê từ xa:  ssh -L 8501:localhost:8501 user@server  →  mở http://localhost:8501
```

Làm cho **mỗi chiến lược** (chọn ở sidebar; mỗi chiến lược lưu vào thư mục riêng `qwen3_4b_lora_<strategy>/`):

1. **Tab 1** – Load `data/esg_master.csv` (đã có cột `split`).
2. **Tab 2** – *Train + Đánh giá* → adapter `round_XX`, macro-F1 trên VAL (và TEST).
3. **Tab 3** – Chọn K câu → export CSV → chuyên gia điền cột `label` → import → *Merge vào TRAIN & tăng vòng*.
4. Lặp lại bước 2–3 cho số vòng mong muốn.

**Tab 4** chấm lại mọi adapter của hai chiến lược bằng cùng một hàm, trên cùng VAL/TEST. Tab này vẽ learning curve, F1 từng lớp, và chạy paired bootstrap (Δ macro-F1, CI 95%, p-value) cho từng vòng.

Trạng thái (master CSV, lịch sử vòng, mẫu từng vòng) được lưu tự động vào thư mục của từng chiến lược, nên có thể tắt app rồi chạy tiếp.

## Lưu ý để so sánh công bằng

- Giữ giống nhau giữa hai chiến lược: K mỗi vòng, epochs, lr, LoRA r/alpha/dropout, effective batch (batch × grad accum).
- Các tuỳ chọn trong mục "⚡ Tăng tốc" (Tab 2) phải bật giống nhau cho cả hai chiến lược.
- Random chỉ chạy 1 seed nên kết quả còn nhiễu. Nếu đủ công gán nhãn, chạy thêm seed với LoRA root khác.
