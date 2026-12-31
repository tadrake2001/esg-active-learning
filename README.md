# ESG Active Learning – Random vs Uncertainty (Qwen3-4B + LoRA)

So sánh hai chiến lược chọn mẫu trong Active Learning cho bài toán phân loại câu trong báo cáo ESG tiếng Việt thành 4 nhãn **E / S / G / N**:

- **random** – mỗi vòng bốc ngẫu nhiên K câu từ POOL (seed cố định, tái lập được)
- **uncertainty** – mỗi vòng chấm POOL bằng adapter hiện tại, lấy K câu model kém chắc chắn nhất

Hai chiến lược chạy cùng code, cùng dữ liệu và cùng hyper-params, nên chỉ khác nhau ở bước chọn mẫu.

## Cấu trúc

```
src/av3.py                 App Streamlit: train LoRA, đánh giá, chọn mẫu, gán nhãn, so sánh
env/setup_5090.sh          Cài môi trường trên máy RTX 5090 (driver, torch CUDA 13.2, thư viện, tải model)
env/requirements-5090.txt  Thư viện Python (torch cài riêng trong setup)
env/check_env.py           Kiểm tra driver / CUDA / sm_120 / bitsandbytes / model, đo tốc độ
env/save_4bit_base.py      (Tuỳ chọn, chỉ khi dùng 4-bit) lưu sẵn base dạng NF4
data/esg_master.csv        Dữ liệu: 500 train / 1500 val / 1000 test có nhãn, 11 500 pool chưa nhãn
```

## Cài đặt (RTX 5090)

Yêu cầu: PyTorch 2.14.1 build **CUDA 13.2** (`cu132`), driver NVIDIA **≥ 595** (580–594 thường vẫn chạy nhờ minor-version compatibility), Python 3.11–3.13, ổ trống ≥ 40 GB.
Không cần cài CUDA toolkit riêng: wheel PyTorch đã kèm runtime CUDA 13.2, máy chỉ cần driver.
Bản torch, transformers, peft, trl, bitsandbytes được ghim đúng bản của lần chạy random (lần đó dùng build `cu130`). Muốn quay lại CUDA 13.0: `CUDA_TAG=cu130 bash env/setup_5090.sh`.

Mặc định script tải từ mirror Trung Quốc (model từ ModelScope, torch từ SJTU, thư viện từ Aliyun). Server ngoài Trung Quốc: `CN=0 bash env/setup_5090.sh`.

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

## Chạy bằng dòng lệnh (av4 – random sampling, không cần Streamlit)

`src/av4.py` chỉ làm **random sampling**: mỗi vòng bốc ngẫu nhiên **100 câu** (đổi bằng `--k`) để gán nhãn. Thư mục `qwen3_4b_lora_random/` dùng chung định dạng với av3.

```bash
source .venv/bin/activate

python src/av4.py init  --data data/esg_master.csv   # 1 lần
python src/av4.py round                               # train → eval VAL/TEST → bốc 100 câu
#   điền cột label (E/S/G/N) trong qwen3_4b_lora_random/selections/round_XX_selected.csv
python src/av4.py merge                               # gộp nhãn vào TRAIN, sang vòng mới
# lặp round / merge ...

python src/av4.py status                              # tiến độ + bảng F1 từng vòng
```

**Kết quả để tự so sánh với lần chạy trước** (cập nhật sau mỗi lần eval):
- `qwen3_4b_lora_random/results.csv`: mỗi vòng 1 dòng gồm train_size, k, macro-F1, accuracy, F1 từng lớp E/S/G/N cho VAL và TEST.
- `qwen3_4b_lora_random/predictions/round_XX_val.csv`, `..._test.csv`: `rid, label, pred`, dùng để tự tính confusion matrix hoặc kiểm định.

Khác:
- Lệnh lẻ: `train`, `eval`, `select`. Xem tham số: `python src/av4.py <lệnh> -h`.
- **Lưu / load:** mọi lệnh tự lưu state và tự đọc lại ở lệnh sau, nên tắt máy hay mất SSH rồi chạy tiếp lệnh kế là được.
- **Kho nhãn `label_bank.csv`:** `merge` tự thêm nhãn chuyên gia vào kho; `select` tự điền sẵn câu đã có nhãn. Nạp nhãn từ file ngoài: `python src/av4.py add-labels nhan.csv`.
- **Mang kết quả khỏi máy thuê:** `python src/av4.py export` → `exports/av4_results_<time>.tar.gz` (thêm `--with-adapters` để kèm trọng số). Trên máy khác: `python src/av4.py import <file>.tar.gz`.
- **Tăng tốc:** `--no-grad-ckpt`, `--score-bs 128`. Mặc định không lưu checkpoint mỗi epoch (`--save-ckpt` để bật); adapter cuối không đổi.
- **Chạy lâu qua SSH:** dùng tmux (vast.ai mở sẵn) và `python src/av4.py round 2>&1 | tee -a run.log`.

## Lưu ý để so sánh công bằng

Với kết quả đã chạy trước (av2/av3), cần giữ giống: base model, val/test (cùng `esg_master.csv`), train seed 500 câu, hyper-params, số vòng. Nếu lần trước dùng K khác 100 thì so sánh theo **số câu đã gán nhãn** (`train_size`) thay vì theo số vòng.

- Giữ giống nhau giữa hai chiến lược: K mỗi vòng, epochs, lr, LoRA r/alpha/dropout, effective batch (batch × grad accum).
- Các tuỳ chọn trong mục "⚡ Tăng tốc" (Tab 2) phải bật giống nhau cho cả hai chiến lược.
- Random chỉ chạy 1 seed nên kết quả còn nhiễu. Nếu đủ công gán nhãn, chạy thêm seed với LoRA root khác.
