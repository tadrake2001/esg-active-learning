#!/usr/bin/env bash
# Cài môi trường cho av3 trên máy thuê RTX 5090.
# Dùng:  bash env/setup_5090.sh            (từ thư mục ESG-llm-detector)
# Biến tuỳ chọn:
#   CUDA_TAG=cu130|cu128   wheel PyTorch (mặc định cu130, cần driver >= 580; cu128 cần driver >= 570)
#   WITH_LIGER=1           cài thêm liger-kernel
#   MODEL_DIR=Qwen3-4B     nơi tải model
#   SKIP_MODEL=1           không tải model
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU / driver"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
DRV_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
CUDA_TAG=${CUDA_TAG:-cu130}
if [ "$CUDA_TAG" = "cu130" ] && [ "$DRV_MAJOR" -lt 580 ]; then
  echo "!! Driver $DRV_MAJOR < 580: wheel cu130 không chạy. Chọn image có driver >= 580, hoặc chạy lại với CUDA_TAG=cu128."
  exit 1
fi
if [ "$DRV_MAJOR" -lt 570 ]; then
  echo "!! Driver $DRV_MAJOR < 570: RTX 5090 cần driver >= 570."
  exit 1
fi

echo "== venv"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools

echo "== PyTorch ($CUDA_TAG)"
# torchvision không cần cho av3 -> bỏ để tránh lệch phiên bản
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "== Thư viện"
pip install -r env/requirements-5090.txt
if [ "${WITH_LIGER:-0}" = "1" ]; then pip install liger-kernel; fi

# flash-attn: KHÔNG cài. Wheel PyPI không có kernel sm_120, build từ source cần nvcc >= 12.8 và mất ~1 giờ;
# câu ESG ngắn (~100-200 token) nên SDPA của PyTorch gần như nhanh bằng.

if [ "${SKIP_MODEL:-0}" != "1" ]; then
  echo "== Tải Qwen3-4B (~8GB)"
  # `git clone` không có git-lfs chỉ tải file con trỏ -> dùng hf download (nhanh hơn, tải song song)
  hf download Qwen/Qwen3-4B --local-dir "${MODEL_DIR:-Qwen3-4B}"
fi

echo "== Kiểm tra"
python env/check_env.py --model "${MODEL_DIR:-Qwen3-4B}"
