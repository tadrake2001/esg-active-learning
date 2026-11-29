#!/usr/bin/env bash
# Cài môi trường cho av3 trên máy thuê RTX 5090.
# Dùng:  bash env/setup_5090.sh            (từ thư mục gốc repo)
# Biến tuỳ chọn:
#   CUDA_TAG=cu130|cu132   wheel PyTorch (mặc định cu130 = CUDA 13.0, cần driver >= 580; cu132 khuyến nghị driver >= 595)
#   TORCH_SPEC="torch==2.14.1"   ghim bản torch cụ thể (mặc định torch>=2.9; index cu130 có 2.9 → 2.14.1)
#   WITH_LIGER=1           cài thêm liger-kernel
#   MODEL_DIR=Qwen3-4B     nơi tải model
#   SKIP_MODEL=1           không tải model
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU / driver"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
DRV_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
CUDA_TAG=${CUDA_TAG:-cu130}
TORCH_SPEC=${TORCH_SPEC:-"torch>=2.9"}
# CUDA 13.0 cần driver >= 580 (13.0 GA: >= 580.65.06); CUDA 13.2 GA khuyến nghị >= 595.45.04
if [ "$DRV_MAJOR" -lt 580 ]; then
  echo "!! Driver $DRV_MAJOR < 580: không chạy được CUDA 13.x. Chọn image/máy có driver >= 580."
  exit 1
fi
if [ "$CUDA_TAG" = "cu132" ] && [ "$DRV_MAJOR" -lt 595 ]; then
  echo "⚠️  Driver $DRV_MAJOR < 595: CUDA 13.2 chạy nhờ minor-version compatibility (thường ổn)."
  echo "    Nếu lỗi CUDA khi chạy check_env: nâng driver >= 595 hoặc chạy lại với CUDA_TAG=cu130."
fi

echo "== venv"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools

echo "== PyTorch ($TORCH_SPEC, $CUDA_TAG)"
# torchvision không cần cho av3 -> bỏ để tránh lệch phiên bản
pip install "$TORCH_SPEC" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"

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
python env/check_env.py --model "${MODEL_DIR:-Qwen3-4B}" --cuda "${CUDA_TAG}"
