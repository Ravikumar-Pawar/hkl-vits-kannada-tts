#!/usr/bin/env bash
# One-time setup of the training GPU machine (Linux). Python >= 3.11 required (numpy 2.5 / pandas 3).
#   bash scripts/setup_gpu_machine.sh                 # CUDA 12.8 wheels (RTX 30/40/50-series, A100, ...)
#   CUDA_TAG=cu126 bash scripts/setup_gpu_machine.sh  # older driver
# Re-running is safe: every step skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CUDA_TAG=${CUDA_TAG:-cu128}
FINETUNE_COMMIT=6f3f51f4d667f5c3eef89484d151ffd39d2c2b89

echo "== 1. virtual environment"
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.11.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
python -m pip install -q -r requirements-research.txt
python - <<'EOF'
import torch; print("torch", torch.__version__, "CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "CUDA not available: fix the driver / CUDA_TAG before training"
EOF

echo "== 2. finetune-hf-vits @ ${FINETUNE_COMMIT:0:7}"
if [ ! -d third_party/finetune-hf-vits ]; then
  git clone -q https://github.com/ylacombe/finetune-hf-vits third_party/finetune-hf-vits
fi
git -C third_party/finetune-hf-vits checkout -q "$FINETUNE_COMMIT"
# Monotonic alignment: research/hkl/monotonic_align.py uses numba (no compiler needed).
# Optional faster Cython build (needs gcc): uncomment
# (cd third_party/finetune-hf-vits/monotonic_align && mkdir -p monotonic_align && python setup.py build_ext --inplace)

echo "== 3. data (download -> 16 kHz prep -> verify against committed manifests -> HF export)"
python research/data/download_openslr79.py
[ -f dataset/openslr79_16k/prepare_log.json ] || python research/data/prepare_openslr79.py --workers "$(nproc)"
python research/data/verify_data.py
[ -d dataset/hf_openslr79 ] || python research/data/export_hf.py

echo "== 4. MMS-kan training checkpoint with discriminator (P1.4a)"
if [ ! -f checkpoints/mms-tts-kan-train/model.safetensors ]; then
  (cd third_party/finetune-hf-vits && python convert_original_discriminator_checkpoint.py \
      --language_code kan --pytorch_dump_folder_path ../../checkpoints/mms-tts-kan-train)
fi

echo "== 5. tests"
python -m pytest tests -q -p no:warnings

echo "== done. Next: bash scripts/train.sh research/configs/pilot_S1_<date>.json"
