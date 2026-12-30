#!/usr/bin/env bash
# One-time setup of the training GPU machine (Linux, e.g. an E2E Networks L40S node).
#   bash scripts/setup_gpu_machine.sh                 # CUDA 12.8 wheels (L40S, A100, H100, RTX 30/40/50)
#   CUDA_TAG=cu126 bash scripts/setup_gpu_machine.sh  # if the NVIDIA driver is older than 570
#   CUDA_TAG=cpu bash scripts/setup_gpu_machine.sh    # no GPU: only for testing the code (Colab), not for real training
# Needs only git, curl and an NVIDIA driver. Python 3.12 is installed privately with uv
# (no sudo, independent of the OS Python). Re-running is safe: done steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_TAG=${CUDA_TAG:-cu128}
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
FINETUNE_COMMIT=6f3f51f4d667f5c3eef89484d151ffd39d2c2b89

echo "== 0. machine"
if [ "$CUDA_TAG" = cpu ]; then echo "no GPU (CUDA_TAG=cpu)"; else nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv; fi
echo "CPUs: $(nproc)   free disk: $(df -h . | awk 'NR==2{print $4}')"

echo "== 1. Python ${PYTHON_VERSION} + virtual environment (uv)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv --seed --python "$PYTHON_VERSION" .venv
source .venv/bin/activate
uv pip install -q torch==2.11.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
uv pip install -q -r requirements-research.txt
CUDA_TAG=$CUDA_TAG python - <<'EOF'
import os, torch; print("torch", torch.__version__, "CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert os.environ["CUDA_TAG"] == "cpu" or torch.cuda.is_available(), "CUDA not available: fix the driver / CUDA_TAG before training"
EOF

echo "== 2. finetune-hf-vits @ ${FINETUNE_COMMIT:0:7}"
if [ ! -d third_party/finetune-hf-vits ]; then
  git clone -q https://github.com/ylacombe/finetune-hf-vits third_party/finetune-hf-vits
fi
git -C third_party/finetune-hf-vits checkout -q "$FINETUNE_COMMIT"
# Monotonic alignment: src/research/hkl/monotonic_align.py uses numba (no compiler needed).
# Optional faster Cython build (needs gcc): uncomment
# (cd third_party/finetune-hf-vits/monotonic_align && mkdir -p monotonic_align && python setup.py build_ext --inplace)

echo "== 3. data (download -> 16 kHz prep -> verify against committed manifests -> HF export)"
python src/research/data/download_openslr79.py
[ -f dataset/openslr79_16k/prepare_log.json ] || python src/research/data/prepare_openslr79.py --workers "$(nproc)"
python src/research/data/verify_data.py
python src/research/data/export_hf.py --if-changed

echo "== 4. MMS-kan training checkpoint with discriminator (P1.4a)"
if [ ! -f checkpoints/mms-tts-kan-train/model.safetensors ]; then
  (cd third_party/finetune-hf-vits && python convert_original_discriminator_checkpoint.py \
      --language_code kan --pytorch_dump_folder_path ../../checkpoints/mms-tts-kan-train)
fi

echo "== 5. tests"
python -m pytest tests -q -p no:warnings

echo "== done."
echo "Pilot (2 GPUs):   nohup bash scripts/run_parallel.sh src/research/configs/pilot_S1_*.json src/research/configs/pilot_S2_*.json > launcher.log 2>&1 &"
echo "Progress:         bash scripts/run_status.sh"
