#!/usr/bin/env bash
# Run one training config and keep a console log next to the run.
#   bash scripts/train.sh src/research/configs/S2_s1_20261124.json
#   NUM_GPUS=2 bash scripts/train.sh <config>          # multi-GPU via accelerate
#   RESUME=1 bash scripts/train.sh <config>            # continue from the latest checkpoint-* in the run dir
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
CFG=${1:?usage: train.sh <config.json>}
RUN_DIR=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['output_dir'])" "$CFG")
mkdir -p "$RUN_DIR"
if [ "${RESUME:-0}" = "1" ]; then
  TMP=$(mktemp --suffix .json)
  python - "$CFG" "$TMP" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["resume_from_checkpoint"] = "latest"; c["overwrite_output_dir"] = False
json.dump(c, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
EOF
  CFG=$TMP
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$RUN_DIR/gpu.txt" || true
if [ "${NUM_GPUS:-1}" -gt 1 ]; then
  accelerate launch --num_processes "$NUM_GPUS" src/research/hkl/train_hkl.py "$CFG" 2>&1 | tee -a "$RUN_DIR/console.log"
else
  python src/research/hkl/train_hkl.py "$CFG" 2>&1 | tee -a "$RUN_DIR/console.log"
fi
