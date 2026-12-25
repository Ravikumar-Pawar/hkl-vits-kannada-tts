#!/usr/bin/env bash
# Run several training configs at once on a multi-GPU machine, one run per GPU.
#
#   nohup bash scripts/run_parallel.sh src/research/configs/S1_s*.json src/research/configs/S2_s*.json > launcher.log 2>&1 &
#   GPUS="0 1" bash scripts/run_parallel.sh cfgA.json cfgB.json      # use only these GPUs
#   RESUME=1 bash scripts/run_parallel.sh <same configs>              # continue interrupted runs
#   DRY_RUN=1 bash scripts/run_parallel.sh <configs>                  # print the plan, run nothing
#
# More configs than GPUs: configs are dealt round-robin to the GPUs and each GPU runs its share
# one after another. A failed run does not stop the others; see results/runs/_launcher/status.tsv.
# Start it with nohup (as above) or inside tmux, so closing SSH does not kill the runs.
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 1; }
CONFIGS=("$@")
for c in "${CONFIGS[@]}"; do [ -f "$c" ] || { echo "config not found: $c"; exit 1; }; done

if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')
fi
read -r -a GPU_LIST <<< "$GPUS"
NG=${#GPU_LIST[@]}
[ "$NG" -ge 1 ] || { echo "no GPUs found (set GPUS=\"0 1 ...\")"; exit 1; }
NCPU=$(nproc 2>/dev/null || echo 8)
THREADS=$(( NCPU / NG )); [ "$THREADS" -ge 1 ] || THREADS=1

declare -A QUEUE
for i in "${!CONFIGS[@]}"; do
  g=${GPU_LIST[$(( i % NG ))]}
  QUEUE[$g]="${QUEUE[$g]:-} ${CONFIGS[$i]}"
done

echo "== plan: ${#CONFIGS[@]} runs on $NG GPU(s), $THREADS CPU threads per run"
for g in "${GPU_LIST[@]}"; do echo "   GPU $g:${QUEUE[$g]:- (idle)}"; done
[ "${DRY_RUN:-0}" = "1" ] && exit 0

source .venv/bin/activate
LAUNCH_DIR=results/runs/_launcher
mkdir -p "$LAUNCH_DIR"
STATUS="$LAUNCH_DIR/status.tsv"
[ -f "$STATUS" ] || printf "time\tgpu\tconfig\tevent\texit_code\n" > "$STATUS"

# Warm the shared preprocessing cache once, so parallel runs do not all compute the same features.
echo "== preprocessing cache (once)"
python - "${CONFIGS[0]}" <<'EOF'
import json, subprocess, sys, tempfile
c = json.load(open(sys.argv[1], encoding="utf-8"))
c.update(preprocessing_only=True, output_dir="results/runs/_launcher/preprocess", overwrite_output_dir=True, report_to=[])
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
    json.dump(c, f, ensure_ascii=False)
sys.exit(subprocess.call([sys.executable, "src/research/hkl/train_hkl.py", f.name]))
EOF

run_one() {
  local gpu=$1 cfg=$2 run_cfg=$2 out
  out=$(python -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['output_dir'])" "$cfg")
  mkdir -p "$out"
  if [ "${RESUME:-0}" = "1" ]; then
    run_cfg=$(mktemp --suffix .json)
    python - "$cfg" "$run_cfg" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8")); c["resume_from_checkpoint"] = "latest"; c["overwrite_output_dir"] = False
json.dump(c, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
EOF
  fi
  nvidia-smi -i "$gpu" --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpu.txt" 2>/dev/null || true
  printf "%s\t%s\t%s\tstart\t\n" "$(date '+%F %T')" "$gpu" "$cfg" >> "$STATUS"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    python src/research/hkl/train_hkl.py "$run_cfg" >> "$out/console.log" 2>&1
  local rc=$?
  printf "%s\t%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "$gpu" "$cfg" "$([ $rc -eq 0 ] && echo done || echo FAILED)" "$rc" >> "$STATUS"
}

for g in "${GPU_LIST[@]}"; do
  (
    for cfg in ${QUEUE[$g]:-}; do run_one "$g" "$cfg"; done
  ) &
  sleep 20   # stagger start-up (model loading, disk)
done
wait
echo "== all runs finished; summary:"
grep -E "done|FAILED" "$STATUS" | tail -n "${#CONFIGS[@]}"
