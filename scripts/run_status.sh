#!/usr/bin/env bash
# Show progress of all training runs: GPU use, launcher events, latest step / val loss / alpha per run.
#   bash scripts/run_status.sh
#   HKL_DATASET=syspin_kn_m bash scripts/run_status.sh     # runs of another dataset
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
echo
[ -f results/runs/_launcher/status.tsv ] && column -t -s $'\t' results/runs/_launcher/status.tsv | tail -n 25
echo
printf "%-24s %8s %10s %12s %10s\n" run step loss_mel best_val alpha
RUNS=results/runs
[ "${HKL_DATASET:-openslr79}" = "openslr79" ] || RUNS="results/datasets/$HKL_DATASET/runs"
for d in "$RUNS"/*/; do
  [ -d "$d" ] || continue
  r=$(basename "$d"); [ "$r" = "_launcher" ] && continue
  step=$(tail -n 1 "$d/train_log.csv" 2>/dev/null | cut -d, -f1)
  mel=$(tail -n 1 "$d/train_log.csv" 2>/dev/null | cut -d, -f6)
  best=$(python3 -c "import json,sys; print(round(json.load(open(sys.argv[1]))['val_loss_select'],4))" "$d/best_val.json" 2>/dev/null)
  alpha=$(python3 -c "
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
print(rows[-1].get('hkl/alpha','-') if rows else '-')" "$d/val_log.csv" 2>/dev/null)
  printf "%-24s %8s %10s %12s %10s\n" "$r" "${step:--}" "${mel:--}" "${best:--}" "${alpha:--}"
done
