#!/usr/bin/env bash
# Train HKL-VITS on a GPU machine with one command: install, prepare the data, train, evaluate, pack the results.
#
#   bash train_model.sh            # full training of S1 (without HKL) and S2 (with HKL), 6,000 steps each
#   bash train_model.sh pilot      # the same two systems for only 800 steps, to check everything first
#   bash train_model.sh trial      # 4 runs of 600 steps that compare training settings by validation CER
#   bash train_model.sh all        # the complete research plan: S1 and S2 with 3 seeds, and 4 ablations (10 runs)
#
# If it stops for any reason, run the same command again: it continues from the last checkpoint (every 1,000 steps;
# pilot: every 400) and skips finished runs. With several GPUs it trains one system per GPU, otherwise one after another.
#
# On a rented machine, keep it running after you disconnect:
#   nohup bash train_model.sh > train_model.log 2>&1 &      then:  tail -f train_model.log
#
# Result: train_results_<mode>.zip with the models, logs and tables. OUT_DIR=/some/folder changes where it is written.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-main}
OUT_DIR=${OUT_DIR:-$PWD}
DATE=20261112                       # date in the names of the committed configs
CONFIGS=src/research/configs

case "$MODE" in
  pilot) NAMES="pilot_S1_$DATE pilot_S2_$DATE"; S1=pilot_S1_$DATE; S2=pilot_S2_$DATE; ONLY="--only S0n,S1_s1,S2_s1,S2_s1_alpha0" ;;
  trial) NAMES="trial_S1_frozen trial_S2_frozen trial_S1_slow trial_S1_fastspeaker" ;;
  main)  NAMES="S1_s1_$DATE S2_s1_$DATE";       S1=S1_s1_$DATE;    S2=S2_s1_$DATE;    ONLY="--only S0n,S1_s1,S2_s1,S2_s1_alpha0" ;;
  all)   NAMES=$(cd "$CONFIGS" && ls S1_s*_$DATE.json S2_s*_$DATE.json A*_$DATE.json | sed 's/\.json$//' | tr '\n' ' ')
         S1=S1_s1_$DATE; S2=S2_s1_$DATE; ONLY="" ;;
  *) echo "usage: bash train_model.sh [pilot|trial|main|all]"; exit 1 ;;
esac
say() { printf '\n===== [%s] %s\n' "$(date '+%F %T')" "$*"; }

# settings of Colab and Kaggle would interfere with the project's own Python environment
unset PYTHONPATH $(compgen -v UV_ || true)
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
[ "${HKL_DATASET:-openslr79}" = openslr79 ] || { echo "train_model.sh trains on OpenSLR-79; for other data see README.md, section Training on your own dataset"; exit 1; }

say "1/4 setup"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1) || { echo "No NVIDIA GPU found."; exit 1; }
if [ -z "${CUDA_TAG:-}" ] && [ "${DRIVER%%.*}" -lt 570 ]; then export CUDA_TAG=cu126; fi     # older driver
COMMIT=$(git rev-parse HEAD)
if [ "$(cat .venv/.setup_done 2>/dev/null || true)" = "$COMMIT" ]; then
  echo "already done for this version of the code"
else
  bash scripts/setup_gpu_machine.sh
  echo "$COMMIT" > .venv/.setup_done
fi
source .venv/bin/activate

say "2/4 training: $NAMES"
CONFIG_FILES=(); for n in $NAMES; do CONFIG_FILES+=("$CONFIGS/$n.json"); done
RESUME=1 setsid bash scripts/run_parallel.sh "${CONFIG_FILES[@]}" > train_launcher.log 2>&1 &
LAUNCHER=$!
trap 'echo "stopping the training"; kill -- "-$LAUNCHER" 2>/dev/null; exit 130' INT TERM
SECONDS_WAITED=0
while kill -0 "$LAUNCHER" 2>/dev/null; do
  sleep 5; SECONDS_WAITED=$((SECONDS_WAITED + 5))
  [ $((SECONDS_WAITED % 60)) -eq 0 ] || continue
  for n in $NAMES; do             # newest log line of every run that is being trained
    log=results/runs/$n/console.log
    if [ -n "$(find "$log" -mmin -3 2>/dev/null)" ]; then
      printf '[%s] %-20s %s\n' "$(date +%H:%M)" "$n" "$(tail -c 3000 "$log" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-150)"
    fi
  done
done
trap - INT TERM
python - $NAMES <<'EOF'
import json, pathlib, sys
failed = []
for n in sys.argv[1:]:
    steps = json.load(open(f"src/research/configs/{n}.json", encoding="utf-8"))["max_steps"]
    run = pathlib.Path("results/runs", n)
    info = run / "run_info.json"
    done = json.load(open(info, encoding="utf-8")).get("final_step", 0) if info.exists() else 0
    print(f"{n}: {done} of {steps} steps finished")
    if done < steps or not (run / "best").is_dir():
        failed.append(n)
if failed:
    for n in failed:
        log = pathlib.Path("results/runs", n, "console.log")
        print(f"\n--- end of {log}")
        print(log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")[-3000:] if log.exists() else "missing; see train_launcher.log")
    sys.exit("\nFAILED: " + ", ".join(failed) + ". Fix the cause and run the same command again.")
EOF

if [ "$MODE" = trial ]; then        # no test-set evaluation: settings are chosen on the validation sentences only
  python - "$OUT_DIR/train_results_trial" $NAMES <<'EOF'
import csv, pathlib, shutil, sys, tempfile
target, names = sys.argv[1], sys.argv[2:]
print("\n===== RESULT: validation CER in % (lower is better) and KL loss; step 0 = before training")
with tempfile.TemporaryDirectory() as tmp:
    for n in names:
        run = pathlib.Path("results/runs", n)
        rows = list(csv.DictReader(open(run / "val_log.csv", encoding="utf-8")))
        print(f"{n:22s}", "  ".join(f"step {r['step']}: {100 * float(r['val_cer']):.1f} (KL {float(r['val_loss_kl']):.2f})" for r in rows))
        shutil.copytree(run, pathlib.Path(tmp, n), ignore=shutil.ignore_patterns("checkpoint-*", "*.safetensors", "runs"))
    print("packed:", shutil.make_archive(target, "zip", tmp))
EOF
  say "done"
  exit 0
fi

# models for speaking (without the discriminator, which only training needs), samples, logs and tables
pack() {
  python - "$OUT_DIR/train_results_$MODE" "$MODE" $NAMES <<'EOF'
import pathlib, shutil, sys, tempfile
from safetensors.torch import load_file, save_file
target, mode, names = sys.argv[1], sys.argv[2], sys.argv[3:]
skip = shutil.ignore_patterns("checkpoint-*", "last", "model.safetensors", "runs")
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    for n in names:
        src, dst = pathlib.Path("results/runs", n), tmp / "model" / n
        shutil.copytree(src, dst, ignore=lambda folder, files: [] if "samples" in folder else skip(folder, files))
        weights = {k: v for k, v in load_file(src / "best/model.safetensors").items() if not k.startswith("discriminator.")}
        save_file(weights, dst / "best/model.safetensors", metadata={"format": "pt"})
    logs = tmp / "logs" / f"train_results_{mode}"
    logs.mkdir(parents=True)
    for f in ("train_launcher.log", "train_eval.log", "results/tables/RESULTS.md", "results/eval/summary.json"):
        if pathlib.Path(f).exists():
            shutil.copy(f, logs)
    print("packed:", shutil.make_archive(target, "zip", tmp))
EOF
}
say "3/4 packing the models"
rm -f train_eval.log results/tables/RESULTS.md results/eval/summary.json     # results of an earlier evaluation
pack

say "4/4 evaluation (log: train_eval.log)"
export HKL_SYSTEMS=$PWD/results/systems_$MODE.json      # the list of systems with the names of these runs
sed -e "s/S1_s1_DATE/$S1/; s/S2_s1_DATE/$S2/; s/_DATE\"/_$DATE\"/" src/research/eval/systems.json > "$HKL_SYSTEMS"
if ! python src/research/eval/run_eval.py $ONLY --stages synth,asr,ref,stats,tables,figures > train_eval.log 2>&1; then
  tail -n 40 train_eval.log
  echo "The evaluation FAILED, but the trained models are safe in $OUT_DIR/train_results_$MODE.zip"
  exit 1
fi
pack
cat results/tables/RESULTS.md
say "done. Download $OUT_DIR/train_results_$MODE.zip"
