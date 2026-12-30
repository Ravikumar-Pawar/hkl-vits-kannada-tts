#!/usr/bin/env bash
# Train HKL-VITS on a GPU machine with one command: install, prepare the data, train, evaluate, pack the results.
#
#   bash train_model.sh            # trial, then full training of S1 (MMS alone) and S2 (HKL-VITS), 6,000 steps each
#   bash train_model.sh pilot      # the same two systems for only 800 steps, to check everything first
#   bash train_model.sh trial      # 4 runs of 600 steps that compare training settings by validation CER
#   bash train_model.sh all        # trial, then the complete research plan: S1 and S2 with 3 seeds, and 4 ablations (10 runs)
#
# main and all start with the trial: scripts/choose_settings.py picks how much of MMS stays unchanged, or stops (exit
# code 3) if speech gets unclear with every setting. PROTECT=audio, voice or none sets it by hand and skips the trial.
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
DATE=20261230                       # date in the run names; the chosen setting is added, e.g. S2_s1_20261230_audio
CONFIGS=src/research/configs
TRIAL="trial_S1_audio trial_S2_audio trial_S1_voice trial_S2_voice"
PROTECT=${PROTECT:-}
case "$MODE" in pilot|trial|main|all) ;; *) echo "usage: bash train_model.sh [pilot|trial|main|all]"; exit 1 ;; esac
case "$PROTECT" in ""|audio|voice|none) ;; *) echo "PROTECT must be audio, voice or none"; exit 1 ;; esac
[ "$MODE" != pilot ] || PROTECT=${PROTECT:-audio}       # the pilot only checks that everything runs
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

# train the runs given as arguments, one per GPU, and check that all of them finished
train_runs() {
local NAMES="$*" CONFIG_FILES n log SECONDS_WAITED LAUNCHER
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
}

rm -f "results/runs_$MODE.txt"
if [ "$MODE" = trial ] || [ -z "$PROTECT" ]; then      # settings are chosen on the validation sentences only
  say "2/4 trial: $TRIAL"
  train_runs $TRIAL
  python - "$OUT_DIR/train_results_trial" $TRIAL <<'EOF'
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
  RC=0; PROTECT=$(python scripts/choose_settings.py) || RC=$?
  if [ "$RC" = 3 ]; then
    say "stopped after the trial: with every setting, speech gets less clear. The full training was not started."
    exit 3
  fi
  [ "$RC" = 0 ] || exit "$RC"
  echo "chosen setting: $PROTECT"
  if [ "$MODE" = trial ]; then say "done"; exit 0; fi
fi

if [ "$PROTECT" = none ]; then
  python "$CONFIGS/make_configs.py" --date "$DATE" --pilot > /dev/null
else
  python "$CONFIGS/make_configs.py" --date "$DATE" --protect "$PROTECT" --pilot > /dev/null
  DATE=${DATE}_$PROTECT
fi
S1=S1_s1_$DATE; S2=S2_s1_$DATE; ONLY="--only S0n,S1_s1,S2_s1,S2_s1_alpha0"
case "$MODE" in
  pilot) S1=pilot_S1_$DATE; S2=pilot_S2_$DATE; NAMES="$S1 $S2" ;;
  main)  NAMES="$S1 $S2" ;;
  all)   NAMES=$(cd "$CONFIGS" && ls S1_s?_$DATE.json S2_s?_$DATE.json A?_s?_$DATE.json | sed 's/\.json$//' | tr '\n' ' '); ONLY="" ;;
esac
say "2/4 training: $NAMES"
train_runs $NAMES
echo "$S1 $S2" > "results/runs_$MODE.txt"              # read by the Kaggle notebook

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
