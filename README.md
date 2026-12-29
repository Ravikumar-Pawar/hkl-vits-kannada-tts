# HKL-VITS: Hybrid Kannada Text-to-Speech

Kannada TTS research code. `facebook/mms-tts-kan` (VITS) is fine-tuned on OpenSLR-79 Kannada (36 speakers),
with a Kannada linguistic branch (HKL) added: a Kannada normaliser + G2P front-end, plus grapheme/phoneme encoders
fused into the MMS text encoder through a zero-gated adapter.

**Status:** code complete and tested; training runs not done yet, so there is **no trained model or result yet**.

**To set up a GPU and train, follow [the steps below](#gpu-setup-and-training-step-by-step).** For project status, repository
layout, design details, open tasks and rules, see [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
# quick check after setup (see CONTRIBUTING.md §5)
pytest tests -q -p no:warnings
python run.py          # web demo at http://localhost:8080 (zero-shot MMS + Kannada normaliser until a run exists)
```

## GPU setup and training, step by step

Follow this from an empty GPU machine to the final results. Run every command from the repository folder.

| Step | What happens | Done when |
|---|---|---|
| 1 | Rent and check the machine | `nvidia-smi` shows the GPU |
| 2 | Get the code | You are on the right branch |
| 3 | Install, prepare data, run tests | `== done.` is printed |
| 4 | Pilot training (800 steps) | The checks in step 4 pass |
| 5 | Full training | `run_status.sh` shows every run as `done` |
| 6 | Evaluation | `results/tables/RESULTS.md` exists |
| 7 | Copy everything off the machine | You have the files; stop the machine |

### Step 1. The machine

Linux (Ubuntu) with one NVIDIA GPU. 24 GB of GPU memory (e.g. RTX 4090) is the suggested size; actual use has not been measured yet.
Plan for about 100 GB of disk.

```bash
nvidia-smi                                             # GPU name and driver version
df -h .                                                # free disk
sudo apt-get update && sudo apt-get install -y git curl tmux rsync   # leave out sudo if you are root
```

### Step 2. The code

```bash
git clone -b ravi-changes https://github.com/Ravikumar-Pawar/hkl-vits-kannada-tts
cd hkl-vits-kannada-tts
git log --oneline -1                                   # must be the latest commit you pushed
tmux new -s train                                      # keeps running if SSH disconnects
```

Leave tmux with `Ctrl+b` then `d`; come back with `tmux attach -t train`.

### Step 3. Install and prepare

```bash
bash scripts/setup_gpu_machine.sh                      # driver 570 or newer
# CUDA_TAG=cu126 bash scripts/setup_gpu_machine.sh     # older driver
source .venv/bin/activate                              # in every new terminal
```

The script installs Python 3.12 and PyTorch, downloads OpenSLR-79 (840 MB) and the MMS model, prepares and checks the data, and runs
the tests. If it stops, fix the cause and run it again; finished steps are skipped.

### Step 4. Pilot

```bash
bash scripts/train.sh src/research/configs/pilot_S1_20261112.json
bash scripts/train.sh src/research/configs/pilot_S2_20261112.json
```

In a second terminal:

```bash
bash scripts/run_status.sh                             # step, losses, alpha
tail -f results/runs/pilot_S2_20261112/console.log     # live log, with seconds per step
tensorboard --logdir results/runs --port 6006          # curves
```

To open TensorBoard, run `ssh -L 6006:localhost:6006 USER@HOST` on your own computer and go to http://localhost:6006.

Check before you continue:

- [ ] No loss is `nan`, and the validation losses in `val_log.csv` go down.
- [ ] For S2, `hkl/alpha` moves away from 0.
- [ ] The validation samples in the run folder sound like Kannada speech.
- [ ] You know the cost: seconds per step × 6,000 ÷ 3,600 = hours per run. The full plan is 10 runs.

### Step 5. Full training

> **Before this step:** the 27 repeated training sentences (see [Dataset Preparation](#dataset-preparation)) must be excluded, or
> the final numbers cannot be reported. Pilots are not affected.

One command runs all 10 configs. With one GPU they run one after another; with several GPUs, one per GPU.

```bash
nohup bash scripts/run_parallel.sh src/research/configs/S1_s*_20261112.json src/research/configs/S2_s*_20261112.json \
    src/research/configs/A*_20261112.json > launcher.log 2>&1 &
bash scripts/run_status.sh
```

To spend less, train only the main comparison first: `S1_s1_20261112.json` and `S2_s1_20261112.json`.

If the machine stops, run the same command with `RESUME=1`; it continues from the last checkpoint (saved every 1,000 steps):

```bash
RESUME=1 nohup bash scripts/run_parallel.sh <the same configs> > launcher.log 2>&1 &
RESUME=1 bash scripts/train.sh src/research/configs/S2_s1_20261112.json      # a single run
```

Each run is saved in `results/runs/<run>/`: `best/` (use this one), `last/`, `checkpoint-N/`, `train_log.csv`, `val_log.csv`.

### Step 6. Evaluation

```bash
sed -i 's/_DATE"/_20261112"/' src/research/eval/systems.json    # once: tell the evaluation which runs to use
python src/research/eval/run_eval.py                            # synthesis, CER, MCD, F0, tables, figures
cat results/tables/RESULTS.md
```

Runs that do not exist are skipped. The targeted and front-end scores stay empty until a native speaker has verified the gold sets.
Listen to the model:

```bash
python src/research/hkl/synthesize.py --ckpt results/runs/S2_s1_20261112/best --text "ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?" --out_dir outputs/demo
HKL_CHECKPOINT=results/runs/S2_s1_20261112/best python run.py   # web demo on port 8080
```

### Step 7. Save the results, then stop the machine

Models and audio are not stored in git. Run this **on your own computer** before deleting the machine:

```bash
rsync -av --exclude 'checkpoint-*' USER@HOST:PATH/hkl-vits-kannada-tts/results/ ./results/
rsync -av USER@HOST:PATH/hkl-vits-kannada-tts/outputs/ ./outputs/
```

Check that `results/runs/<run>/best/` arrived, then stop the machine so it no longer costs money.

### Training on your own dataset

Do steps 1–3, copy the corpus to the machine, then:

```bash
# only if there is no speaker,wav_path,text table yet (syspin | openslr | ljspeech | paired)
python src/research/data/convert_corpus.py syspin path/to/corpus
python src/research/data/build_dataset.py --input path/to/corpus/hkl_input.csv --name my_corpus --workers 8

export HKL_DATASET=my_corpus                           # evaluation and status now use this dataset
python src/research/configs/make_configs.py --pilot --max_steps 6000    # prints steps per epoch; adjust and run again
ls src/research/configs/my_corpus/                     # use these configs in steps 4 and 5
python src/research/eval/run_eval.py                   # step 6, without the sed line
```

Results go to `results/datasets/my_corpus/`. For about 40 hours of audio, allow at least 100 GB more disk.

### If something goes wrong

| Problem | What to do |
|---|---|
| `CUDA not available` in step 3 | The driver is older than 570: delete `.venv` and run the setup with `CUDA_TAG=cu126` |
| `CUDA out of memory` | In `src/research/configs/base.json` set `per_device_train_batch_size` to 8 and `gradient_accumulation_steps` to 2, then run `python src/research/configs/make_configs.py --date 20261112 --pilot`. Use the same setting for every model you compare |
| Loss becomes `nan` | Set `"fp16": false` in `base.json`, regenerate the configs the same way, and restart that run in a clean run folder |
| A run shows `FAILED` | Read the end of `results/runs/<run>/console.log`, fix it, and restart with `RESUME=1` |
| `[skip] ... checkpoint not found` in step 6 | The run is missing, or the `sed` line was not run |
| Disk full | Delete `checkpoint-*` folders of **finished** runs; keep `best/` and `last/` |

## Building Model

The base is `facebook/mms-tts-kan`, a pretrained VITS model. The HKL branch reads the normalised Kannada text as letters
(grapheme Transformer) and as sounds (G2P + phoneme BiLSTM), joins the two with cross-attention, and adds the result to
the MMS text encoder through a gate `alpha`. The gate starts at 0, so training starts from exactly the MMS model.

| Model | What it is | Generator size |
|---|---|---|
| S0 | MMS without any training | – |
| S1 | MMS fine-tuned on our data (the baseline) | 39.65 M |
| S2 | S1 + HKL branch (2.72 M extra) | 42.37 M |

Ablations A1–A6 switch off or replace parts of S2; see [CONTRIBUTING.md](CONTRIBUTING.md) §7.

### Dataset Preparation

Corpus: OpenSLR-79 Kannada male, 2,214 recordings, 36 speakers, 4.17 h (3.27 h after trimming silence).

1. Convert audio to 16 kHz mono, trim silence and level the loudness.
2. Convert text to Unicode NFC. In training, numbers, dates, currency and abbreviations are expanded to spoken Kannada.
3. Split by speaker with a fixed seed (1234). The split is committed in `manifests/` and is not regenerated.

| Split | Recordings | Speakers | Hours |
|---|---|---|---|
| Train | 1,886 | 36 | 2.74 |
| Validation | 109 | 32 | 0.17 |
| Test | 219 | 33 | 0.36 |

No identical transcript is shared between splits. Known issue: 27 training transcripts match a validation or test sentence
once spaces and punctuation are ignored. They must be excluded from training before final results are reported.

```bash
# OpenSLR-79 (downloaded, prepared and checked; step 3 above already does this)
python src/research/data/download_openslr79.py
python src/research/data/prepare_openslr79.py
python src/research/data/verify_data.py
python src/research/data/export_hf.py

# any other corpus: a CSV with the columns speaker,wav_path,text
python src/research/data/build_dataset.py --input my_corpus/metadata.csv --name my_corpus
```

`convert_corpus.py` makes that CSV from SYSPIN, OpenSLR, LJSpeech or paired wav/txt folders.

### Training Setup

| Setting | Value |
|---|---|
| Steps / batch size | 6,000 / 16 (about 51 epochs; to be confirmed by the pilot) |
| Optimiser | AdamW, betas 0.8 / 0.99 |
| Learning rate | 2e-5 for MMS, 1e-4 for the HKL branch |
| Loss weights | mel 35, KL 1.5, duration 1, generator 1, feature maps 1, discriminator 3 |
| Precision | fp16 |
| Seeds | 1, 2, 3 for S1 and S2; 1 for the ablations |

Commands: steps 3 to 5 above.

### Validation Setup

- Runs every 250 steps (100 in the pilots) on the 109 validation recordings, with the same random noise each time.
- The best checkpoint has the lowest `val_loss_select` = 35 × mel + 1.5 × KL + 1 × duration. It is saved in `best/`, the final
  one in `last/`. The test set is never used to choose a checkpoint.
- `val_log.csv` records every loss and `alpha`. If `alpha` stays near 0, the model is not using the HKL branch.
- 10 validation sentences are synthesised for listening.

The test set is scored after training, in step 6 above.

### Final Result

**No results yet: the models have not been trained.** This table will be filled from `results/tables/RESULTS.md`, which the
evaluation scripts generate.

| Model | CER % ↓ | MCD (dB) ↓ | F0 RMSE (cents) ↓ | MOS (1–5) ↑ |
|---|---|---|---|---|
| Recorded speech | pending | – | – | pending |
| S0 (MMS) | pending | – | – | pending |
| S1 (fine-tuned) | pending | pending | pending | pending |
| S2 (HKL-VITS) | pending | pending | pending | pending |

CER is measured by a speech recogniser on the generated audio. MCD and F0 RMSE compare it with the real recording, so they
do not apply to S0, which has a different voice. MOS comes from a listening test with native Kannada speakers.

## Layout and licences

Layout: all code in `src/`, tests in `tests/`, GPU scripts in `scripts/`, the fixed data split in `manifests/`.

Licences: OpenSLR-79 data CC BY-SA 4.0; the MMS base model is CC BY-NC 4.0, and fine-tuned models inherit it.
