# Contributor guide

How to work on this repository: its current state, where things are, how to set it up, the rules, and what comes next.
Last updated 2026-12-30 (branch `ravi-changes`).

This guide does not repeat what is explained elsewhere:

| Topic | Document |
|---|---|
| The ideas, for beginners | [Concepts](CONCEPTS.md) |
| Formulas, cost, other Kannada models | [HKL-VITS explained](MODEL_EXPLAINED.md) |
| Data, model, systems, training, evaluation | [Technical documentation](TECHNICAL_DOCUMENTATION.md) |
| Keywords, and training step by step | [README](../README.md) |

**Contents:** [1. Current state](#1-current-state) · [2. Repository layout](#2-repository-layout) · [3. Files to read first](#3-files-to-read-first) ·
[4. Setup](#4-setup) · [5. Data](#5-data) · [6. Training code](#6-training-code) · [7. Plan](#7-plan) · [8. Open tasks](#8-open-tasks) ·
[9. Rules](#9-rules) · [10. Known problems](#10-known-problems)

## 1. Current state

The work has three phases: (1) build and train, (2) verify and freeze the results, (3) write the paper. **We are at the end of phase 1.**

Read this before you trust any number or file from earlier versions of the repo.

| Topic | State |
|---|---|
| Fully trained HKL model | **None yet.** Only test runs of 40 to 50 steps exist. The checkpoint linked in older READMEs (Google Drive, "epoch 10") was audited: all 762 MMS tensors are bit-identical to public `facebook/mms-tts-kan`. It is plain MMS, not a trained model. |
| Old app inference | Used only the MMS part; the linguistic modules had no effect on audio. Fixed: the app now uses the same `Synthesizer` as the evaluation code. |
| Old "training" | Fed random tensors / a dummy loss. Moved to `src/legacy/` and no longer used. |
| Old reported numbers (MOS 4.45, PESQ 3.83, STOI 0.95, MCD 4.62, …) | **Not valid.** Some were placeholders, others were measured incorrectly (no held-out set, 16 vs 48 kHz, non-aligned audio). Never reuse them. |
| CNN baseline (`src/cnn_model/`) | Undertrained (3 epochs on CPU). Not used in the paper; S0 and S1 replace it as baselines. |
| Data pipeline | **Done**: download, 16 kHz prep, fixed split, verified, exported. |
| Kannada front-end | **Done**: `kannada_frontend` v2.0.1, 162 unit tests. |
| HKL model + trainer + synthesiser | **Done**: tested; test runs on Colab and Kaggle T4 GPUs work from start to end. |
| Evaluation + listening-test tooling | **Done**: CER, MCD and pitch scoring ran on the test models; waiting for full training. |
| Training runs | **TODO**: S1 and S2 on Kaggle, then the full plan on a rented GPU ([section 7](#7-plan)). |
| Native-speaker gold sets | **TODO**: drafts exist, 0 of 603 rows verified ([section 8](#8-open-tasks)). |

## 2. Repository layout

```
hkl-vits-kannada-tts/
├── src/                        ALL code
│   ├── kannada_frontend/       normaliser, numbers, G2P, phoneme inventory (no torch/app deps)
│   ├── research/
│   │   ├── data/               build_dataset.py + convert_corpus.py (any corpus); OpenSLR-79 download/prepare/split; verify, stats, HF export
│   │   ├── configs/            make_configs.py + the generated run configs (*.json)
│   │   ├── hkl/                modeling_hkl.py, train_hkl.py, synthesize.py, monotonic_align.py, param_counts.py
│   │   ├── eval/               synth_all, asr_cer, ref_metrics, rtf, frontend_eval, stats, make_tables, make_figures, run_eval
│   │   ├── gold/               native-speaker gold sets (drafts) + make_drafts.py
│   │   └── mos/                listening test: build_test.py, static site/, analyze_mos.py
│   ├── app/                    FastAPI web app + API (serves a trained run or zero-shot MMS)
│   ├── cnn_model/              old CNN baseline (not used in the paper)
│   ├── testing/                old evaluation harness (results invalid; kept for reference)
│   └── legacy/                 retired fake trainer and old model code
├── README.md                   overview, keywords, training steps
├── docs/                       all other documents: concepts, mathematics, technical documentation, this guide
├── assets/                     diagrams used in the documents
├── tests/                      pytest suite (205 tests)
├── scripts/                    GPU machine setup, train.sh, run_parallel.sh, run_status.sh
├── manifests/                  the fixed train/val/test split + SHA256SUMS (committed, never regenerate)
├── results/                    small result JSONs (data checks, stats, param counts); runs/ and eval output are git-ignored
├── notebooks/                  kaggle_train.ipynb: full training on Kaggle, uses train_model.sh
├── dataset/                    git-ignored: raw/, openslr79_16k/, hf_openslr79/, and <name>_16k/, hf_<name>/ per extra dataset
├── checkpoints/                git-ignored: mms-tts-kan-train (MMS + converted discriminator)
├── third_party/                git-ignored: finetune-hf-vits @ 6f3f51f (cloned by the setup script)
├── model/                      put a trained run folder here for the web app (contents git-ignored)
├── outputs/, logs/             git-ignored: synthesised audio, app log
├── run.py                      starts the web app
├── train_model.sh              starts everything on a GPU machine: setup, training, evaluation, packing
├── requirements-research.txt   pinned environment (use this one)
└── requirements.txt            web app only, current versions
```

**Not in git (you must create them):** `dataset/`, `checkpoints/`, `third_party/`, `.venv/`, `results/runs/`,
`outputs/`. The setup script ([section 4](#4-setup)) creates all of them. Never commit audio, datasets or checkpoints.

All commands run from the repository root. The scripts put `src/` on `sys.path` themselves, so imports look like `research.…`,
`kannada_frontend` and `app.…`.

Older versions of the reports and notebooks are in the git history and on the `main` branch.

## 3. Files to read first

| File | What it is |
|---|---|
| `src/kannada_frontend/normalizer.py`, `numbers.py`, `g2p.py`, `phonemes.py` | Kannada text → spoken form → IPA-like phones. Own number engine (the `indic_numtowords` library was wrong on 50 of 120 checked values). |
| `src/research/hkl/modeling_hkl.py` | `HKLBranch` (the Kannada linguistic encoder), `HKLVitsTextEncoder`, `HKLProsodyHead`, `HKLVitsModelForPreTraining` |
| `src/research/hkl/train_hkl.py` | training script, adapted from finetune-hf-vits `run_vits_finetuning.py` ([changes](#changes-to-the-upstream-training-code)) |
| `src/research/hkl/synthesize.py` | the one synthesiser used by evaluation **and** the web app |
| `src/research/data/common.py` | all data paths and constants |
| `src/research/configs/make_configs.py` | generates every run config from `base.json` |
| `src/research/eval/run_eval.py` | runs the whole evaluation: synth → ASR-CER → ref metrics → front-end → stats → tables → figures |
| `src/research/eval/systems.json` | the list of systems to evaluate (fill in real run names after training) |
| `src/app/services/hkl_vits_inference.py` | app inference (wraps `Synthesizer`) |
| `scripts/setup_gpu_machine.sh`, `run_parallel.sh`, `train.sh` | GPU machine workflow |
| `tests/` | `test_normalizer.py`, `test_g2p.py`, `test_hkl_model.py` (incl. "alpha = 0 gives exactly MMS"), `test_metrics.py` |

## 4. Setup

### Training machine (Linux with an NVIDIA GPU)

Follow the [README](../README.md#gpu-setup-and-training-step-by-step). `scripts/setup_gpu_machine.sh` needs only git, curl and a driver. It installs Python 3.12
with `uv`, prepares and checks the data, converts the MMS discriminator into `checkpoints/mms-tts-kan-train`, and runs the tests. Running it again is safe.

### Windows, for code and tests

For the web app alone, `pip install -r requirements.txt` is enough. For the tests and small training checks:

Needs Python ≥ 3.11 (developed on 3.13) and, ideally, an NVIDIA GPU (4 GB is enough for smoke runs and inference).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-research.txt
git clone https://github.com/ylacombe/finetune-hf-vits third_party\finetune-hf-vits
git -C third_party\finetune-hf-vits checkout 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89
```
Or run `scripts\setup_gpu_machine.ps1`, which does all of this **plus** data download/prep/verify/export,
the discriminator conversion and the tests.

## 5. Data

The corpus, its preparation and the split are described in the [technical documentation](TECHNICAL_DOCUMENTATION.md#5-data). Remember:

- **Never regenerate the split and never train on the test set.** `make_split.py` has already run; do not run it again.
- `verify_data.py` must say `"ok": true`.
- The 74 corrected transcripts are marked `VERIFIED` in `src/research/data/transcript_fixes.tsv`. Only training rows changed.
- After normalisation, the MMS tokenizer drops only `. , ?` (`results/mms_vocab_check.json`). The normalised text keeps punctuation, because the
  G2P turns it into pause tokens for the Kannada linguistic encoder.
- `python src/research/data/dataset_stats.py` writes `results/dataset_stats.json`.

### Using any other corpus

Every corpus goes in through one table: UTF-8 CSV with a header and one row per recording.

```
speaker,wav_path,text
ravi,clips/0001.wav,ನಮಸ್ಕಾರ. ಹೇಗಿದ್ದೀರಿ?
```

`author` and `wave_path` also work as column names. Audio paths are relative to the table (or absolute); any sample rate,
wav/flac/ogg/mp3. Text containing a comma goes in double quotes. Optional columns: `id`, `split` (train/val/test).

```bash
# 1. only if the corpus is not in this format yet: writes <folder>/hkl_input.csv
python src/research/data/convert_corpus.py syspin   path/to/SYSPIN_Kannada_Male   # EVAL sentences become the test set
python src/research/data/convert_corpus.py openslr  path/to/folder                # .tsv index + wavs
python src/research/data/convert_corpus.py ljspeech path/to/folder --speaker NAME # metadata.csv (id|text) + wavs/
python src/research/data/convert_corpus.py paired   path/to/folder --speaker_from_folder   # one .txt per audio file

# 2. check, convert to 16 kHz, split, write manifests, verify, export
python src/research/data/build_dataset.py --input path/to/hkl_input.csv --name syspin_kn_m --workers 8

# 3. configs, then train and evaluate with HKL_DATASET set
python src/research/configs/make_configs.py --dataset syspin_kn_m --pilot --max_steps N   # prints steps per epoch
bash scripts/train.sh src/research/configs/syspin_kn_m/pilot_S2_<date>.json
HKL_DATASET=syspin_kn_m python src/research/eval/run_eval.py
```

- **Split:** seed 1234, about 10 % test / 5 % val per speaker, at most 500 / 200 clips, never the same sentence in two sets.
  Speakers with fewer than 10 clips and transcripts with digits or Latin letters stay in train. A `split` column is respected.
  Once built, val/test are frozen: a changed table needs a new `--name` (or `--allow_resplit`).
- **Bad rows** (missing or silent audio, not 0.5–20 s, no Kannada text, unreadable Latin words, too long) are listed with a reason in
  `dataset/<name>_16k/skipped.csv`. The build stops if they exceed 5 % (`--max_skip_frac`).
- **`HKL_DATASET`** selects the dataset for the data, evaluation and status scripts. Unset means OpenSLR-79 with its original
  paths. Other datasets use `manifests/<name>/` (commit it), `results/datasets/<name>/` and `outputs/datasets/<name>/`.

## 6. Training code

The model, the systems (S0 to A6) and the settings are in the [technical documentation](TECHNICAL_DOCUMENTATION.md#4-model), and the commands in the
[README](../README.md#train-with-one-command).

### Changes to the upstream training code

`train_hkl.py` is adapted from finetune-hf-vits. Changes: HKL model class; local dataset
(audio decoded with soundfile, text through `kannada_frontend`, phone ids added); deterministic speaker map (`speaker_map.json`: speaker name → index; synthesis rejects unknown names); two
optimizer groups (HKL LR × `hkl_lr_multiplier`); validation on the **val** split with fixed noise;
checkpoints are selected by `val_loss_select` (weighted full-utterance mel + KL + duration, so the text side counts); `best/` + `last/` exports; CSV logs;
wandb, hub push and uroman removed. MAS uses a numba port (`monotonic_align.py`, output identical to the Cython kernel),
so no C compiler is needed.

### Run configs

Run names have the form `{system}_s{seed}_{yyyymmdd}`. Configs are **generated**, never edited by hand:

```bash
python src/research/configs/make_configs.py --pilot      # [--date YYYYMMDD] [--prosody] [--max_steps N]
```

### Small checks

```bash
python src/research/hkl/train_hkl.py src/research/configs/smoke_local.json   # 6 steps, 9 clips; tests the program, not a result
DRY_RUN=1 bash scripts/run_parallel.sh src/research/configs/S1_s1_*.json     # prints the plan without training
```

`run_parallel.sh` gives each GPU one run at a time. A failed run does not stop the others.

### Web app API

`POST /api/tts` with the JSON `{"text": "..."}` returns `audio/wav`. `GET /api/model-summary` describes the loaded model.

## 7. Plan

1. **Pilots:** `pilot_S1_20261112.json` and `pilot_S2_20261112.json` (800 steps), in parallel on 2 GPUs. Check that
   losses fall, alpha moves away from 0, val samples sound right, and note the time per step.
2. **Fix the settings** from the pilot (steps, batch size, LR, whether to keep the prosody head), regenerate the configs with
   `make_configs.py`, then commit them.
3. **Full runs:** S1 × 3, S2 × 3, A1, A3, A4, A6 (10 runs) with `run_parallel.sh`.
4. **Evaluation (Phase 2):** put the real run names into `src/research/eval/systems.json`, then
   ```bash
   python src/research/eval/run_eval.py              # everything; or --stages / --only
   python src/research/eval/make_tables.py --final   # freeze into results/final/
   ```
   Metrics: ASR-CER with MMS-1B-all (ground-truth floor ≈ 7 % CER on a 16-file self-test), MCD-DTW on speech frames,
   F0 RMSE, real-time factor, front-end accuracy on the gold sets. PESQ/STOI were dropped because synthetic and
   reference audio are not time-aligned.
5. **Listening test:** MOS (GT, S0, S1, S2) + CMOS (S2 vs S1). The protocol is fixed in advance: 40 test sentences, Latin
   square over 4 listener groups, 15–20 native listeners, hidden low/high anchors, and listeners who are not native speakers, fail an anchor or
   answer < 90 % are excluded and counted. Analysis uses a clustered bootstrap CI, Wilcoxon and Holm.
   ```bash
   python src/research/mos/build_test.py --mos GT,S0,S1_sX,S2_sY --labels GT,S0,S1,S2 --cmos S2_sY,S1_sX
   python src/research/mos/analyze_mos.py --responses src/research/mos/responses
   ```
   `src/research/mos/private/key.json` (the blind key) must never be uploaded. The Kannada consent text still needs a
   native speaker.
6. **Paper (Phase 3)**, written only from `results/final/`.

## 8. Open tasks

- **Gold sets (needs a native Kannada speaker):** `src/research/gold/`
  - `normalizer_gold.tsv` (~150 rows): write the correct spoken Kannada for each `raw` in `expected`.
  - `g2p_gold.tsv` (300 words): write the phone sequence in `expected` (phone set in `src/kannada_frontend/g2p.py`,
    space-separated, e.g. `k a n n a ɖ a`).
  - `targeted_testset.tsv` (~156 sentences): check that `raw_text` is natural Kannada, and write how it is read aloud in
    `expected_normalized_text`.
  - Set `status` = `VERIFIED` only after checking. The `proposed*` columns come from our own front-end, so copying
    them blindly grades the system against itself. Unverified rows are never scored. Re-running `make_drafts.py`
    keeps VERIFIED rows. Edit as UTF-8, tab-separated (LibreOffice Calc or Google Sheets).
- **Pilot and full training runs** ([section 7](#7-plan)).
- **Listening-test consent text** in Kannada, and recruiting listeners.
- `src/testing/quality_tts_eval.py`, `src/cnn_model/colab_single_cell.py` and `cnn_test_analysis.py` are old
  Colab-only scripts (they reference undefined names or contain `!pip` lines). Don't build on them.

## 9. Rules

**Integrity**
1. Every number in the paper comes from `results/final/`, produced by the scripts. Never copy numbers from old reports,
   notebooks, `src/testing/` or the CNN docs.
2. Tables and figures are generated by scripts, never typed by hand.
3. Choose checkpoints by **validation** loss only, never by test metrics.
4. The test split is fixed; never train or tune on it.
5. Report negative results. Don't rescue them by tuning on test.
6. Don't claim emotion control, state of the art or real-time unless it is measured.

**Conventions**
- Audio 16 kHz mono everywhere; text NFC. Seeds: split 1234, training 1/2/3.
- `kannada_frontend` has no torch/app dependencies. Bump `FRONTEND_VERSION` on any rule change (it is stored in
  every checkpoint) and add tests.
- Run everything from the repo root. New scripts under `src/research/<area>/` should follow the existing header:
  `sys.path.insert(0, str(Path(__file__).resolve().parents[2]))` (= `src/`). Get data paths from
  `research.data.common` (`REPO_ROOT`, `MANIFEST_DIR`, `RESULTS_DIR`) instead of building your own.
- Base model licence: MMS is CC BY-NC 4.0, and fine-tuned models inherit it (non-commercial).
- Run `pytest tests -q -p no:warnings` before every commit (expect 205 passed; `test_metrics.py` skips if the
  prepared audio is missing).

## 10. Known problems

- **Windows console + Kannada:** scripts that print Kannada fail with `UnicodeEncodeError: 'charmap'`. Set
  `PYTHONIOENCODING=utf-8` (PowerShell: `$env:PYTHONIOENCODING="utf-8"`).
- **curl on Windows** mangles Kannada in `--data '...'`. Put the JSON in a UTF-8 file and use `--data-binary @body.json`.
- **torchcodec** fails to load on Windows, so audio is decoded with `soundfile` everywhere. Keep it that way.
- **Cython MAS** in finetune-hf-vits needs MSVC on Windows. We use the numba port instead, so you don't need to build it.
- Shell scripts must keep **LF** line endings (`.gitattributes` enforces it). `manifests/**` is byte-exact (`-text`).
- Warnings like "model of type vits to instantiate a model of type hkl_vits" and the `stft return_complex` deprecation
  are expected.
