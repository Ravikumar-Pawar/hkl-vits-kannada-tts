# Contributor guide: HKL-VITS Kannada TTS

This is the working guide for contributors. The ideas are explained in [docs/CONCEPTS.md](docs/CONCEPTS.md), the design in
[docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md). This file covers what the project is, what has been done, where
everything lives, how to run it, and what comes next. Last updated 2026-12-28 (branch `ravi-changes`).

---

## 1. The project in short

HKL-VITS is Kannada text-to-speech for a research paper. It takes the public `facebook/mms-tts-kan` VITS
model, fine-tunes it on the OpenSLR-79 Kannada corpus, and adds a **Kannada linguistic branch (HKL)**:

- a Kannada **front-end** (text normaliser + grapheme-to-phoneme), and
- grapheme Transformer + phoneme BiLSTM features, fused with cross-attention and added to the MMS
  text encoder through a **gated adapter** whose gate starts at 0 (so step 0 is exactly MMS).

The research question is whether HKL beats a plain fine-tune (S1) and zero-shot MMS (S0). The answer comes from
measured CER, MCD, F0 error and a listening test.

The work runs in 3 phases: **(1)** build and train, **(2)** verify and freeze results, **(3)** write the paper.
**We are at the end of Phase 1: all code is written and tested; no real training run has happened yet.**

---

## 2. Status: what is true right now

Read this before you trust any number or file from earlier versions of the repo.

| Topic | State |
|---|---|
| Trained HKL model | **None yet.** The checkpoint linked in older READMEs (Google Drive, "epoch 10") was audited: all 762 MMS tensors are bit-identical to public `facebook/mms-tts-kan`. It is plain MMS, not a trained model. |
| Old app inference | Used only the MMS part; the HKL modules had no effect on audio. Fixed: the app now uses the same `Synthesizer` as the evaluation code. |
| Old "training" | Fed random tensors / a dummy loss. Moved to `src/legacy/` and no longer used. |
| Old reported numbers (MOS 4.45, PESQ 3.83, STOI 0.95, MCD 4.62, …) | **Not valid.** Some were placeholders, others were measured incorrectly (no held-out set, 16 vs 48 kHz, non-aligned audio). Never reuse them. |
| CNN baseline (`src/cnn_model/`) | Undertrained (3 epochs on CPU). Not used in the paper; S0 and S1 replace it as baselines. |
| Data pipeline | **Done**: download, 16 kHz prep, fixed split, verified, exported. |
| Kannada front-end | **Done**: `kannada_frontend` v2.0.1, 162 unit tests. |
| HKL model + trainer + synthesiser | **Done**: tested; a local 6-step smoke run works. |
| Evaluation + listening-test tooling | **Done**: tested on fake data; waiting for trained models. |
| Training runs | **TODO**: pilots, then full runs on a rented multi-GPU node (see §8). |
| Native-speaker gold sets | **TODO**: drafts exist, 0 of 603 rows verified (see §9). |

---

## 3. Repository layout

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
├── docs/                       TECHNICAL_DOCUMENTATION.md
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
`outputs/`. The setup script (§5) creates all of them. Never commit audio, datasets or checkpoints.

### What moved in this reorganisation (2026-12-25)

| Before | Now |
|---|---|
| `app/`, `research/`, `kannada_frontend/`, `testing/`, `legacy/` | `src/<same name>/` |
| `cnn-model/` | `src/cnn_model/` |
| `hkl_vits_kannada_tts_20261111.ipynb` (root) | removed on 2026-12-30; still in the git history (commit `fa8a7a0`, `notebooks/`) |
| `docs/`, `PLAN.md`, the folder READMEs, thesis drafts | removed from the repo (kept privately by the maintainer); essentials are in this file |

The Python import names did not change (`research.…`, `kannada_frontend`, `app.…`) because `src/` is put on
`sys.path` by the scripts themselves, by `tests/conftest.py` and by `run.py`. Every script still runs **from the repo
root**, e.g. `python src/research/data/verify_data.py`. Data paths (`dataset/`, `manifests/`, `results/`,
`checkpoints/`) are resolved from the repo root, so they did not move. After the move, all 184 tests pass, all
configs regenerate byte-identically, data verification passes, a smoke training run, synthesis and the web app
all work.

---

## 4. Where the main work is (files to read first)

| File | What it is |
|---|---|
| `src/kannada_frontend/normalizer.py`, `numbers.py`, `g2p.py`, `phonemes.py` | Kannada text → spoken form → IPA-like phones. Own number engine (the `indic_numtowords` library was wrong on 50 of 120 checked values). |
| `src/research/hkl/modeling_hkl.py` | `HKLBranch`, `HKLVitsTextEncoder`, `HKLProsodyHead`, `HKLVitsModelForPreTraining` |
| `src/research/hkl/train_hkl.py` | training script, adapted from finetune-hf-vits `run_vits_finetuning.py` (diff in §7) |
| `src/research/hkl/synthesize.py` | the one synthesiser used by evaluation **and** the web app |
| `src/research/data/common.py` | all data paths and constants |
| `src/research/configs/make_configs.py` | generates every run config from `base.json` |
| `src/research/eval/run_eval.py` | runs the whole evaluation: synth → ASR-CER → ref metrics → front-end → stats → tables → figures |
| `src/research/eval/systems.json` | the list of systems to evaluate (fill in real run names after training) |
| `src/app/services/hkl_vits_inference.py` | app inference (wraps `Synthesizer`) |
| `scripts/setup_gpu_machine.sh`, `run_parallel.sh`, `train.sh` | GPU machine workflow |
| `tests/` | `test_normalizer.py`, `test_g2p.py`, `test_hkl_model.py` (incl. "alpha = 0 gives exactly MMS"), `test_metrics.py` |

---

## 5. Setup

### Local (Windows, for code, tests and smoke runs)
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

### Training machine (Linux GPU node)
```bash
bash scripts/setup_gpu_machine.sh                  # CUDA 12.8 wheels
CUDA_TAG=cu126 bash scripts/setup_gpu_machine.sh   # if the NVIDIA driver is older than 570
```
It needs only git, curl and a driver. It installs Python 3.12 privately with `uv`, clones finetune-hf-vits at the
pinned commit, downloads and prepares the data, verifies it against the committed manifests, exports the HF
dataset, converts the MMS discriminator into `checkpoints/mms-tts-kan-train`, and runs the tests. Re-running is
safe; finished steps are skipped.

---

## 6. Data

- **Corpus:** OpenSLR-79 `kn_in_male`: **2,214 utterances, 4.17 h, 36 male speakers** (1–146 utts each),
  48 kHz, licence CC BY-SA 4.0. (Older docs said "16,950 utterances" or "single speaker": both wrong.)
- **Prep:** resampled to **16 kHz mono** (soxr), silence-trimmed, loudness-normalised → 3.27 h. Text is Unicode **NFC**.
- **Split (fixed, seed 1234):** train 1,859 / val 109 / test 219 utterances. It is grouped by text, because 134
  sentences are read by more than one speaker, and stratified by speaker. Leakage is 0, also when
  punctuation and spacing are ignored: 27 recordings were left out of train for this (`manifests/split_report.json`).
  The split is committed in `manifests/` with SHA-256 hashes. **Never regenerate it and never train on test.**
- **Transcript fixes:** 74 train transcripts contained digits or Latin text. They were rewritten as spoken Kannada,
  checked by a native speaker, and are marked `VERIFIED` in `src/research/data/transcript_fixes.tsv`.
  Only train rows changed.
- **MMS tokenizer:** after normalisation it drops only `. , ?` (`results/mms_vocab_check.json`). Punctuation is kept in the
  normalised text because the G2P turns it into pause tokens for HKL.

```bash
python src/research/data/download_openslr79.py   # -> dataset/raw (hash-checked)
python src/research/data/prepare_openslr79.py    # -> dataset/openslr79_16k
python src/research/data/verify_data.py          # hashes, durations, leakage, 16 kHz mono  -> must say "ok": true
python src/research/data/dataset_stats.py        # -> results/dataset_stats.json
python src/research/data/export_hf.py            # -> dataset/hf_openslr79 (the training input)
# make_split.py already ran; do NOT run it again (val/test are frozen; it guards against changes)
```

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

---

## 7. Model and training

```
h  = MMS text-encoder Transformer output                 [B, T, 192]
g  = GraphemeTransformer(MMS token ids)                   [B, T, 256]  2 layers, 4 heads
p  = PhonemeBiLSTM(G2P phone ids)                         [B, P, 256]  2 layers
f  = LayerNorm(g + CrossAttn(q=g, k=p, v=p))
h' = h + alpha * W_adapt(f) * mask                        alpha: learnable scalar, init 0 (ReZero)
h' -> prior projection and duration predictor
```

- **Why there:** HF VITS multiplies embeddings by √192 and detaches the duration-predictor input, so HKL is added
  after the encoder Transformer, not at the embedding. An optional prosody head (`hkl_prosody_aux`) gives HKL a direct
  duration/F0/energy target. Keep or drop it after the pilot.
- **Why α = 0 with a normal `W_adapt` init:** if both were zero, neither would ever get a gradient. With α = 0 step 0 is still
  bit-identical to MMS (tested).
- **Speakers:** all 36, via a new 36 × 256 speaker embedding added to the single-speaker MMS checkpoint.
- **Training code:** `train_hkl.py`, adapted from finetune-hf-vits. Changes: HKL model class; local dataset
  (audio decoded with soundfile, text through `kannada_frontend`, phone ids added); deterministic speaker map (`speaker_map.json`: speaker name → index; synthesis rejects unknown names); two
  optimizer groups (HKL LR × `hkl_lr_multiplier`); validation on the **val** split with fixed noise;
  checkpoints are selected by `val_loss_select` (weighted full-utterance mel + KL + duration, so the text side counts); `best/` + `last/` exports; CSV logs;
  wandb, hub push and uroman removed. MAS uses a numba port (`monotonic_align.py`, output identical to the Cython kernel),
  so no C compiler is needed.

### Systems

| Id | What | Trained? |
|---|---|---|
| S0 / S0n | zero-shot MMS, raw / normalised text | no |
| S1 | plain MMS fine-tune (`hkl_enabled=False`) | 3 seeds |
| S2 | full HKL-VITS | 3 seeds |
| A1 | S2 without the phoneme branch | 1 seed |
| A2 | S2 without the prosody aux (only with `--prosody`) | 1 seed |
| A3 | concat fusion instead of cross-attention | 1 seed |
| A4 | capacity control: similar parameter count (branch 2.47M vs 2.72M), no new information | 1 seed |
| A5 | trained S2 with the normaliser switched off at inference | no |
| A6 | frozen backbone (new speaker layers still train), embedding injection (the 20261111-notebook design, trained with real VITS losses) | 1 seed |

Run id format: `{system}_s{seed}_{yyyymmdd}`. Configs are **generated**, never hand-edited:
```bash
python src/research/configs/make_configs.py --pilot      # [--date YYYYMMDD] [--prosody] [--max_steps N]
```

### Running training
```bash
# local plumbing test (6 steps, 9 clips), not a result
python src/research/hkl/train_hkl.py src/research/configs/smoke_local.json

# GPU machine
bash scripts/train.sh src/research/configs/pilot_S1_20261112.json        # one run   (RESUME=1 to continue)
nohup bash scripts/run_parallel.sh src/research/configs/pilot_S1_*.json src/research/configs/pilot_S2_*.json > launcher.log 2>&1 &
bash scripts/run_status.sh                                               # progress of all runs
```
`run_parallel.sh` deals configs round-robin, one run per GPU. A failed run does not stop the others;
`DRY_RUN=1` prints the plan. Each run directory `results/runs/<run_id>/` keeps the config, git commit, `pip_freeze.txt`,
`train_log.csv`, `val_log.csv` (incl. `hkl/alpha`), `best/`, `last/`, `checkpoint-N/` and 10 validation samples.

### Synthesis and the web app
```bash
python src/research/hkl/synthesize.py --ckpt results/runs/<run>/best --text "ನಮಸ್ಕಾರ" --out_dir outputs/demo
python src/research/hkl/synthesize.py --mms facebook/mms-tts-kan --text "ನಮಸ್ಕಾರ" --out_dir outputs/demo
HKL_CHECKPOINT=results/runs/<run>/best python run.py      # http://localhost:8080 ; without it: the newest HKL model in model/, else zero-shot MMS + normaliser
```
API: `POST /api/tts` with JSON `{"text": "..."}` returns `audio/wav`; `GET /api/model-summary`.

---

## 8. Plan from here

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

---

## 9. Open tasks a contributor can take

- **Gold sets (needs a native Kannada speaker):** `src/research/gold/`
  - `normalizer_gold.tsv` (~150 rows): write the correct spoken Kannada for each `raw` in `expected`.
  - `g2p_gold.tsv` (300 words): write the phone sequence in `expected` (phone set in `src/kannada_frontend/g2p.py`,
    space-separated, e.g. `k a n n a ɖ a`).
  - `targeted_testset.tsv` (~156 sentences): check that `raw_text` is natural Kannada, and write how it is read aloud in
    `expected_normalized_text`.
  - Set `status` = `VERIFIED` only after checking. The `proposed*` columns come from our own front-end, so copying
    them blindly grades the system against itself. Unverified rows are never scored. Re-running `make_drafts.py`
    keeps VERIFIED rows. Edit as UTF-8, tab-separated (LibreOffice Calc or Google Sheets).
- **Pilot and full training runs** (§8).
- **Listening-test consent text** in Kannada, and recruiting listeners.
- `src/testing/quality_tts_eval.py`, `src/cnn_model/colab_single_cell.py` and `cnn_test_analysis.py` are old
  Colab-only scripts (they reference undefined names or contain `!pip` lines). Don't build on them.

---

## 10. Rules (please keep them)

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

---

## 11. Known gotchas

- **Windows console + Kannada:** scripts that print Kannada fail with `UnicodeEncodeError: 'charmap'`. Set
  `PYTHONIOENCODING=utf-8` (PowerShell: `$env:PYTHONIOENCODING="utf-8"`).
- **curl on Windows** mangles Kannada in `--data '...'`. Put the JSON in a UTF-8 file and use `--data-binary @body.json`.
- **torchcodec** fails to load on Windows, so audio is decoded with `soundfile` everywhere. Keep it that way.
- **Cython MAS** in finetune-hf-vits needs MSVC on Windows. We use the numba port instead, so you don't need to build it.
- Shell scripts must keep **LF** line endings (`.gitattributes` enforces it). `manifests/**` is byte-exact (`-text`).
- Warnings like "model of type vits to instantiate a model of type hkl_vits" and the `stft return_complex` deprecation
  are expected.
