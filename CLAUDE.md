# CLAUDE.md: HKL-VITS Kannada TTS (research completion project)

Read this at the start of every session. **Full plan:** [PLAN.md](PLAN.md) (task IDs like `P1.3`, `P2.6` refer to it).
**Update this file at the end of every session:** tracker statuses, run registry, decisions, issues, session log.

---

## 1. Project in one paragraph
M.Tech project "A Hybrid Deep Learning Framework for Kannada Text to Speech Conversion (HKL-VITS)" (report by Saniya Nishath; guide **Dr. Chandrika Prasad**, Ramaiah Institute of Technology). The aim is to turn the prototype into a publishable research paper in 3 phases: **(1)** write the missing code and train on GPU, **(2)** verify, fix, and freeze results, **(3)** write the paper. Core idea: Kannada front-end (normalizer + G2P) + grapheme Transformer / phoneme BiLSTM / attention fusion features, injected via a zero-initialised adapter into a fine-tuned `facebook/mms-tts-kan` VITS model.

## 2. Layout
```
D:\vit_kannada_project\
├── verification\                   <- not in git; VERIFICATION_REPORT.md (audit, shareable) + check_checkpoint.py
└── hkl-vits-kannada-tts\           <- git repo (upstream: Ravikumar-Pawar/hkl-vits-kannada-tts); work on branch research-v2
    CLAUDE.md, PLAN.md              <- this file + the plan (moved here 2026-11-12)
    .venv/          local Python 3.13 venv (git-ignored); activate: .venv\Scripts\activate
    app/            FastAPI app, models/, services/ (normalizer, g2p, tokenizer, inference), pipelines/
    cnn-model/      undertrained CNN baseline (not used in the paper)
    testing/        old eval harness + old (invalid) results
    docs/           paper_readiness_plan.md (review findings F1–F11), report/*.md (thesis text)
    dataset/raw/    kn_in_male.zip + line_index_male.tsv (git-ignored)
    third_party/finetune-hf-vits   pinned commit 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89 (2024-02-12)
    report.docx     thesis; template.pdf = guide's JAIT 2026 paper (format reference)
    research/ manifests/ tests/ results/ paper/   <- see PLAN §9
```

## 3. Ground truth (full audit 2026-11-05, see `../verification/VERIFICATION_REPORT.md`; do not contradict without new evidence)
- **The model is NOT trained in any meaningful sense** (repo owner claims otherwise; evidence settles it). The published Drive checkpoint (`1-Q6tD4VsdSi3VJcRQ_DYMy2LIDsZ1BXD`, epoch 10, 1,380 optimizer steps) has **762/762 MMS tensors bit-identical to public `facebook/mms-tts-kan`** + 2,680,516 unused extra params. Re-run: `../verification/check_checkpoint.py`.
- **Current app = plain MMS-TTS.** `app/services/hkl_vits_inference.py` calls only `self.model.mms`; HKL modules have no effect on audio. The notebook's `synthesize_with_mms_backbone` does the same.
- **Current "training" is fake:** app `training.py` feeds `torch.randn`; notebook `HKLLoss` = mean of squared outputs (audio loaded but unused); 10 epochs took ~7 min on T4. Phoneme ids = `ord(x)%256` (app).
- **Dataset:** OpenSLR-79 `kn_in_male`, **2,214 utts, 4.173 h, 36 male speakers (1–146 utts each), 48 kHz/16-bit/mono, CC BY-SA 4.0** (NOT 16,950, NOT single-speaker). Local copy: `dataset/raw/kn_in_male.zip` + `line_index_male.tsv` (git-ignored) (SHA-256 in PLAN §0.3). 2,023 unique sentences; **134 sentences read by >1 speaker** (325 utts), so the split must be grouped by text. ~80 transcripts have digits/Latin/`_letter-en` tags (need cleaning). MMS-kan is single-speaker, tokenizer `is_uroman: False`, `add_blank: True`.
- **HF VITS (transformers 4.57.1):** no training (`NotImplementedError`), embeddings ×√192, duration predictor detaches its input, so HKL must go after the encoder Transformer (PLAN §0.4).
- **Old eval:** "test" set = first 100 training files (2 speakers), no held-out split; `ObjectiveQualityMetrics` undefined in `testing/quality_tts_eval.py`; no WER/CER/MOS ever computed.
- **CNN v2:** 3 epochs on CPU, mel error rose each epoch.
- **Report numbers are untrustworthy:** MOS 4.45 / PESQ 3.83 / STOI 0.95 / MCD 4.62 are template placeholders (`docs/report/testing.md`). Old measured values (PESQ 1.58, STOI 0.05, MCD 103.5) are also invalid (non-aligned, 16 vs 48 kHz).
- **Base model licence:** MMS = CC BY-NC 4.0 (fine-tuned models inherit it).
- **Hardware:** local = RTX 3050 Laptop **4 GB** (dev/inference only); training = **Kaggle** T4/P100 16 GB (~30 GPU-h/week, 12 h sessions).
- **Training framework chosen:** `ylacombe/finetune-hf-vits` @ 6f3f51f (discriminator converted locally into `checkpoints/mms-tts-kan-train`). Our training script is `research/hkl/train_hkl.py` (adapted copy; diff documented in `research/hkl/README.md`).
- **Training GPU (decided 2026-11-12 by user):** pilot + all full runs on the **college GPU** (specs: ?), not Kaggle. Local RTX 3050 4 GB = code, tests, smoke runs only.
- **Split (made 2026-11-12, seed 1234):** train 1,886 / val 109 / test 219 utts (2.74 / 0.17 / 0.36 h after trimming; 36 / 32 / 33 speakers); text-grouped, speaker-stratified; 0 leakage (`results/data_check.json`). Prepared audio = 3.27 h after silence trimming (raw 4.17 h).
- **MMS tokenizer** (76 symbols) drops only `. , ?` from normalised text (`results/mms_vocab_check.json`); punctuation is kept in normalised text because the G2P turns it into pause tokens for the HKL branch.
- **ASR floor check:** MMS-1B-all (kan) on 16 GT test recordings: corpus CER 7.0 % (self-test only, `results/eval/_selftest/`, not a result).

## 4. Integrity rules (non-negotiable)
1. **Never** copy a number from `report.docx`, `docs/report/*`, `source_pack.md`, `testing/*` or `cnn-model/TESTING.md` into results or the paper. Every reported number must come from `results/final/` produced by the Phase 2 pipeline.
2. Tables/figures are **generated by scripts** from result files, never hand-typed.
3. Checkpoint selection uses **validation** loss only, never test metrics.
4. Test split is fixed (seed 1234, manifests committed with SHA-256); never train on it.
5. If a result is negative, report it. Don't tune on the test set to rescue it.
6. Don't claim emotion control, SOTA, or real-time unless measured.

## 5. Conventions
- Audio: **16 kHz mono** everywhere (resample OpenSLR 48 kHz once in data prep). Text: Unicode **NFC**.
- Seeds: data split 1234; training seeds 1, 2, 3.
- Run id: `{system}_s{seed}_{yyyymmdd}` (systems: S0, S0n, S1, S2, A1–A6; see PLAN §P1.5). Configs are generated by `research/configs/make_configs.py`; never hand-edit a generated config.
- Each run directory keeps: config JSON, git commit, `pip freeze`, loss CSV, best-val + last checkpoint, 10 val samples.
- Never commit checkpoints/audio/datasets (`.gitignore` already covers `*.pt`, `*.safetensors`, `dataset/kannada_tts/`, `outputs/*.wav`).
- Git: work on branch `research-v2`; commit only when the user asks.
- Shell: Windows; PowerShell primary, Git Bash available. Local Python 3.13 in `.venv` (torch 2.11.0+cu128, transformers 4.57.1). Training machine needs Python >= 3.11 (numpy 2.5 / pandas 3); pins in `requirements-research.txt`.
- Front-end: one package `kannada_frontend/` (no torch/app deps) used by app, training and eval; bump `FRONTEND_VERSION` on any rule change (it is stored in every checkpoint).
- Native-speaker files are drafts until `status=VERIFIED`: `research/data/transcript_fixes.tsv`, `research/gold/*.tsv`. Unverified rows are never scored.

## 6. Commands (run from `hkl-vits-kannada-tts/`; venv: `.venv\Scripts\activate`)
```bash
pytest tests -q -p no:warnings                       # 180 tests: front-end, HKL model (alpha=0 == MMS), metrics
# data (done locally 2026-11-12; on a new machine use scripts/setup_gpu_machine.sh)
python research/data/download_openslr79.py           # -> dataset/raw (hash-verified)
python research/data/prepare_openslr79.py            # 48k -> 16 kHz, trim, loudness -> dataset/openslr79_16k
python research/data/make_split.py                   # ONLY ONCE (done); the split is committed in manifests/
python research/data/verify_data.py                  # hashes, durations, leakage, 16 kHz mono
python research/data/dataset_stats.py                # results/dataset_stats.json
python research/data/export_hf.py                    # dataset/hf_openslr79 (training input)
python research/gold/make_drafts.py                  # annotator drafts (keeps VERIFIED rows)
# model
python research/configs/make_configs.py --pilot      # research/configs/<run_id>.json (+ pilot_*.json)
python research/hkl/train_hkl.py research/configs/smoke_local.json   # local 6-step plumbing test
bash scripts/setup_gpu_machine.sh                    # training machine, once (Windows: scripts/setup_gpu_machine.ps1)
bash scripts/train.sh research/configs/<run_id>.json # training machine (RESUME=1 to continue)
python research/hkl/synthesize.py --ckpt results/runs/<run>/best --text "..." --out_dir outputs/demo
python research/hkl/param_counts.py                  # results/param_counts.json
# evaluation (Phase 2; put real run names into research/eval/systems.json first)
python research/eval/run_eval.py                     # synth -> asr -> ref -> frontend -> stats -> tables -> figures
python research/eval/make_tables.py --final          # freeze into results/final (P2.7)
python research/mos/build_test.py --mos GT,S0,S1_sX,S2_sY --labels GT,S0,S1,S2 --cmos S2_sY,S1_sX
python research/mos/analyze_mos.py --responses research/mos/responses
# app: serves HKL_CHECKPOINT (trained run dir) or, if unset, zero-shot MMS + normalizer (S0n)
HKL_CHECKPOINT=results/runs/<run>/best python run.py # http://localhost:8080
```

---

## 7. Progress Tracker
Status: `TODO` · `WIP` · `DONE` · `BLOCKED` · `DROPPED` (give the reason)

**Current phase:** Phase 1 (re-planned 2026-11-12, PLAN v2)
**Next action:** user creates the E2E account (KYC), buys credits, launches a 4× L40S node, uploads the bundle, runs `scripts/setup_gpu_machine.sh`, then the pilot via `scripts/run_parallel.sh`. Transcripts are final, so full runs can start right after the pilots. Still open for Phase 2: gold sets + targeted test set (`research/gold/*.tsv`, 0/603 verified).
**Schedule note (2026-12-11):** about one month behind PLAN §6 (no pilot run yet).

### Phase 1: Build & run (target 2026-11-12 → 12-06)
| ID | Task | Status | Notes |
|---|---|---|---|
| P1.0a | Guide agrees: no reuse of unverified numbers | TODO | |
| P1.0b | Authorship + venue (default JAIT) | TODO | deadline/page limit: ? |
| P1.0c | Listening-test approval + consent | TODO | |
| P1.0d | Native annotators + listener list | TODO | |
| P1.0e | Branch `research-v2` / fork decision | WIP | branch `research-v2` created locally; dataset in ignored `dataset/raw/`; fork vs push: ask repo owner; nothing committed yet |
| P1.0f | Kaggle verified + HF token | DROPPED | training on college GPU instead (user, 2026-11-12); HF token not needed (all models public) |
| P1.1a | Pinned env (local + training machine) | DONE | `requirements-research.txt`; local .venv py3.13 torch 2.11.0+cu128; GPU setup `scripts/setup_gpu_machine.{sh,ps1}` |
| P1.1b | finetune-hf-vits cloned + MAS built | DONE | 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89; Cython MAS needs MSVC, so numba port `research/hkl/monotonic_align.py` (identical output, tested) |
| P1.1c | uroman needed for kan? | DONE | No (`is_uroman: False`) |
| P1.1d | MMS vocab coverage check on transcripts | DONE | after normalisation only `. , ?` are dropped by MMS (`results/mms_vocab_check.json`) |
| P1.2e | Speaker strategy: multi-speaker (A) vs subset (B) | DONE | A (all 36, new 36x256 speaker embedding); resize tested; fallback B if pilot unstable |
| P1.2f | Transcript cleaning (digits/Latin/_letter tags) | DONE | 2026-12-11: guide confirmed all 74 drafts correct → VERIFIED, imported; manifests rebuilt (only `text_clean` of these 74 train rows changed; val/test byte-identical); HF dataset re-exported |
| P1.2a | Data prep: NFC, 16 kHz, trim | DONE | soxr VHQ, trim top_db 45 + 50 ms margin, -20 dBFS RMS; 4.17 h -> 3.27 h; 0 trim fallbacks; >99.99 % energy kept (60-file check) |
| P1.2b | Fixed split + manifests + SHA256 | DONE | 1886/109/219; `manifests/` + SHA256SUMS; verify_data.py: 0 leakage |
| P1.2g | Duration filter (2 utts > 20 s) | DONE | `max_duration_in_seconds: 20` in base config (2 train utts dropped by the trainer, logged) |
| P1.2c | dataset_stats.json | DONE | `results/dataset_stats.json` |
| P1.2d | HF dataset export | DONE | `dataset/hf_openslr79` (audio embedded, 361 MB); Kaggle upload dropped |
| P1.3 | Normalizer + G2P fixes | DONE | `kannada_frontend/` v2.0.0: own number engine (indic_numtowords wrong on 50/120 checked values), all PLAN bugs + spaced phone numbers, time/date suffixes, 50-word English lexicon; IPA-like phones, generated 56-token inventory, 0 `<unk>` on Kannada |
| P1.3x | Unit tests (≥60 cases) | DONE | 162 front-end tests |
| P1.3y | Gold normalizer/G2P sets (native) | WIP | drafts: 147 normalizer + 300 G2P rows, `expected` left empty for the annotator (`research/gold/README.md`) |
| P1.4a | Discriminator conversion (kan) | DONE | `checkpoints/mms-tts-kan-train` (46.7 M discriminator params) |
| P1.4b | HKL adapter injection | DONE | `HKLVitsTextEncoder(utils.modeling_vits_training.VitsTextEncoder)`: delta added to `encoder` output before `project`; ReZero alpha init 0 (deviation logged in Decisions) |
| P1.4c | Prosody aux head (optional) | WIP | implemented (`hkl_prosody_aux`, pyworld F0/energy, MAS-aligned); keep/drop after pilot |
| P1.4d | Collator / training-script patch | DONE | `research/hkl/train_hkl.py`; local smoke run OK (alpha moves, best/last export, samples) |
| P1.4e | Inference script + app wiring; retire fake trainer | DONE | `research/hkl/synthesize.py` (deterministic per-utt seeds); app uses it via `HKL_CHECKPOINT`; fake trainer moved to `legacy/` |
| P1.4f | Sanity tests (α=0 ⇒ MMS, grads, params) | DONE | `tests/test_hkl_model.py` (12 tests); `results/param_counts.json` (S2 HKL branch 2.72 M; generator backbone 36.29 M = MMS) |
| P1.5a | Config generator + configs | DONE | `make_configs.py`: S1x3, S2x3, A1, A3, A4, A6 + 2 pilots (A2 only with `--prosody`) |
| P1.6a | Targeted test set (150–200, native-checked) | WIP | 156 draft sentences in 13 categories, none in OpenSLR; UNVERIFIED |
| P1.7a–i | Eval scripts + metric self-tests | DONE | `research/eval/` (synth_all, asr_cer, ref_metrics, rtf, frontend_eval, stats, make_tables, make_figures, run_eval) + `tests/test_metrics.py`; fake-data dry run OK |
| P1.8 | Listening-test tool + design | DONE | `research/mos/` PROTOCOL.md (pre-registered exclusion), build_test.py, static site, analyze_mos.py; dry run OK; Kannada consent text needs the annotator |
| P1.9a | Pilot S1 (college GPU) | TODO | user runs `research/configs/pilot_S1_20261112.json`; steps/batch/LR: ? ; h/run: ? |
| P1.9b | Pilot S2 (college GPU) | TODO | user runs `research/configs/pilot_S2_20261112.json` |
| P1.9c | Full runs (see registry) | TODO | |

### Phase 2: Verify & finalize (target 12-07 → 12-20)
| ID | Task | Status | Notes |
|---|---|---|---|
| P2.1a–f | Integrity checks (leakage, SR, α≠0, repro, listening, params/RTF) | TODO | |
| P2.2 | Objective eval + stats | TODO | |
| P2.3 | MOS / CMOS study | TODO | listeners kept/removed: ? |
| P2.4 | Error analysis | TODO | |
| P2.5 | Fix-and-rerun loop | TODO | |
| P2.6 | Decision gate (full vs fallback framing) | TODO | |
| P2.7 | Freeze results, tag, upload checkpoints | TODO | tag/commit: ? |

### Phase 3: Paper (target 12-14 → 2027-01-10)
| ID | Task | Status | Notes |
|---|---|---|---|
| P3.1 | Template + paper/ setup | TODO | |
| P3.2 | Draft sections | TODO | |
| P3.3 | Verified refs.bib | TODO | |
| P3.4 | claims_trace.md + similarity check | TODO | |
| P3.5 | Demo/code release, guide review, submit | TODO | submission id/date: ? |

### Run registry
| Run id | System | Seed | Steps | Where | Best val mel-loss | Status | Notes |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

---

## 8. Decisions log (date: decision, reason)
- 2026-11-05: Training framework = finetune-hf-vits; HKL features injected as zero-init residual adapter before the text-encoder prior projection. Reason: provides real VITS losses + discriminator for MMS checkpoints.
- 2026-11-05: Drop PESQ/STOI; use ASR-CER, MCD-DTW, F0 RMSE, MOS/CMOS. Reason: synthetic vs reference audio is not time-aligned.
- 2026-11-05: CNN baseline replaced by S0 (MMS zero-shot) and S1 (plain fine-tune). Reason: CNN was undertrained (3/30 epochs).
- 2026-11-05: Train on Kaggle, develop locally. Reason: local GPU has 4 GB.

- 2026-11-05: Rejected repo owner's proposal to "start with the paper directly". Reason: full audit (../verification/VERIFICATION_REPORT.md) shows the published checkpoint = unmodified MMS and no valid results exist. Pending guide confirmation (P1.0a).
- 2026-11-12: Speaker strategy A (all 36 speakers, learned speaker embedding). Reason: uses all data; resize path tested.
- 2026-11-12: Training on the college GPU, not Kaggle (user decision). Local GPU only for code, tests and smoke runs.
- 2026-11-12: HKL gate = ReZero (alpha init 0, W_adapt default init) instead of zero-init W_adapt AND alpha = 0. Reason: with both at zero no gradient reaches either; alpha = 0 still makes step 0 == MMS (tested).
- 2026-11-12: Own Kannada number engine instead of indic_numtowords. Reason: the library is wrong on 50/120 checked values (e.g. 250 -> ಇನ್ನೂ, 110 -> ನೂ).
- 2026-11-12: Checkpoint selection = lowest `val_loss_mel_full` (deterministic full-utterance mel L1 on the val split). Upstream validated on train with a random slice.
- 2026-11-12: MCD restricted to reference speech frames (energy within 40 dB of max); mcep = SPTK sp2mc/freqt (pysptk-equivalent). Reason: otherwise pauses dominated by the noise floor drive the score.
- 2026-12-11: Training on **E2E Networks** (paid from project funds; college needs a GST invoice). Plan: one 4× L40S (48 GB) GPU node, ~₹408/h + 18 % GST (rate card, confirm live), prepaid credits. Setup → pilot S1+S2 on 2 GPUs → settings fixed → 10 full runs via `scripts/run_parallel.sh` (3 waves on 4 GPUs) → evaluation on the same node. Code transferred as `dataset/hkl-research-v2.bundle` (git bundle; no GitHub needed).
- 2026-12-11: The 74 transcript fixes are final: the guide (Dr. Chandrika Prasad) confirmed all machine drafts correct and gave permission to proceed. Each row's `note` records this. Paper wording: "74 transcripts containing digits/Latin text were rewritten as spoken Kannada and checked by a native speaker (the project guide)".
- 2026-11-13: Order = annotator fixes the 74 transcripts WHILE the pilots run; full runs start only after the fixes are imported (no retraining). If the fixes are late, the full runs go ahead without them and this is reported; never apply them mid-way through a set of runs.
- 2026-11-12: Rejected the author's second claim that `hkl_vits_kannada_tts_20261111.ipynb` is "kind of completed" and paper-ready (Issues I1–I3). Keep PLAN (finetune-hf-vits, full VITS losses); port its G2P/normalizer fixes into P1.3 as a starting point.

## 9. Open questions
- Will the repo owner and guide accept the audit? (Share ../verification/ folder.)
- Speaker strategy (P1.2e): all 36 speakers with speaker embedding, or a subset?
- Target venue + deadline (default JAIT)?
- Is a college GPU available (paper_readiness_plan mentions an RTX 5000-series)?
- Can we get the guide's fine-tuned Whisper-small Kannada ASR model as a second ASR for CER?
- Fork vs branch on upstream repo?

## 10. Issues found (id: description → fix / status)
- (PLAN §0.2 and §P1.3 list known bugs)
- I1 (2026-11-12) `hkl_vits_kannada_tts_20261111.ipynb` (author says "kind of completed"): **no results exist**. Saved output stops at Epoch 1/10, 968/1772 steps, on CPU (torch 2.14.1+cpu, Colab TPU runtime, 2.34 s/it, so ~11.5 h for 10 epochs). No checkpoint, no val loss, no audio, cell 9 export never ran. The notebook's own markdown says it "does not establish MOS, intelligibility, or quality improvement". → Not usable for the paper as-is; plan unchanged.
- I2 Design limits of that notebook (verified against transformers v4.57.1 `modeling_vits.py`): (a) MMS frozen, so voice/decoder can't adapt to the data; only 7.37M HKL params train; (b) duration predictor `torch.detach(inputs)` (l.739) + `torch.ceil` (l.1365) ⇒ **zero gradient to durations**, so the "prosody" net can't learn timing; (c) loss = DTW'd multi-res STFT against *other speakers'* recordings (36 speakers vs single-voice MMS), so it's dominated by timbre mismatch; (d) prior noise sampled every forward (l.1387); (e) adapter not zero-init (std 0.01, scale 0.1) and added to `embed_tokens` output, which is then ×√192 (l.1178), so step 0 ≠ MMS; (f) no plain-fine-tune or capacity-control baseline possible.
- I3 Reusable from that notebook: G2P table now has ಎ ಏ ಐ ಒ ಓ ಔ ಋ ಳ ಞ ಙ ಛ ಝ + ೈ ೌ ೃ and virama handling; currency order fix (₹250 → number + ರೂಪಾಯಿ); speaker-ID parser; masked encoders/fusion; first-step gradient check. Still broken: decimals (`3.5` → `ಮೂರು ... 5`), dates (`05/11/2026` keeps digits), phone numbers read as one huge number, no NFC, anusvara always `m`, num2words output only checked for "no digits", not correctness.
- I5 (2026-11-12) `indic_numtowords` gives wrong or truncated Kannada numbers (250 -> ಇನ್ನೂ, 110 -> ನೂ, 1000 -> ಒಂದು ಸಾವಿರದ). -> replaced by `kannada_frontend/numbers.py`. DONE.
- I6 (2026-11-12) finetune-hf-vits Cython MAS needs MSVC on Windows. -> numba port, tested identical. DONE.
- I7 (2026-11-12) `torchcodec` DLL fails to load on Windows (datasets audio decoding). -> audio decoded with soundfile everywhere. DONE.
- I8 (2026-11-12) Two OpenSLR transcripts use the Kannada digit ೦ instead of anusvara ಂ (ಆಳುತ್ತಿದ್ದರ೦ತೆ, ಅ೦ಗರಚನಾ…); the normalizer read them as "ಸೊನ್ನೆ". -> rule in `kannada_frontend/normalizer.py` (+ tests). DONE.
- I4 (2026-11-12) `kn_in_male.zip` (840 MB) and `line_index_male.tsv` sit at the repo root and are **not git-ignored** (`.gitignore` only covers `dataset/*.zip`). → Moved to `dataset/raw/` (SHA-256 unchanged) and added `dataset/raw/`, `dataset/openslr79_16k/`, `*.zip` to `.gitignore`. Status: DONE 2026-11-12.

## 11. Session log (newest first, 1–3 lines each)
- 2026-12-11: Guide confirmed the 74 transcript drafts → imported as VERIFIED, split rebuilt (val/test unchanged), data verified, stats + HF export regenerated. Waiting for the user's training/GPU plan.
- 2026-11-12/13 (4): Wrote the annotator guide (Claude Doc "Fixing the Kannada Transcripts: Annotator Guide", https://claude.ai/artifact/LBvATByLWoCyyptMHGVi9R), built `dataset/annotator_pack.zip`, added import + REJECTED handling + val/test freeze guard to the split. Fixed digit-zero-for-anusvara (I8); front-end 2.0.1. First commit on `research-v2` (user approved).
- 2026-11-12 (3): Phase 1 code written and tested locally (180 tests pass): env, data pipeline (prepared, split, exported), `kannada_frontend` v2, HKL model + trainer + synthesizer + app wiring, eval suite + MOS tooling, GPU setup scripts, annotator drafts. Local 6-step smoke training OK. CLAUDE.md/PLAN.md moved into the repo. Stopped before the pilot (user runs it on the college GPU). Nothing committed.
- 2026-11-12 (2): Measured the local dataset files (counts, durations, speakers, licence, SHA-256, special transcripts, cross-speaker duplicate sentences). Rewrote PLAN.md as v2: text-grouped split, transcript cleaning (P1.2f), MMS vocab check (P1.1d), HF VITS constraints (§0.4), A6 = notebook method, timeline +1 week. Found I4.
- 2026-11-12: Reviewed new `hkl_vits_kannada_tts_20261111.ipynb` (code + all saved outputs) against the pinned HF VITS source. Verdict: a real improvement in design (audio loss, HKL now reaches the waveform), but training never finished, there are no results, and the frozen-MMS spectral-loss design can't train durations. Not a basis for the paper; front-end fixes are worth porting into P1.3. See Issues I1–I3.
- 2026-11-05 (2): Full audit of all files + both notebooks' outputs + downloaded published checkpoint. Proved checkpoint MMS weights = public MMS. Found dataset has 36 speakers (corrected plan), uroman not needed. Wrote verification/VERIFICATION_REPORT.md + check_checkpoint.py; updated PLAN.md (P1.2e speaker strategy, speaker-stratified split, G2P bug list).
- 2026-11-05: Reviewed repo, re-verified review findings F1–F11 against the code, wrote PLAN.md + CLAUDE.md. No code changed yet.
