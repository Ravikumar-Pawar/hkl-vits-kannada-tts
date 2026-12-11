# HKL-VITS Kannada TTS: Completion Plan (3 Phases), v2

> **Version:** v2, 2026-11-12 (replaces v1 of 2026-11-05) · **Repo:** `hkl-vits-kannada-tts/` (upstream: github.com/Ravikumar-Pawar/hkl-vits-kannada-tts)
> **Progress tracking:** task status lives in [CLAUDE.md](CLAUDE.md) (§ Progress Tracker). This file is the *what* and *how*; CLAUDE.md is the *where we are*.
> **Companion documents:** [verification/VERIFICATION_REPORT.md](../verification/VERIFICATION_REPORT.md) (audit of the old code and published checkpoint, 2026-11-05) and [docs/paper_readiness_plan.md](docs/paper_readiness_plan.md) (review findings F1–F11, still accurate except "one speaker": there are 36).

### Implementation status (2026-11-12, end of day)
Phase 1 code is written and tested locally (180 tests). Live task status is in CLAUDE.md § 7. Changes from the text below that came out of implementation:
- Training runs on the **college GPU** (user decision), not Kaggle. Kaggle notes in §2 apply only as a fallback.
- HKL gate: **ReZero**, i.e. α = 0 at start with `W_adapt` at default init (not both zero, which would block all gradient). Step 0 is still identical to MMS.
- Reference metrics live in one script, `research/eval/ref_metrics.py` (MCD, F0, V/UV, rate), instead of `mcd_dtw.py` + `f0_metrics.py`.
- `indic_numtowords` was replaced by our own number engine (the library is wrong on many values). The Cython MAS was replaced by a numba port.
- Checkpoint selection: lowest `val_loss_mel_full`, a deterministic full-utterance mel L1 on the val split.

### What changed in v2
1. **Dataset facts re-measured from the local files** (`kn_in_male.zip` + `line_index_male.tsv`, see §0.3). New: 134 sentences are read by more than one speaker, so the split must be **grouped by text** as well as stratified by speaker. ~80 transcripts contain digits, Latin letters or `_letter-en` tags and need cleaning.
2. **Author's new notebook reviewed** (`hkl_vits_kannada_tts_20261111.ipynb`, §0.2). It is a better design than the old one, but it **never finished training and has no results**. Its front-end fixes are ported in P1.3; its method becomes the optional ablation **A6**.
3. **HF VITS internals verified** against `transformers` 4.57.1 source (§0.4). This settles where the HKL adapter must go and why the prosody head needs its own loss.
4. **Timeline moved one week later** (§6), because Phase 1 started on 2026-11-12, not 11-05.

> **Why we don't start with the paper (rejected twice: 2026-11-05 for the old checkpoint, 2026-11-12 for the new notebook):** no trained HKL model and no valid measurement of any kind exist yet. A paper written now would have nothing to report.

---

## 0. Starting point (verified)

### 0.1 What is real and reusable
| Asset | Location | State |
|---|---|---|
| FastAPI app + web UI | `app/main.py`, `app/routers/`, `app/templates/` | Works, but serves plain MMS-TTS |
| Text normalizer | `app/services/kannada_text_normalizer.py`; improved copy in the 20261111 notebook | Currency order fixed in notebook; decimals/dates/phones still broken (§P1.3) |
| G2P | `app/services/kannada_g2p.py`; improved copy in the 20261111 notebook | Notebook version has full vowel/consonant/vowel-sign table + virama; anusvara still always `m` |
| HKL encoder modules | `app/models/*`; masked versions in the 20261111 notebook | Notebook versions have padding masks; reuse them |
| Dataset (local) | `dataset/raw/kn_in_male.zip` (840 MB), `line_index_male.tsv` | Complete and consistent (§0.3); git-ignored (moved 2026-11-12) |
| Speaker-ID parser, gradient check | 20261111 notebook | Reuse |
| Report & docs | `report.docx`, `docs/report/*.md`, `source_pack.md` | Thesis text; **its numbers must not be reused** |
| Format reference | `template.pdf` | Guide's JAIT 2026 paper (*An ASR Transformer-Based Model for Kannada…*) |

### 0.2 What is broken or missing
1. **No trained HKL model exists.**
   - The old published checkpoint = unmodified `facebook/mms-tts-kan` (762/762 tensors identical; `../verification/check_checkpoint.py`).
   - The 20261111 notebook stopped at **epoch 1/10, step 968/1772, on CPU** (2.34 s/step). There is no checkpoint, no validation loss and no audio.
2. **The 20261111 notebook's method can't support the paper's claims as designed** (details in CLAUDE.md Issue I2):
   - MMS is frozen, so the voice and decoder can't adapt.
   - The loss is a DTW-aligned spectral loss against recordings by 36 *other* speakers, so it mostly measures voice mismatch.
   - Durations get **no gradient** (duration predictor detaches its input + `torch.ceil`), so its "prosody" net can't learn timing.
   - There is no adversarial, KL or duration objective, and no plain-fine-tune baseline.
3. **Old app trainer is fake.** `app/pipelines/training.py` feeds `torch.randn`; the old notebook loss has no audio target. Phoneme ids = `ord(x) % 256`.
4. **No valid evaluation ever run.**
   - The old "test" set = the first 100 training files.
   - PESQ/STOI were computed on unaligned 16 vs 48 kHz audio.
   - Report numbers (MOS 4.45, PESQ 3.83, STOI 0.95, MCD 4.62) are template placeholders.
5. **Front-end bugs remaining after the notebook fixes:**
   - Decimals: `3.5` → `ಮೂರು ... 5`.
   - Fractions: `3 1/2` (occurs in the data).
   - Dates: `05/11/2026` keeps its digits.
   - Phone/OTP numbers are read as one huge number.
   - Kannada digits ೦–೯ (occur in the data) are not handled.
   - `_letter-en` acronym tags (occur in the data) are not handled.
   - No NFC step.
   - Anusvara is always `m`.
   - `num2words` output is checked only for "no digits left", never for correctness.
6. **CNN baseline** trained 3/30 epochs on CPU; not used.

### 0.3 Hard facts (measured 2026-11-12 from the local files; use these numbers everywhere)
**Dataset: OpenSLR SLR79 `kn_in_male`**
- `kn_in_male.zip` SHA-256 `38e3c0c51f792a3655cc8f4747b339df8ec4b1031a0fff590c1a1af6a8bbbcdf`; `line_index_male.tsv` SHA-256 `8608efbbe7432bfb9e5dee5d683891c59bf85b6e9fe9d53a4a0a667803d6813e`. The TSV is byte-identical to the `line_index.tsv` inside the zip.
- **Licence: CC BY-SA 4.0** (`LICENSE` file inside the zip). Cite He et al., LREC 2020.
- **2,214 utterances**, all present in both the zip and the TSV; no duplicate ids; 2 TSV columns (`id`, `text`).
- **4.173 h**. Audio: **48 kHz, 16-bit, mono** (all files).
- Duration: mean 6.79 s, median 6.23 s, min 1.28 s, max 26.79 s; 22 utts < 2 s, 40 > 15 s, 2 > 20 s.
- **36 male speakers** (id = 2nd field of `knm_<speaker>_<n>`):
  - 33 speakers have ≥ 10 utts (2,205 utts).
  - 3 speakers have < 10: 06500 (7), 05369 (1), 01796 (1).
  - Largest: 02894 (146 utts, 17.3 min), 04689 (111, 12.6 min), 00574 (98, 7.8 min), 00271 (93, 9.0 min), 07524 (93, 11.8 min).
- Text, sentence counts:
  - **2,023 unique sentences**; 134 sentences are read by more than one speaker (325 utts), e.g. ನೇರವಾಗಿ ಮುಂದುವರಿ ×5.
  - One speaker repeats one sentence.
- Text, normalization:
  - All transcripts are already NFC.
  - 56.1 chars on average (2–190); 1,009 end with `.`.
- Text, characters:
  - 70 distinct Kannada code points; rare: ಝ ×1, ಓ ×5, ಋ ×8.
  - ZWNJ ×59, ZWJ ×10.
- Text, transcripts that need cleaning:
  - **62 contain ASCII digits** (e.g. `1906ರಲ್ಲಿ`, `3 1/2`, `ಟಿ20`), plus a few with Kannada digits.
  - **10 contain Latin letters**, including `_letter`/`_letter-en` acronym tags (e.g. `ಜಿ_letter-en ಪಿ_letter-en ಎಸ್_letter-en`), `U-ತಿರುವು`, `ನಾಲ್ಕುxನೂರು`.
  - Also curly quotes, `/`, `( )`, and 10 double spaces.

**Base model: `facebook/mms-tts-kan`**
- VITS, 36,291,696 params, 16 kHz output, `num_speakers: 1`.
- Tokenizer `is_uroman: False`, `add_blank: True`.
- Licence **CC BY-NC 4.0** (fine-tuned models inherit it).
- Pin revision `30e3c5d533e8c559c10bf0d25637fea51b95bd7c` (the revision the 20261111 notebook used; confirm it is the current `main` and record it).

**Hardware**
- Local: RTX 3050 Laptop **4 GB** (development, tests, small inference).
- Training: **Kaggle** T4/P100 16 GB (~30 GPU-h/week, 12 h sessions), or a college GPU if granted. **Never train on CPU**: the 20261111 run shows 10 epochs would take ~11.5 h on CPU and still not finish.

### 0.4 HF VITS internals that constrain the design (`transformers` v4.57.1 `models/vits/modeling_vits.py`)
- l.1322: `VitsModel.forward(labels=…)` raises `NotImplementedError`. **HF has no VITS training**, so we use `finetune-hf-vits` (its own training model + discriminator).
- l.1178: text encoder does `embed_tokens(ids) * sqrt(hidden_size)`. Anything added at `embed_tokens` output is scaled ×13.9. **Inject after the encoder Transformer, before the prior projection** (as in P1.4b), not at the embedding.
- l.739: the (stochastic) duration predictor calls `torch.detach(inputs)`. **Duration loss never sends gradient into the text encoder or the HKL branch.** HKL can influence durations only via the duration predictor learning to read `h'`. If we want HKL to learn timing directly, it needs its own auxiliary duration target (P1.4c).
- l.1365 / l.1387: inference rounds durations with `torch.ceil` and samples prior noise every call. For reproducible evaluation, fix the seed per utterance and record `noise_scale`, `noise_scale_duration` and `speaking_rate`.
- Check the same three facts in the `finetune-hf-vits` model copy we pin (it vendors its own modeling code).

---

## 1. Goal and the claims the paper will make

**Goal:** a reproducible Kannada TTS system in which Kannada-specific linguistic features (normalized text → G2P phonemes → grapheme/phoneme encoders → attention fusion) actually condition a fine-tuned MMS-VITS model. It is evaluated against proper baselines with standard, valid metrics.

**Target claims (only if the measurements support them):**
- C1. A Kannada text front-end (normalizer + G2P) that measurably fixes numbers, currency, dates, acronyms, conjuncts and geminates. Measured as normalizer/G2P accuracy on a gold set, plus targeted-set CER.
- C2. HKL-VITS (MMS + HKL adapter, fine-tuned on OpenSLR-79) improves intelligibility (ASR-CER) and/or naturalness (MOS/CMOS) over (a) zero-shot MMS and (b) plain fine-tuned MMS.
- C3. Ablations show which component contributes: phoneme branch, fusion, prosody auxiliary loss, normalizer, and full fine-tuning vs frozen-backbone adaptation (A6).

**Fallback framing (if HKL ≈ plain fine-tuning):** "Kannada front-end processing and fine-tuning of MMS-TTS: an empirical evaluation", reporting the HKL adapter honestly as a null result. That paper is still publishable. The decision is taken at the **Phase 2 gate (§P2.6)**, not before.

**Non-claims (never write these):** emotion control, "state-of-the-art", "real-time" unless RTF is measured, a learned prosody predictor unless P1.4c trains and is evaluated, any number not produced by the Phase 2 pipeline.

---

## 2. Compute strategy

| Work | Where | Why |
|---|---|---|
| Code dev, unit tests, front-end, data prep, small inference, metric debugging | **Local** (RTX 3050 4 GB / CPU) | Fast iteration; nothing here needs > 4 GB |
| Pilot training and all full training runs | **College GPU** (user decision 2026-11-12; Kaggle T4/P100 as fallback) | VITS + discriminator needs ~10–16 GB at useful batch sizes |
| ASR-based CER (MMS-1B-all ≈ 4 GB fp16) | College GPU (it also fits the local 4 GB GPU at batch 8, tested) | VRAM |
| MCD / F0 / statistics / tables / figures | **Local** | CPU-bound |

**Kaggle rules of thumb:**
- Enable Internet + GPU (phone-verified account).
- Upload the prepared 16 kHz dataset + manifests **once** as a private Kaggle Dataset; don't re-download OpenSLR in every session.
- Keep checkpoints in `/kaggle/working` and save the notebook version so its output can be attached to the next session (resume across the 12 h limit).
- Pin package versions in the first cell.
- Assert `torch.cuda.is_available()` at the top and stop if it is false.

**GPU budget estimate:** ~12–15 training runs × 2–4 h ≈ 35–55 GPU-h, which is **~2 weeks of Kaggle quota**. The pilot (P1.9a) fixes the real per-run time; update this estimate after it.

---

## 3. PHASE 1: Gather missing pieces, write the code, run on GPU
**Target window:** 2026-11-12 → 2026-12-06 (≈3.5 weeks)

### P1.0 Prerequisites and decisions (do first, mostly non-code)
- [ ] **P1.0a** Guide agrees: no number from the current report is reused unless re-measured. Also agrees that neither the old checkpoint nor the 20261111 notebook counts as a result (share `../verification/` + CLAUDE.md Issues I1–I3).
- [ ] **P1.0b** Authorship order + target venue fixed. Default suggestion: **JAIT** (same journal/format as `template.pdf`). Alternatives: IEEE INDICON / NCC / SPCOM, Interspeech/ICASSP low-resource workshops. Record deadline + page limit in CLAUDE.md.
- [ ] **P1.0c** Approval for the native-speaker listening test (consent text, how responses are stored).
- [ ] **P1.0d** Identify 1–2 **native Kannada annotators** (gold sets, ~80 transcript fixes, targeted-set checking). Start a list of 15–20 **listeners** for Phase 2.
- [ ] **P1.0e** Repo hygiene:
  1. `git checkout -b research-v2`. Confirm with the repo owner whether to fork or push a branch.
  2. **Move `kn_in_male.zip` and `line_index_male.tsv` to `dataset/raw/`** and add `dataset/raw/` + `*.zip` to `.gitignore`. Today they sit at the repo root and are *not* ignored, so the 840 MB zip could be committed by accident.
  3. Never commit checkpoints or audio.
- [ ] **P1.0f** Kaggle account phone-verified; HF account + token (to pull models, optionally push the converted discriminator checkpoint).

### P1.1 Environment
- [ ] **P1.1a** Local venv + `requirements-research.txt` pinned for both local Python **3.13** and Kaggle (~3.10/3.11).
  - Packages: torch, torchaudio, transformers (version required by finetune-hf-vits; check against 4.57.1), accelerate, datasets, librosa, soundfile, soxr, pyworld, pysptk (or a librosa MCEP), jiwer, scipy, pandas, matplotlib, indic-numtowords, Cython, pytest.
  - Locally `transformers` isn't installed yet.
- [ ] **P1.1b** Clone `github.com/ylacombe/finetune-hf-vits` into `third_party/finetune-hf-vits`:
  - Pin the commit hash in CLAUDE.md.
  - Build its Cython monotonic-alignment module.
  - Read its training model: record the text-encoder class/attribute names and confirm the §0.4 facts hold in its copy.
  - Check how it handles `speaker_id_column_name` and adding speaker embeddings to a 1-speaker checkpoint.
- [x] **P1.1c** uroman: **not needed** (`is_uroman: False`). The tokenizer interleaves blanks (`add_blank: True`), so the HKL grapheme branch uses the same ids.
- [ ] **P1.1d** **MMS vocabulary coverage check.** Run the MMS tokenizer over all 2,214 transcripts (after cleaning) and list characters it drops or maps to unknown: ZWNJ/ZWJ, `.`, `,`, quotes, digits. Decide per character: keep, strip or map. Write the rule into the normalizer.

### P1.2 Data pipeline → `research/data/`
- [ ] **P1.2a** `prepare_openslr79.py --zip dataset/raw/kn_in_male.zip --tsv dataset/raw/line_index_male.tsv --out dataset/openslr79_16k`:
  - Verify both SHA-256 values (§0.3) before doing anything.
  - Read audio **directly from the zip** (no 48 kHz copy on disk needed).
  - Resample 48 kHz → **16 kHz mono** (`soxr` high quality).
  - Trim leading/trailing silence (fixed top_db, logged); loudness-normalize (fixed target, logged).
  - Text: NFC, collapse spaces, **apply the transcript-cleaning table** (P1.2f).
- [ ] **P1.2f** **Transcript cleaning** (new):
  - Script lists all "special" utterances: ASCII/Kannada digits, Latin letters, `_letter` tags, `/`, `x`, quotes, brackets. Expect ~80.
  - A native annotator writes the **spoken form** of each in `research/data/transcript_fixes.tsv` (`id, original, cleaned, note`). Example: `ಜಿ_letter-en ಪಿ_letter-en ಎಸ್_letter-en` → `ಜಿ ಪಿ ಎಸ್`; `1906ರಲ್ಲಿ` → what the speaker actually said (listen to the file).
  - These fixed transcripts are used for **training** (otherwise the normalizer's errors become label noise).
  - These utterances go to **train only**, never val/test.
- [ ] **P1.2e** **Speaker strategy** (decide before P1.2b):
  - **(A, recommended) Multi-speaker fine-tune on all 36 speakers** with a learned speaker embedding (`speaker_id_column_name` in finetune-hf-vits; feasibility checked in P1.1b). Uses all 4.17 h; evaluation synthesizes with the reference speaker's id.
  - **(B) Single-speaker subset:** speaker 02894 (146 utts, 17.3 min) or the top-3 (02894 + 04689 + 07524 ≈ 41.7 min). Simpler, but very little data.
  - The 20261111 notebook's **speaker-disjoint** split does *not* fit option A (unseen speakers have no embedding). Keep it only as an optional extra test (unseen-speaker CER).
  - Record the choice in CLAUDE.md; the paper's dataset section must state it.
- [ ] **P1.2b** Fixed split, **seed 1234**, **stratified by speaker and grouped by sentence text**:
  1. All 325 utts whose text is read by more than one speaker → **train** (no sentence may appear in two splits).
  2. All P1.2f "special" utts → **train**.
  3. Speakers with < 10 utts (06500, 05369, 01796) → **train**.
  4. From each remaining speaker's unique-text utts, sample ~10% → **test** and ~5% → **val**. Target ≈ 220 test, ≈ 110 val, rest train.
  - Optional (if option B or an unseen-speaker test is wanted): hold out 2–3 whole speakers as `test_unseen`.
  - Write `manifests/{train,val,test}.csv` (`id, speaker, wav_path, text_raw, text_clean, duration_s`).
  - Commit the manifests (small) + `manifests/SHA256SUMS`, including the two raw-data hashes.
- [ ] **P1.2c** `dataset_stats.py` → `results/dataset_stats.json`: #utts, hours (total and per split), per-speaker counts, duration min/mean/median/max, char-length stats, character inventory, #special utts. **These are the dataset numbers for the paper**, and they must reproduce §0.3 for the full set.
- [ ] **P1.2g** Duration filter for training: drop or keep the 2 utts > 20 s according to finetune-hf-vits's `max_duration_in_seconds`. Log what was dropped. Eval sets are not filtered.
- [ ] **P1.2d** Export to HF `datasets` format (audio + text + speaker columns) as required by `run_vits_finetuning.py`; upload as a private Kaggle Dataset.

### P1.3 Front-end fixes + unit tests → `app/services/` (single module shared by app, training and eval)
**Start from the 20261111 notebook's normalizer and G2P** (they already fix the vowel/consonant table, virama and currency order). Then fix the remaining issues, with a test for each:
- **Normalizer**
  - [ ] Verify `num2words(n, lang="kn")` output for 0–100, 100s, 1000s, lakh/crore against a native speaker. Write the expected strings into tests. Don't trust "no digits left".
  - [ ] Decimals (`3.5`), fractions (`3 1/2`, occurs in data), percentages (`25%`), ordinals (`4ನೆಯ`), years + case suffixes (`1906ರಲ್ಲಿ`, `2015 ರ`), dates (`05/11/2026`), times, ranges (`12 ರಿಂದ 15`, `10-20`).
  - [ ] Indian grouping (`1,00,000`), phone/OTP digit-by-digit (use the config's `digit_context_words`), alphanumerics (`ಟಿ20`), **Kannada digits ೦–೯**.
  - [ ] Number protection: expand numerics **before** the punctuation map, so `.` inside numbers isn't turned into ` ... `.
  - [ ] Acronyms / Latin: strip `_letter(-en)?` tags; spell isolated Latin capitals with Kannada letter names (small lexicon); document the policy for other English tokens.
  - [ ] NFC first; ZWNJ/ZWJ and punctuation per the P1.1d coverage rule.
- **G2P**
  - [ ] Anusvara ಂ → homorganic nasal (velar ŋ, palatal ɲ, retroflex ɳ, dental n, labial m; word-final/before sonorant: `m`).
  - [ ] ಅಃ/visarga context, ಱ/ೞ (rare), nukta forms; geminate + vowel sign (ಕ್ಕೆ) test.
  - [ ] Choose one consistent phone set: IPA-like **phonemes, not CV syllables**. The notebook tokenizer still uses syllables like `kaa`. **Generate** the `KannadaPhonemeTokenizer` inventory from the G2P table; assert zero `<unk>` over all 2,214 transcripts.
  - [ ] Unify: app, training and eval import the same module; delete the duplicate copies in notebooks.
- [ ] **P1.3x** `tests/test_normalizer.py`, `tests/test_g2p.py` (pytest): ≥ 60 cases, including every bug above and every special transcript class found in P1.2f.
- [ ] **P1.3y** Gold sets for Phase 2 metrics (native annotator):
  - `research/gold/normalizer_gold.tsv`: ~150 raw → expected normalized.
  - `research/gold/g2p_gold.tsv`: ~300 words → expected phonemes.
  - **Not** taken from the test split.

### P1.4 HKL-VITS model: make the hybrid real → `research/hkl/`
Build on `finetune-hf-vits`. It provides the discriminator, MAS and the VITS losses (mel L1, KL, duration, adversarial, feature-matching). **The MMS backbone is trained (not frozen)** in S1/S2.

- [ ] **P1.4a** Convert the MMS-kan discriminator once: `python convert_original_discriminator_checkpoint.py --language_code kan --pytorch_dump_folder_path <dir>`. This is the start checkpoint for all fine-tuned systems. If option A: add the speaker embedding table here (record how it is initialised).
- [ ] **P1.4b** **HKL adapter injection** (architecture spec):
  ```
  x_ids  = MMS tokenizer(normalized_text)           # same ids MMS uses (incl. interleaved blanks)
  p_ids  = PhonemeTokenizer(G2P(normalized_text))   # independent length
  h      = MMS text-encoder Transformer output   [B, T, 192]   (after the encoder layers, before the prior projection)
  g      = GraphemeTransformer(x_ids)      [B, T, 256]   (2 layers, 4 heads, key-padding mask)
  p      = PhonemeBiLSTM(p_ids)            [B, P, 256]   (packed sequences / mask)
  f      = LayerNorm(g + CrossAttn(q=g, k=p, v=p, key_padding_mask=~p_mask))   [B, T, 256]
           # no length interpolation of p (the notebook's F.interpolate is unnecessary with cross-attention)
  h'     = h + α · W_adapt(f) ⊙ x_mask     W_adapt: 256→192 (default init), α learnable scalar init 0 (ReZero)
  h' → prior projection (m_p, logs_p); duration predictor reads h' (detached, per §0.4)
  ```
  - Subclass/patch the finetune-hf-vits text encoder (not a forward hook on `embed_tokens`, see §0.4). Record the module names in CLAUDE.md.
  - α = 0 ⇒ step 0 is exactly MMS, so any change comes from training (tested in `tests/test_hkl_model.py`).
  - Log `α` and `‖α·W_adapt(f)‖/‖h‖` every N steps. This is the evidence that the branch is used.
- [ ] **P1.4c** **Prosody auxiliary head** (optional; keep or drop after the pilot):
  - Small BiLSTM on `h'` predicting per-token log-duration (target: MAS durations from the training forward), mean log-F0 and energy (pyworld/librosa on target audio, averaged over aligned frames).
  - Loss weight 0.1. This is the only path by which HKL gets a direct timing signal (§0.4).
  - If unstable, drop it and **don't claim a prosody predictor**.
- [ ] **P1.4d** Collator / training-script patch:
  - The dataset yields `input_ids`, `phoneme_ids` (+ masks) and `speaker_id`.
  - Minimal, documented diff in `research/hkl/README.md`.
  - Port the notebook's first-step gradient check as an assertion.
- [ ] **P1.4e** Inference + app:
  - `research/hkl/synthesize.py --ckpt --manifest --out_dir --seed`, with fixed per-utterance seeds and logged noise scales.
  - Wire `app/services/hkl_vits_inference.py` to the new model.
  - Retire `app/pipelines/training.py` and the old `HKLTrainerModel`.
  - Mark both notebooks as "superseded" in their first cell.
- [ ] **P1.4f** Sanity tests (local, CPU OK):
  - Forward shapes.
  - **α = 0 ⇒ output identical to plain MMS** (same seed; within 1e-5).
  - Gradients reach HKL params from the mel/KL losses.
  - Parameter counts → `results/param_counts.json`.

### P1.5 Systems and run matrix
All fine-tuned systems use the same data, steps, LR schedule and batch size, and start from the same converted checkpoint. Only the seed and the component switches vary.

| ID | System | Train? | Seeds | Purpose |
|---|---|---|---|---|
| **S0** | MMS-kan zero-shot, raw text | no | – | Off-the-shelf baseline |
| **S0n** | MMS-kan zero-shot + HKL normalizer | no | – | Normalizer effect without training |
| **S1** | MMS fine-tuned (plain, normalized text) | yes | 3 | Strong baseline |
| **S2** | **HKL-VITS full** (graph + phon + fusion [+ prosody aux]) | yes | 3 | Proposed system |
| A1 | S2 without phoneme branch (grapheme Transformer only) | yes | 1–3 | Is G2P information useful? |
| A2 | S2 without prosody aux loss (skip if P1.4c dropped) | yes | 1–3 | Prosody head contribution |
| A3 | S2 with fusion = concat+linear instead of cross-attention | yes | 1 | Fusion design |
| A4 | S1 with matched extra trainable params (capacity control) | yes | 1 | Gain from features vs from params |
| A5 | S2 evaluated with normalizer OFF at inference (targeted set) | no | – | Front-end contribution |
| A6 | *(optional, lowest priority)* frozen MMS + HKL at embedding, STFT loss (the 20261111 notebook method, run on GPU with our split) | yes | 1 | Shows the author's approach fairly; frozen vs full fine-tuning |

Run naming: `{system}_s{seed}_{yyyymmdd}` (e.g. `S2_s1_20261124`). Each run saves: config JSON, git commit hash, pip freeze, training log (CSV), best-val + last checkpoint, 10 val samples, α trace.
**Checkpoint selection rule (fixed in advance):** lowest validation mel-loss, **never** test-set metrics.

- [ ] **P1.5a** `research/configs/*.json`: one config per system, generated from `base.json` by `make_configs.py` (prevents silent drift).

### P1.6 Targeted Kannada test set
- [ ] **P1.6a** `research/gold/targeted_testset.tsv`: 150–200 sentences **not** in OpenSLR.
  - Coverage: numbers, decimals/fractions, currency, dates, times, phone numbers, acronyms, conjuncts, geminates, long vowels, anusvara contexts, rare letters (ಋ ಝ ಓ ಔ ಛ ಢ), code-mixed English.
  - Columns: `id, category, raw_text, expected_normalized_text`.
  - A native speaker checks every row.

### P1.7 Evaluation code → `research/eval/`
Replaces `testing/quality_tts_eval.py` for paper metrics (keep the old file for history; never use its numbers).
- [ ] **P1.7a** `synth_all.py`: synthesize the test split + targeted set for each system/seed → `outputs/{run}/{set}/{id}.wav` (16 kHz), with a fixed seed per utterance and a latency log.
- [ ] **P1.7b** `asr_cer.py`: CER/WER with Kannada ASR.
  - Primary: `facebook/mms-1b-all` (`kan` adapter).
  - Secondary: AI4Bharat IndicConformer-kn or the guide's Whisper-small Kannada model, if obtainable.
  - Scoring text: NFC, strip punctuation, collapse spaces.
  - **Also score the ground-truth test recordings** (= ASR floor).
  - Targeted set: score against `expected_normalized_text`.
- [ ] **P1.7c** `ref_metrics.py` (implemented): MCD with DTW, 16 kHz, 24-dim mel-cepstrum (pyworld + pysptk), excluding c0, in dB; expected ~4–10 dB.
  - Only for systems trained on the dataset speakers, synthesized with the **same speaker id** as the reference.
  - S0/S0n (different voice) are excluded.
- [ ] **P1.7d** `ref_metrics.py` (same script): log-F0 RMSE (cents), V/UV error after DTW, speaking-rate ratio vs reference.
- [ ] **P1.7e** `rtf.py`: real-time factor on Kaggle T4 and local CPU (warm-up, 50 utts, median).
- [ ] **P1.7f** `frontend_eval.py`: normalizer exact-match / CER vs the gold set; G2P phoneme error rate vs the gold set; old (app) vs new front-end.
- [ ] **P1.7g** `stats.py`: per-utterance results → bootstrap 95% CI (10k); paired Wilcoxon S2 vs S1 and vs each ablation; Holm correction; mean ± sd across seeds.
- [ ] **P1.7h** `make_tables.py` / `make_figures.py`: every table (CSV + LaTeX) and figure is **generated from result files**.
- [ ] **P1.7i** Metric self-tests:
  - MCD(GT, GT) = 0.
  - MCD(GT, GT + slight noise) small.
  - GT ASR CER plausible (< 10–15%).
  - F0 RMSE(GT, GT) = 0.

### P1.8 Listening test preparation (run in Phase 2)
- [ ] **P1.8a** Tool: webMUSHRA, Google Forms with audio, or a small static page. Must support randomized order and blind labels.
- [ ] **P1.8b** Design:
  - **MOS** (1–5, naturalness) for GT, S0, S1, S2 (selected seed), ≥ 20 test sentences per system.
  - Latin square; 2 attention checks.
  - **CMOS** S2 vs S1 (−3…+3) on ~15 pairs.
  - Consent page + demographics (native/L2, age band, headphones).
  - The listener exclusion rule is written down **before** data collection.

### P1.9 Kaggle runs
- [ ] **P1.9a** **Pilot S1** (~1–2 h): measure step time, VRAM, convergence; listen to samples. Fix total steps / batch / LR for all systems; record them in CLAUDE.md.
- [ ] **P1.9b** **Pilot S2:** α moves away from 0, losses stable, audio OK; decide keep/drop for P1.4c.
- [ ] **P1.9c** Full runs, most important first: S1 s1, S2 s1, S1 s2, S2 s2, S1 s3, S2 s3, A1, A4, A2, A3, A6, extra ablation seeds.
- [ ] **P1.9d** After each run: download log + best checkpoint; update the run registry in CLAUDE.md.

### Phase 1 exit criteria
- [ ] All P1.3 tests pass; zero `<unk>` phonemes over the dataset; front-end merged.
- [ ] P1.4f sanity tests pass; α = 0 ⇒ identical to MMS.
- [ ] Manifests + SHA-256 committed; `dataset_stats.json` reproduces §0.3.
- [ ] At least S1 × 3 and S2 × 3 trained to the fixed step count; ablations done or explicitly descoped (with the reason).
- [ ] Eval scripts run end-to-end on one system and pass the P1.7i self-tests.
- [ ] Transcript fixes, targeted set and gold sets checked by a native speaker.

---

## 4. PHASE 2: Verify results, correct errors, freeze final results
**Target window:** 2026-12-07 → 2026-12-20 (≈2 weeks; listener recruitment starts in Phase 1)

### P2.1 Integrity checks (before computing any headline number)
- [ ] **P2.1a** Leakage: no test `id` **or sentence text** in train/val (hash check script, output saved).
- [ ] **P2.1b** Sample rates: every eval wav is 16 kHz mono; references are the *resampled* 16 kHz files.
- [ ] **P2.1c** Hybrid really used:
  - α ≠ 0 at the end of training.
  - Zeroing α at inference changes the output (CER/MCD delta measured).
  - A1 vs S2 outputs differ.
- [ ] **P2.1d** Reproducibility:
  - Re-run one short training from the committed config; the loss curve should match within noise.
  - Re-synthesize 10 utts; they should be identical (fixed seeds).
- [ ] **P2.1e** Listen: 20 random samples per system by a native speaker; failures logged in `results/listening_notes.md`.
- [ ] **P2.1f** Parameter counts and RTF measured from code (`results/param_counts.json`, `results/rtf.json`). These replace the report's 2,680,516 / 7,300,295 / 38,972,212 and the notebook's 7,369,153.

### P2.2 Objective evaluation (all systems, all seeds)
- [ ] Test split: CER/WER (both ASRs), MCD-DTW, log-F0 RMSE, V/UV error, speaking-rate ratio. Optional: unseen-speaker CER.
- [ ] Targeted set: CER per category, with and without normalizer (A5, S0 vs S0n).
- [ ] Front-end: normalizer accuracy and G2P PER, old vs fixed.
- [ ] Statistics: CIs, Wilcoxon + Holm, seed mean ± sd (P1.7g).

### P2.3 Listening test
- [ ] MOS + CMOS with 15–20 native listeners; apply the pre-registered exclusion rule; report N kept/removed.
- [ ] MOS with 95% CI per system; CMOS with CI and Wilcoxon / sign test.

### P2.4 Error analysis
- [ ] Top-20 worst-CER utterances per system, categorized as normalizer error, G2P error, model mispronunciation or ASR error.
- [ ] Qualitative examples for the paper: input → normalized → phonemes → audio link.

### P2.5 Error-correction loop
For each problem: log it in CLAUDE.md (§ Issues), fix the code, **re-run only the affected stage**, and regenerate tables from scratch. A model change means retraining every system that shares it, so comparisons stay fair (§8).

### P2.6 Decision gate: what does the paper claim?
| Outcome | Paper framing |
|---|---|
| S2 significantly better than S1 on CER and/or MOS/CMOS | Full HKL-VITS paper (claims C1–C3) |
| S2 ≈ S1, but front-end + fine-tuning clearly beat S0 | Fallback: "Kannada front-end + MMS fine-tuning" paper; HKL adapter reported as a null result |
| Nothing beats S0 | Stop; diagnose before writing (talk to the guide) |

Record the decision and its evidence in CLAUDE.md § Decisions.

### P2.7 Freeze
- [ ] `results/final/` contains:
  - per-utterance CSVs and aggregated JSON,
  - generated tables/figures,
  - anonymized MOS responses,
  - `RESULTS.md` (generated) = **the single source of truth for every number in the paper**.
- [ ] Tag `v1.0-paper-results`; note the commit hash in CLAUDE.md.
- [ ] Upload final checkpoints (HF Hub, **CC BY-NC 4.0**, inherited from MMS; dataset credit **CC BY-SA 4.0**). Pick 10–20 demo samples per system.

### Phase 2 exit criteria
- [ ] All P2.1 checks pass and their outputs are saved.
- [ ] `RESULTS.md` generated; every table/figure regenerates with one command.
- [ ] Gate decision recorded and agreed with the guide.

---

## 5. PHASE 3: Write the research paper
**Target window:** 2026-12-14 → 2027-01-10 (overlaps the end of Phase 2; drafting uses frozen results only)

### P3.1 Setup
- [ ] Confirm the venue template (JAIT style per `template.pdf`, or the chosen venue's LaTeX/Word template), page limit and reference style (`template.pdf` uses numbered IEEE-like refs with DOIs).
- [ ] Create `paper/` (LaTeX recommended) with `figures/` and `tables/` copied **from `results/final/` by script**.

### P3.2 Outline (adapt numbering to the venue)
1. **Abstract** (~200 words): problem, method, data (**4.17 h, 36 male speakers**, OpenSLR-79), key measured numbers with CIs.
2. **Introduction:** Kannada TTS challenges (script, conjuncts, gemination, numerals, code-mixed acronyms), low-resource setting, contributions list (matching the P2.6 decision).
3. **Related work:**
   - VITS, Glow-TTS/MAS, HiFi-GAN.
   - MMS.
   - Indic TTS (IndicTTS, AI4Bharat).
   - Kannada TTS specifically.
   - Text normalization/G2P for Indic scripts.
   - Adapter/conditioning methods for pretrained TTS.
4. **Method:**
   - Front-end (normalizer rules, transcript-cleaning policy, G2P rules + phone set).
   - HKL adapter (diagram + equations from §P1.4b).
   - Training objective (VITS losses [+ prosody aux]).
   - Inference settings (seed, noise scales).
5. **Experimental setup:**
   - Dataset and split (from `dataset_stats.json`; text-grouped, speaker-stratified).
   - Systems S0–S2 + ablations.
   - Hyperparameters, hardware, seeds, checkpoint selection rule.
   - Metrics + ASR models.
   - Listening-test protocol.
6. **Results** (all generated from `results/final/`):
   - Tables: objective metrics with CI; MOS/CMOS; targeted-set CER by category; ablations; front-end accuracy.
   - Figures: architecture; per-category CER; example spectrograms/F0.
7. **Discussion & error analysis:** what helped and what didn't, failure categories, ASR-metric caveats.
8. **Limitations:**
   - Male speakers only (36, 1–146 utts each).
   - 4.17 h of data.
   - ASR bias (MMS-ASR and MMS-TTS share data lineage).
   - Non-commercial base-model licence.
   - Size of the listener pool.
9. **Conclusion & future work.**
10. **Ethics/consent statement, data & code availability.**

### P3.3 References
- [ ] Build `paper/refs.bib` from scratch. Verify **every** entry via DOI/arXiv/publisher page (fixes F10). Don't copy the thesis list.
- [ ] Core references (verify the details of each):
  - Kim et al. 2021 (VITS, ICML).
  - Kim et al. 2020 (Glow-TTS).
  - Kong et al. 2020 (HiFi-GAN).
  - Pratap et al. (MMS: *Scaling Speech Technology to 1,000+ Languages*).
  - He et al. 2020 LREC (OpenSLR crowdsourced Indic TTS corpora incl. Kannada; dataset licence CC BY-SA 4.0).
  - AI4Bharat Indic TTS (Kumar et al., ICASSP 2023).
  - Kubichek 1993 (MCD).
  - Vaswani et al. 2017.
  - Hochreiter & Schmidhuber 1997.
  - finetune-hf-vits (software citation).
  - The guide's JAIT 2026 Kannada ASR paper, if its model is used.

### P3.4 Writing rules
- Fresh text (no copy-paste from `report.docx`, `docs/report/*` or notebooks). Run the institution's similarity checker before submission.
- Every number has a pointer to `results/final/RESULTS.md` (`paper/claims_trace.md`: claim → file → value).
- Kannada text in tables is Unicode (fixes F11); embed Noto Sans Kannada in the PDF.
- Claims checklist before submission:
  - no emotion, no SOTA, no unmeasured speed claims, no prosody claims unless P1.4c is kept and evaluated;
  - dataset numbers = `dataset_stats.json`;
  - param counts = `param_counts.json`.

### P3.5 Release & submission
- [ ] Demo page with audio samples (GT/S0/S1/S2), code release (branch/fork), model card (licences, data, limitations).
- [ ] Guide review round(s) → revise → final proofread → submit. Record the submission date and ID in CLAUDE.md.

### Phase 3 exit criteria
- [ ] Draft approved by the guide; claims_trace complete; references verified; similarity check passed; submitted.

---

## 6. Timeline (estimates; revise after the Kaggle pilot)

| Week | Dates | Phase | Main work |
|---|---|---|---|
| 1 | Nov 12–18 | P1 | P1.0 decisions; repo hygiene (move dataset, gitignore); env; finetune-hf-vits clone + checks; data prep + transcript-cleaning list; split + manifests; port notebook front-end + start bug fixes/tests; contact annotators |
| 2 | Nov 19–25 | P1 | Front-end done + tests; HKL adapter in finetune-hf-vits; sanity tests; discriminator conversion; Kaggle dataset upload; pilots S1/S2 |
| 3 | Nov 26–Dec 2 | P1 | Full runs S1/S2 × 3 seeds; eval code + self-tests; targeted + gold sets annotated; recruit listeners |
| 4 | Dec 3–9 | P1→P2 | Ablations (A1, A4, A2, A3, A6); integrity checks; objective eval starts |
| 5 | Dec 10–16 | P2 | Objective eval + stats; listening test; error analysis; paper outline + method section |
| 6 | Dec 17–23 | P2→P3 | Fix-and-rerun loop; gate decision; freeze; draft results/discussion |
| 7 | Dec 24–31 | P3 | Full draft; references; guide review (holiday availability: confirm) |
| 8 | Jan 1–10 | P3 | Revisions, demo/code release, submission (buffer) |

---

## 7. Deliverables checklist (by the end of the project)
- `research/` code (data, hkl, eval, configs), `tests/`, pinned requirements
- `manifests/` + `SHA256SUMS`, `research/data/transcript_fixes.tsv`
- `results/final/` + generated `RESULTS.md`
- Trained checkpoints (HF Hub) + demo samples
- Listening-test materials + anonymized responses
- `paper/` source, PDF, `claims_trace.md`, `refs.bib`

## 8. Risks and mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| HKL adapter gives no gain over S1 | Main claim weakens | Phase 2 gate → fallback framing; A4 capacity control makes a null result interpretable |
| Kaggle quota / session limits | +1–2 weeks | Run priority order (P1.9c); checkpoint resume; college GPU if granted |
| Discriminator conversion for `kan` fails | Can't fine-tune adversarially | Debug against the original MMS checkpoint; fallback: generator-only (mel + KL + duration), reported as such |
| finetune-hf-vits needs a different `transformers` version than 4.57.1 | Env breakage | Pin what it needs (P1.1a/b); keep all HKL code against that version |
| Adding speaker embeddings to 1-speaker MMS-kan is unsupported/unstable | Can't use all 36 speakers | Option B in P1.2e (02894 or top-3) |
| Transcript cleaning not done (digits/acronyms) | Label noise in ~80 train utts; normalizer bias | P1.2f before export; those utts stay out of val/test |
| ASR bias (MMS-ASR and MMS-TTS share lineage) | CER may favour MMS-like audio | Second ASR; report the GT ASR floor; rely on MOS too |
| Few listeners | Wide CIs | Recruit early (week 3); CMOS needs fewer listeners |
| Native annotator unavailable | No gold sets / transcript fixes | Line up 2 people in week 1 |
| Python 3.13 locally vs 3.10/3.11 on Kaggle | Dependency breakage | Pin versions; test the Kaggle first cell early |
| Author keeps pushing to "write from the notebook" | Team conflict, delays | Share CLAUDE.md Issues I1–I3 + this plan; offer A6 so the notebook method is evaluated fairly; guide decides (P1.0a) |
| 840 MB zip committed by accident | Bloated/unpushable repo | P1.0e moves it under an ignored folder |

## 9. Appendix: directory layout (inside `hkl-vits-kannada-tts/`)
```
dataset/
  raw/         kn_in_male.zip, line_index_male.tsv      (git-ignored)
  openslr79_16k/  wavs/, metadata                     (git-ignored)
research/
  data/        prepare_openslr79.py, list_special_utts.py, transcript_fixes.tsv,
               make_split.py, dataset_stats.py, export_hf.py
  hkl/         modeling_hkl.py (adapter + encoders), patch notes, synthesize.py, README.md
  configs/     base.json, make_configs.py, S1.json, S2.json, A1..A6.json
  eval/        systems.json, synth_all.py, asr_cer.py, ref_metrics.py, features.py, rtf.py, legacy_frontend.py,
               frontend_eval.py, stats.py, make_tables.py, make_figures.py, run_eval.py
  gold/        normalizer_gold.tsv, g2p_gold.tsv, targeted_testset.tsv
scripts/       setup_gpu_machine.sh/.ps1, train.sh
kannada_frontend/  normalizer.py, numbers.py, g2p.py, phonemes.py (shared by app, training, eval)
legacy/        retired fake trainer + old loader (see legacy/README.md)
  mos/         listening-test page/config, consent text
manifests/     train.csv, val.csv, test.csv, SHA256SUMS
tests/         test_normalizer.py, test_g2p.py, test_hkl_model.py
third_party/   finetune-hf-vits (pinned commit)
results/       runs/<run_id>/..., final/
paper/         main.tex, refs.bib, figures/, tables/, claims_trace.md
```
