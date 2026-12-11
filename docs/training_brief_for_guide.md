# HKL-VITS for Kannada TTS: data, model and expected outputs

**Pre-training brief for the project guide.** Prepared 11 December 2026, before the full training runs.
Branch `research-v2`, commit `f2fdbf6`.

This brief describes what will be trained and what it will produce. **It contains no results.** Every number
below is a property of the data or of the model, measured from the files and code. No quality or accuracy
figure exists yet; those come only from the Phase 2 evaluation, after training.

**In one paragraph:** we fine-tune Meta's pretrained Kannada VITS model (`facebook/mms-tts-kan`) on the
OpenSLR-79 Kannada male corpus. Version S1 is fine-tuned as it is. Version S2 (HKL-VITS) adds a small
Kannada linguistic branch: a grapheme Transformer, a phoneme BiLSTM and attention fusion. This branch feeds
into the model's text encoder through a gate that starts at zero. Both versions train three times each (3
random seeds) on identical data and settings, plus four single-run ablations. They are then compared with
zero-shot MMS on a held-out test set using speech-recognition error rate, spectral distance and a listening
test.

---

## 1. Data and preprocessing

### 1.1 Corpus

| Property | Value |
|---|---|
| Corpus | OpenSLR SLR79, `kn_in_male` (He et al., LREC 2020), licence CC BY-SA 4.0 |
| Utterances | 2,214 (all present in both audio and transcript files) |
| Speakers | 36 male speakers, 1 to 146 utterances each |
| Total audio | 4.17 h, 48 kHz, 16-bit, mono |
| Utterance length | mean 6.8 s, median 6.2 s, range 1.3 to 26.8 s |
| Sentences | 2,023 unique; 134 sentences are read by more than one speaker (325 utterances) |
| Text | Unicode Kannada, 56 characters per utterance on average |

The prototype report described the data as 16,950 samples from one speaker. The measured corpus is the 2,214
utterances from 36 speakers above.

### 1.2 Audio preprocessing (`research/data/prepare_openslr79.py`)

| Step | Setting |
|---|---|
| File check | SHA-256 of the original zip and transcript file verified before anything runs |
| Resampling | 48 kHz → 16 kHz (the base model's rate), soxr very-high-quality |
| Silence trimming | leading/trailing silence below −45 dB (relative to peak) removed, 50 ms kept on each side |
| Loudness | normalised to −20 dBFS RMS, peak limited to 0.99 |
| Result | 4.17 h → **3.27 h** after trimming; no file needed the fallback; checked on 60 files that >99.99 % of signal energy was kept |

### 1.3 Text preprocessing (`kannada_frontend/`)

One shared front end is used for training, evaluation and the web demo.

**Normaliser.** Turns raw text into the form a person reads aloud:

- digits (ASCII and Kannada ೦–೯), currency, decimals, fractions, percentages, dates and times
- phone numbers, read digit by digit
- ranges, ordinals and case suffixes attached to numbers (`1906ರಲ್ಲಿ` → ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ)
- acronyms (`GPS` → ಜಿ ಪಿ ಎಸ್), a 50-word English loanword list, abbreviations
- punctuation and Unicode NFC

The number-to-words engine is our own. The library used in the prototype (`indic_numtowords`) gave wrong
output for 50 of the 120 values we checked; for example, 250 came out as ಇನ್ನೂ.

**G2P.** Rule-based, producing IPA-like phones, one token per phone:

- virama, gemination and conjuncts
- all independent vowels and vowel signs
- ಳ, ಞ, ಙ, ಋ and the rarer letters
- anusvara assimilated to the following consonant (ಸಂಖ್ಯೆ → s a ŋ kʰ j e)
- visarga and nukta forms

The phoneme inventory (56 tokens) is generated from the G2P tables, so no Kannada character maps to "unknown".

The front end has 166 unit tests.

**Transcripts that needed manual fixing.** 74 of the 2,214 transcripts contained text that is not spoken as
written: digits, English letters, OpenSLR `_letter-en` tags, or `/`. Their spoken forms were drafted by the
normaliser and **confirmed by the project guide**. These 74 are used for training only, never for evaluation.

### 1.4 Train / validation / test split (`research/data/make_split.py`, seed 1234, fixed)

| Split | Utterances | Speakers | Hours (after trimming) |
|---|---|---|---|
| Train | 1,886 | 36 | 2.74 |
| Validation | 109 | 32 | 0.17 |
| Test | 219 | 33 | 0.36 |

Split rules:

- **Grouped by sentence:** a sentence never appears in two splits. All 325 utterances of repeated sentences go to train.
- **Stratified by speaker:** every speaker with at least 10 utterances contributes about 10 % to test and 5 % to validation.
  The 3 speakers with fewer than 10 utterances, and the 74 hand-fixed transcripts, are train-only.
- **Checked:** zero overlap of IDs or sentences between splits (`results/data_check.json`).
  The split is committed with SHA-256 hashes, and the scripts refuse to change validation or test.
- **Training filter:** clips over 20 s are skipped in training (2 clips).

The test split is used **only once, at the end**. Model selection uses the validation split only.

---

## 2. Model

### 2.1 Base model: `facebook/mms-tts-kan` (VITS)

VITS (Kim et al., ICML 2021) is an end-to-end TTS model: text in, waveform out, with no separate vocoder
stage. Meta released a single-speaker Kannada VITS checkpoint as part of MMS (Pratap et al., 2023). It is
licensed **CC BY-NC 4.0** (non-commercial), and our fine-tuned models inherit that licence.

| Component | Configuration |
|---|---|
| Input | Kannada characters (vocabulary of 75 symbols, blank token between characters) |
| Text encoder | 6-layer Transformer with relative positions, hidden 192, 2 heads, FFN 768 |
| Duration | stochastic duration predictor; monotonic alignment search during training |
| Latent / flow | posterior encoder (16 WaveNet layers) on the linear spectrogram, 4 coupling flows |
| Decoder | HiFi-GAN generator, upsampling ×8, ×8, ×2, ×2 (hop 256) → 16 kHz waveform |
| Discriminator | multi-period + multi-scale (used only in training), 46.7 M parameters |
| Generator size | 36.29 M parameters as released |

**Multi-speaker adaptation.** We use all 36 speakers. A learned speaker embedding (36 × 256) and
speaker-conditioning layers are added to the flow, decoder and duration predictor. This raises the
generator to 39.65 M parameters. At test time each sentence is synthesised with the voice of the
speaker who recorded the reference.

### 2.2 The proposed addition: HKL branch (system S2)

```
text ──► normaliser ──┬──► MMS character ids ──► MMS text encoder ──► h  [T × 192]
                      │            │                                    │
                      │            └──► Grapheme Transformer ──► g      │
                      │                 (2 layers, 4 heads, 256)    │   │
                      └──► G2P phones ──► Phoneme BiLSTM ──► p ─────┤   │
                                          (2 layers, 256)           ▼   │
                                          cross-attention fusion: f = LayerNorm(g + Attn(g, p, p))
                                                                    │   │
                                          h' = h + α · W(f)   ◄─────┘───┘
                                                 │
                         h' ──► prior (mean, variance) and duration predictor ──► flow ──► HiFi-GAN ──► audio
```

- **Where it goes in:** after the MMS text-encoder Transformer, before the projection that produces the
  prior distribution. Every downstream part of VITS is unchanged.
- **The gate α** is a single learnable scalar that **starts at 0**. At step 0, S2 is therefore exactly the
  same model as plain MMS; we verified this in tests (identical audio with the same random seed). Any
  difference between S2 and S1 can only come from training. α is logged every few steps, and its final
  value is evidence of whether the branch is actually used.
- **Size:** the HKL branch adds 2.72 M parameters (about 7 % of the generator).
- **Optional prosody head:** a small BiLSTM predicting per-phone duration, pitch and energy from h'. It is
  implemented but off by default. Whether it is used is decided after the pilot run; if not used, the
  paper will make no prosody claim.

### 2.3 Training objective and settings

Standard VITS fine-tuning (using the `finetune-hf-vits` recipe, commit 6f3f51f), with the same objective for every system:

| Term | Weight |
|---|---|
| Mel-spectrogram L1 | 35 |
| KL divergence (prior vs. posterior) | 1.5 |
| Duration (stochastic predictor) | 1 |
| Adversarial (generator) | 1 |
| Feature matching | 1 |
| Discriminator loss | 3 |

| Setting | Value (provisional until the pilot) |
|---|---|
| Optimiser | AdamW, β = (0.8, 0.99); learning rate 2e-5 (HKL branch 1e-4); exponential decay per epoch |
| Batch | 16 utterances, mixed precision (fp16) |
| Length | 6,000 steps ≈ 51 epochs |
| Starting point | the released MMS-kan generator + its original discriminator, converted once |
| Validation | every 250 steps on the validation split |
| **Checkpoint selection** | **lowest validation mel loss on full utterances**, fixed before training; never the test set |

### 2.4 Systems to be trained and compared

| ID | System | Training runs | Purpose |
|---|---|---|---|
| S0 | MMS-kan as released, raw text | none | off-the-shelf baseline |
| S0n | MMS-kan as released + our normaliser | none | effect of the front end alone |
| **S1** | MMS fine-tuned (no HKL branch) | 3 seeds | strong baseline |
| **S2** | **HKL-VITS** (MMS + HKL branch) | 3 seeds | proposed system |
| A1 | S2 without the phoneme branch | 1 | does G2P information help? |
| A3 | S2 with simple concatenation instead of cross-attention | 1 | does the fusion design matter? |
| A4 | S2's branch fed with MMS's own states instead of new linguistic input (2.47 M vs. S2's 2.72 M parameters) | 1 | gain from information vs. from extra parameters |
| A6 | frozen MMS + branch at the input embedding (the prototype notebook's design) | 1 | prototype design, trained properly, for a fair comparison |
| A5 | S2 with the normaliser switched off at test time | none | front-end contribution |

That is 10 training runs, plus 2 short pilot runs before them. Every trained system uses the same data,
steps, batch size, schedule and starting checkpoint; only the seed and the component switches differ.

---

## 3. Expected outputs

### 3.1 Before the full runs: pilot (2 short runs of S1 and S2, 800 steps each)

The pilot output is used **only** to fix the settings above and is then discarded. It will tell us:

- time per step and per run, and peak GPU memory;
- whether the losses are stable, and whether α moves away from 0;
- whether the audio samples sound like speech.

From this we fix the final step count, batch size and learning rate, and decide on the prosody head.

### 3.2 From every training run (`results/runs/<run_id>/`)

- `best/`: the checkpoint with the lowest validation mel loss (the one evaluated), plus `last/`
- `train_log.csv` and `val_log.csv`: all losses, and α over training
- 10 synthesised validation sentences, for listening
- `run_info.json`: exact code version, software versions, parameter counts, GPU, run time
- the training config used (generated from one base file, so runs cannot silently differ)

### 3.3 Phase 2 evaluation (after all runs)

| Measure | What it shows | How |
|---|---|---|
| **CER / WER** | intelligibility | Kannada ASR (`facebook/mms-1b-all`) transcribes the synthetic speech; compared with the input text. The real recordings are scored too, as the floor. A second ASR model (e.g. your Kannada Whisper model, if available) checks for ASR bias. |
| **MCD** (dB) | spectral distance to the real recording | mel-cepstral distortion with time alignment (DTW), same speaker |
| **F0 RMSE, V/UV error, speaking-rate ratio** | pitch and timing vs. the real recording | WORLD analysis + DTW |
| **Targeted test set CER** | Kannada-specific cases | ~156 new sentences: numbers, dates, currency, acronyms, conjuncts, geminates, long vowels, anusvara, rare letters (being checked by a native speaker) |
| **Front-end accuracy** | old vs. new normaliser and G2P | against native-speaker gold lists (147 normaliser + 300 G2P items) |
| **MOS and CMOS** | naturalness | blind listening test, 15–20 native listeners, GT / S0 / S1 / S2, attention checks with a pre-registered exclusion rule |
| **Real-time factor, parameters** | cost | measured from the code |

Statistics:

- 95 % bootstrap confidence intervals, and mean ± sd over the 3 seeds;
- paired Wilcoxon tests (S2 vs S1, and vs each ablation) with Holm correction;
- MOS confidence intervals clustered by listener and sentence.

All tables and figures are generated by scripts from these result files; none is typed by hand.

### 3.4 What the paper can then claim (decided after Phase 2, not before)

| If the results show | The paper reports |
|---|---|
| S2 significantly better than S1 on CER and/or MOS | the full HKL-VITS contribution, with ablations explaining why |
| S2 ≈ S1, but our front end + fine-tuning clearly beat MMS | a Kannada front-end + fine-tuning paper, with the HKL branch reported honestly as a null result |
| nothing beats MMS | we stop and diagnose before writing |

No emotion, "state-of-the-art" or "real-time" claim will be made unless it is measured.

---

## 4. Points for the guide's review

1. **Speaker setup:** we fine-tune on all 36 speakers with a speaker embedding, rather than on one speaker
   (the largest has only 17 minutes). Agreed?
2. **Evaluation set:** the 219-utterance test split stays locked until the final evaluation. Agreed?
3. **Second ASR model:** could your fine-tuned Kannada Whisper-small model be used as the second ASR for CER?
4. **Native-speaker checks still needed:** the targeted test set (156 sentences) and the gold lists
   (447 items), before the Phase 2 evaluation.
5. **Listening test:** approval for the protocol in `research/mos/PROTOCOL.md` (consent, 15–20 listeners).
