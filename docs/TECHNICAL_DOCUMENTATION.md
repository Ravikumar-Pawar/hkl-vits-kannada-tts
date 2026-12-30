# HKL-VITS: Technical Documentation

**Hybrid Kannada Linguistic VITS**

How the Kannada text-to-speech research system in this repository is designed, implemented, trained and evaluated.

| | |
|---|---|
| Subject | Adding explicit Kannada spelling-to-sound knowledge to a pretrained VITS model |
| Base model | `facebook/mms-tts-kan` (MMS, VITS architecture) |
| Corpus | OpenSLR-79 Kannada, male speakers |
| Front-end version | 2.0.1 |
| Last updated | 2026-12-30 |

**Status.** The implementation is complete. Short test runs (up to 50 steps) have been done on a Tesla T4 to check the
pipeline. **No full training has been done, so this document reports no research results.**

This document explains *how it is implemented and why*. If the topic is new to you, start with [Concepts](CONCEPTS.md). The full mathematics, the efficiency
and a comparison with other Kannada models are in [HKL-VITS explained](MODEL_EXPLAINED.md). To install and run it, see the [README](../README.md). For repository rules and open
tasks, see the [contributor guide](CONTRIBUTING.md).

## Contents

1. [Research question](#1-research-question)
2. [System overview](#2-system-overview)
3. [Kannada front-end](#3-kannada-front-end)
4. [Model](#4-model)
5. [Data](#5-data)
6. [Training](#6-training)
7. [Synthesis](#7-synthesis)
8. [Evaluation](#8-evaluation)
9. [Reproducibility and verification](#9-reproducibility-and-verification)
10. [Limitations](#10-limitations)
11. [Code map](#11-code-map)
12. [References](#12-references)

## 1. Research question

Kannada spelling is close to its pronunciation, but not identical to it. For example, the anusvara `ಂ` is a different nasal
depending on the next consonant. A model fine-tuned on a few hours of speech must infer such rules from examples. HKL-VITS supplies them directly.

Numbers and symbols do not show their sound at all. The normaliser writes them as words for S1 and S2 alike, so this is not part of the
difference between the two.

> **Does explicit Kannada linguistic knowledge improve a pretrained VITS model beyond ordinary fine-tuning, and when?**

**HKL-VITS is the complete model, and it is hybrid**: written Kannada rules, a new neural encoder and the pretrained MMS-VITS model work
together. The new part is the **Kannada linguistic encoder**, which reads the text both as letters and as sounds and adds what it learns to the MMS text encoder through a
gate that starts closed.

### 1.1 How the project developed

| Period | Stage |
|---|---|
| June 2026 | First implementation on the `main` branch: a web app around MMS, a normaliser, a G2P, and the first design of the Kannada linguistic encoder |
| July 2026 | CNN baseline and first evaluation scripts |
| November 2026 | Revised Colab notebook: frozen MMS with the linguistic features added at the embedding |
| December 2026 | Current implementation on the `ravi-changes` branch: rebuilt data, front-end, training and evaluation |

The name comes from the [initial report of 22 June 2026](https://github.com/Ravikumar-Pawar/hkl-vits-kannada-tts/blob/c36904a101d5afbbe77c4b489b14957ed1d0c1a9/docs/report/part1.md),
where HKL-VITS stands for *Hybrid Kannada Linguistic Enhanced VITS*. The current form is *Hybrid Kannada Linguistic VITS*.

The central idea has not changed since June: a **grapheme Transformer** and a **phoneme BiLSTM**, joined by **cross-attention** and
added to a pretrained MMS-VITS model. What changed is how it is connected, trained and measured:

| Part | First implementation | Current implementation |
|---|---|---|
| Output of the linguistic encoder | Computed, but not passed to the speech generator | Added to the text encoder through the gate α |
| Training input of the linguistic encoder | Random numbers | The real letters and phonemes |
| Training loss | Computed on the features only, without speech | The full VITS losses on recorded speech |
| MMS | Frozen | Fine-tuned (A6 tests the frozen version) |
| Speakers | One | 36, with speaker embeddings |
| Prosody | Separate predictor for pause, duration, pitch and energy | Optional training signal for duration, pitch and energy |
| Evaluation | No held-out test set | Fixed split, baseline, ablations, several seeds, statistics |

The first implementation therefore defined the architecture, but its audio came from the unchanged MMS model. Scores in the older reports
(such as MOS 4.45) **do not measure the HKL model and must not be cited**.

The question is split into comparisons that can each fail:

| Comparison | If the first system is better, then… |
|---|---|
| **S2 against S1** (main) | the HKL model improves on ordinary fine-tuning |
| S2 against A4 | the gain comes from linguistic knowledge, not from extra parameters |
| S2 against S2-alpha0 | the trained model really uses the linguistic encoder |
| S2 against A1 | the phoneme input matters |
| S2 against A3 | cross-attention is better than simple joining |

All systems are defined in [section 8.1](#81-systems).

## 2. System overview

![Kannada text is normalised, read by the MMS text encoder and the Kannada linguistic encoder, added together, and turned into speech by VITS](../assets/model.svg)

1. The **normaliser** rewrites numbers, dates and symbols as Kannada words.
2. The **MMS text encoder** turns the characters into hidden states.
3. The **G2P** (grapheme-to-phoneme rules) turns the same text into phonemes, and the **Kannada linguistic encoder** combines letters and phonemes.
4. The output of this encoder, scaled by the learned gate α, is **added** to the encoder states.
5. The remaining VITS parts predict durations and generate a 16 kHz waveform in the chosen speaker's voice.

Without the Kannada linguistic encoder, the system is exactly the baseline S1. Both share the same code, data, settings and clip order.

## 3. Kannada front-end

Code: [`src/kannada_frontend/`](../src/kannada_frontend/). It is rule-based and deterministic, and training, evaluation and the web demo all
use the same code. Its version is stored in every checkpoint, and synthesis warns if the versions differ.

### 3.1 Normaliser

The stages run in this order:

| Stage | What it does |
|---|---|
| 1. Unicode | NFC form, unified quotes and dashes, Kannada digits to ASCII, joiners (ZWJ/ZWNJ) removed |
| 2. Tags and splits | Removes corpus acronym tags; separates letters from digits |
| 3. Abbreviations | For example `ಡಾ.` → ಡಾಕ್ಟರ್ |
| 4. Numbers | Currency, dates, times, percentages, fractions, ranges, decimals, case suffixes |
| 5. Latin letters | Short or all-capital words are spelled with Kannada letter names |
| 6. Symbols and punctuation | Symbols become words; only `. , ? !` are kept |

Numbers are handled before punctuation, so the dot in `3.5` cannot be read as a full stop.

### 3.2 Grapheme-to-phoneme (G2P)

The G2P produces IPA-like phones, one token per phone.

| Rule | Example |
|---|---|
| A consonant carries the vowel `a` unless a vowel sign or virama follows | ಮರ → `m a r a` |
| The virama removes the vowel, which also gives conjuncts and double consonants | ಎಡಕ್ಕೆ → `e ɖ a k k e` |
| The anusvara becomes the nasal that matches the next consonant | ಬೆಂಗಳೂರು → `b e ŋ g a ɭ uː r u`, ಸಂಜೆ → `s a ɲ ɟ e` |
| The visarga becomes `h` | ದುಃಖ → `d u h kʰ a` |
| Nukta letters give `z` and `f` | ಜ಼ೂ → `z uː` |
| Spaces and punctuation become boundary and pause tokens | `\|`, `.`, `,` |

The vocabulary has **56 tokens**: 49 phones and 7 special tokens. It is generated from the G2P tables, so the two always match.

### 3.3 Examples

These are actual outputs of version 2.0.1.

| Input | Normalised | Phones |
|---|---|---|
| ಮನೆ 5 ಇದೆ | ಮನೆ ಐದು ಇದೆ | `m a n e \| ai d u \| i d e` |
| ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250. | ಈ ಪುಸ್ತಕದ ಬೆಲೆ ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ. | `iː \| p u s t a k a d a \| b e l e \| i n n uː r a \| ai ʋ a t t u \| r uː p aː j i .` |
| 1906ರಲ್ಲಿ | ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ | `s aː ʋ i r a d a \| o m b ai n uː r a \| aː r a r a l l i` |

The rules have unit tests, but a native speaker has not yet verified the gold sets that measure their accuracy
([section 10](#10-limitations)).

## 4. Model

Code: [`src/research/hkl/modeling_hkl.py`](../src/research/hkl/modeling_hkl.py). It extends the VITS training model of
[finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits), pinned at commit `6f3f51f`.

### 4.1 Base model

The MMS Kannada model is a single-speaker VITS model. The parts that matter here are:

- a 6-layer text encoder with hidden size 192, which predicts the mean and variance of the *prior* (what the speech should look like, given the text);
- a posterior encoder, which reads the recorded speech and is used only in training;
- a normalising flow, a stochastic duration predictor and a HiFi-GAN decoder with a hop of 256 samples (16 ms).

A new embedding table with 256 values per speaker, and its conditioning layers, are added for the 36 speakers. They start untrained in every
trained system, S1 included.

### 4.2 Kannada linguistic encoder

In the code and in result files, this part has the shorter names `HKLBranch` and `hkl_branch`.

![The word Bengaluru is read as letters and as sounds, matched by cross-attention, passed through an adapter and a gate, and added to the MMS result](../assets/linguistic_encoder.svg)

Notation: *T* = number of MMS character tokens, *P* = number of phonemes, *d* = 256.

| Part | Definition | Shape |
|---|---|---|
| MMS encoder | $h$ = Transformer output of the MMS text encoder | *T* × 192 |
| Grapheme encoder | $g$ = 2-layer Transformer over the MMS character tokens, 4 heads, own embedding | *T* × 256 |
| Phoneme encoder | $p$ = 2-layer bidirectional LSTM over the phonemes | *P* × 256 |
| Fusion | $f = \mathrm{LayerNorm}(g + \mathrm{CrossAttention}(q{=}g,\ k{=}p,\ v{=}p))$ | *T* × 256 |
| Gated addition | $h' = h + \alpha\, W f$ | *T* × 192 |

$W$ is a linear layer from 256 to 192, and $\alpha$ is one learned number. Then $h'$ replaces $h$ as the input of the prior projection and of
the duration predictor. Dropout is 0.1.

**Why cross-attention?** Letters and phonemes have different lengths and no fixed one-to-one mapping. Cross-attention lets every letter
find its own sounds, without a separate alignment step.

**Why does α start at 0?** At step 0 the model is then exactly MMS plus the new speaker layers, so an untrained encoder cannot damage the pretrained speech. $W$ has
a normal initialisation: if both were 0, neither would receive a gradient. With α = 0, α itself gets a gradient first, and the
encoder starts to learn as soon as α moves. This is the ReZero idea applied to an adapter.

**Why after the encoder?** VITS multiplies its embeddings by √192, so an addition at the embedding would be comparatively small. Adding
after the encoder also gives the new encoder a direct path to the prior. System A6 tests the other position, with a frozen MMS model.

### 4.3 What trains the linguistic encoder

This follows from the VITS training graph and matters when interpreting results:

| Loss | Does its gradient reach the linguistic encoder and the MMS text encoder? | Reason |
|---|---|---|
| **KL** | **Yes** | It compares the text-based prior with the recorded speech |
| Mel, feature matching, generator | No | In training, the decoder input comes from the recording, not from the text |
| Duration | No | VITS detaches the input of the duration predictor |

So **the KL loss is the only training signal of the Kannada linguistic encoder**. Two consequences:

- Mel loss alone cannot show whether the linguistic encoder helps, so checkpoint selection includes the KL loss ([section 6.4](#64-validation-and-checkpoint-selection)).
- The encoder affects durations only indirectly: the duration predictor learns to read $h'$, but does not shape it.

An optional **prosody head** gives the encoder a second, direct signal: it predicts duration, pitch and energy per token. It is off by
default, and the pilot will decide whether to use it.

### 4.4 Is the linguistic encoder used?

Two values are logged for every training record:

- `hkl/alpha`: the gate value;
- `hkl/delta_ratio` = ‖αWf‖ / ‖h‖: the size of the addition relative to the MMS states.

They show activity, not benefit. The benefit is measured by switching the encoder off in the trained model (S2-alpha0).

### 4.5 Model size

| System | Generator | Kannada linguistic encoder | Trainable, with discriminator |
|---|---|---|---|
| S1 | 39.65 M | – | 86.38 M |
| **S2** | **42.37 M** | **2.72 M** | **89.10 M** |
| A1 | 41.30 M | 1.65 M | 88.03 M |
| A3 | 42.24 M | 2.59 M | 88.97 M |
| A4 | 42.12 M | 2.47 M | 88.85 M |
| A6 | 42.37 M | 2.72 M | 49.45 M |

The linguistic encoder makes the generator about 7% larger. Source: [`results/param_counts.json`](../results/param_counts.json).

## 5. Data

Code: [`src/research/data/`](../src/research/data/).

### 5.1 Corpus and audio preparation

OpenSLR-79 `kn_in_male` has 2,214 recordings (4.17 h) of 36 male speakers at 48 kHz, licensed CC BY-SA 4.0. The downloaded files are checked
against fixed SHA-256 hashes. Each recording is then:

1. converted to mono and resampled to 16 kHz (soxr, very high quality);
2. trimmed of leading and trailing silence (45 dB below the peak, keeping 50 ms on each side);
3. levelled to −20 dBFS RMS, with peaks kept below 0.99;
4. saved as 16-bit PCM.

This leaves 3.27 h. For 74 training transcripts containing digits or Latin letters, the spoken form was written out and checked by a native speaker.

### 5.2 Split

| Split | Recordings | Speakers | Hours |
|---|---|---|---|
| Train | 1,859 | 36 | 2.71 |
| Validation | 109 | 32 | 0.17 |
| Test | 219 | 33 | 0.36 |

The split uses seed 1234 and these rules:

- About 10% of each speaker's recordings go to test and 5% to validation.
- Sentences recorded more than once, transcripts with digits or Latin letters, and speakers with fewer than 10 recordings stay in training.
- No sentence is shared between splits, also when spacing and punctuation are ignored. For this, 27 recordings were removed from training
  ([list](../manifests/split_report.json)).

The split is committed and protected by hashes, and `verify_data.py` checks it on every machine. All test speakers also occur in training, so the
evaluation measures **new sentences, not new speakers**.

### 5.3 Other corpora

`build_dataset.py` accepts any corpus as a table with the columns `speaker,wav_path,text`. It applies the same audio preparation and the
same sentence check. `convert_corpus.py` creates the table from SYSPIN, OpenSLR, LJSpeech or paired files.

## 6. Training

Code: [`src/research/hkl/train_hkl.py`](../src/research/hkl/train_hkl.py), adapted from finetune-hf-vits.

### 6.1 One training step

1. The posterior encoder and the flow turn the recorded spectrogram into latent frames.
2. The text encoder, with the linguistic encoder in S2, predicts the prior.
3. Monotonic alignment search finds which token each frame belongs to.
4. The decoder generates a random segment of 8,192 samples (0.51 s).
5. The discriminator is updated, then the generator. The discriminator is frozen during the generator update.

### 6.2 Loss

$$L_G = 35\,L_{mel} + 1.5\,L_{KL} + 1.0\,L_{dur} + 1.0\,L_{fm} + 1.0\,L_{gen}$$

| Loss | Meaning |
|---|---|
| $L_{mel}$ | L1 distance between generated and recorded log-mel spectrograms |
| $L_{KL}$ | Mismatch between the text-based prior and the recorded speech |
| $L_{dur}$ | Negative log-likelihood of the aligned durations |
| $L_{fm}$ | Feature matching in the discriminator |
| $L_{gen}$ | Least-squares adversarial loss |

The discriminator loss has weight 3. If the prosody head is on, its loss is added with weight 0.1.

### 6.3 Settings

| Setting | Value |
|---|---|
| Steps | 6,000, about 51 epochs (to be confirmed by the pilot) |
| Batch size | 16, clips of similar length together |
| Optimiser | AdamW, betas 0.8 and 0.99, gradient clipping at 1.0 |
| Learning rate | 2 × 10⁻⁵; 1 × 10⁻⁴ for the Kannada linguistic encoder |
| Decay | × 0.999875 per epoch (almost constant over a run) |
| Precision | fp16 |
| Layerdrop | 0 |
| Clip length | 0.5 to 20 s |

The linguistic encoder has a higher learning rate because it starts from scratch, while MMS is already trained.

**Layerdrop.** The MMS configuration skips each text-encoder layer with a probability of 10% in every training step. The first test runs showed
sudden KL jumps from about 4 to 30–35. In a small test model with one encoder layer, skipping it raised the KL loss from 15 to 346 on the same batch. Layerdrop is therefore off
for all systems. Since then, two test runs on Colab and Kaggle
had no such jump (highest KL loss 8.5). They were only 40 to 50 steps long, so longer runs must confirm it. Batches with a KL loss above 15 are written to `kl_outliers.csv`.

### 6.4 Validation and checkpoint selection

Validation runs every 250 steps on the 109 validation recordings, always with the same random noise. The best checkpoint has the lowest

$$35\,L_{mel}^{full} + 1.5\,L_{KL} + 1.0\,L_{dur}$$

where $L_{mel}^{full}$ covers whole utterances instead of random segments. The test set is never used for selection.

### 6.5 Fair comparison and resuming

- The clip order depends only on the seed and the epoch, so with the same seed S1 and S2 see the same batches.
- Validation and checkpoint export do not change the random state of training.
- A stopped run continues with the next batch and the same learning rate, optimiser state and random state.
- Starting a finished run again does nothing.

### 6.6 Output of a run

`results/runs/<run>/` contains:

| File or folder | Content |
|---|---|
| `best/`, `last/` | Models for synthesis |
| `checkpoint-N/` | Full state for resuming |
| `train_log.csv`, `val_log.csv`, `kl_outliers.csv` | Losses, α, unusual batches |
| `run_info.json` | Git commit, library versions, model settings, GPU, memory, final step |
| `train_config.json`, `pip_freeze.txt` | Exact settings and packages |
| `samples/` | Validation sentences as audio |

## 7. Synthesis

Code: [`src/research/hkl/synthesize.py`](../src/research/hkl/synthesize.py), used by both the evaluation and the web demo.

- Speaking does not need the training code: without it, the same weights run on the VITS model of the `transformers` library. For S1 and S2 the audio was identical
  to that of the training code.
- Text goes through the same normaliser, tokenizer and G2P as in training.
- Speakers are selected by name. An unknown name causes an error, because a wrong voice would silently spoil the scores.
- Noise scales are the MMS defaults: 0.667 for the prior and 0.8 for durations.
- The random seed is derived from the sentence id, so all systems are compared under the same seed for each sentence.

## 8. Evaluation

Code: [`src/research/eval/`](../src/research/eval/). `run_eval.py` runs every stage.

### 8.1 Systems

| System | Definition | Training seeds |
|---|---|---|
| S0 | MMS, raw text | – |
| S0n | MMS, normalised text | – |
| **S1** | MMS fine-tuned, without the linguistic encoder | 1, 2, 3 |
| **S2** | **HKL model**: MMS fine-tuned with the Kannada linguistic encoder | 1, 2, 3 |
| A1 | S2 without the phoneme encoder | 1 |
| A2 | S2 without the prosody loss; exists only if S2 uses that loss | 1 |
| A3 | S2 with phonemes stretched to the letter length and concatenated, instead of cross-attention | 1 |
| A4 | An encoder of similar size that receives only the MMS states, with no new information | 1 |
| A5 | Trained S2, given raw text | – |
| A6 | MMS frozen, linguistic features added at the embedding | 1 |
| S2-alpha0 | Trained S2 with α set to 0 | – |
| GT | The human recordings | – |

### 8.2 Objective metrics

| Metric | How it is measured | Note |
|---|---|---|
| CER, WER | `facebook/mms-1b-all` (Kannada) transcribes the audio; errors against the normalised reference text | Measures intelligibility. Recordings score 6.89% CER, which is the practical floor |
| MCD | 24 mel-cepstral coefficients after DTW alignment, speech frames only | In dB; lower is better |
| F0 RMSE | WORLD pitch on aligned frames voiced in both signals | In cents; 100 cents = 1 semitone |
| V/UV error | Share of aligned frames with a voicing mismatch | |
| Speaking rate | Speech duration of the recording ÷ that of the synthesis | 1.0 is a match; above 1 is too fast |
| RTF | Generation time ÷ audio duration | Reported with the device name |

MCD, pitch and speaking rate need the same speaker as the recording, so they are not reported for S0 and S0n. PESQ and STOI are not used, because
synthetic and recorded speech are not time-aligned.

Besides the test set, a **targeted set** of 156 difficult sentences is prepared. Only sentences verified by a native speaker are scored.

### 8.3 Statistics

- Each run has a bootstrap 95% confidence interval over sentences (10,000 resamples). Systems with several seeds are reported as mean ± standard deviation.
- Pairs of systems are compared per sentence, averaged over seeds, with a two-sided Wilcoxon signed-rank test and Holm correction.

> **Important.** This test covers variation between sentences, **not between training runs**. With one seed, a "significant" difference can come from
> the training run alone. The tables therefore show the number of seeds. A claim about S2 and S1 should hold across all three seeds, and
> single-seed ablations should be described as indicative.

### 8.4 Listening test

Code: [`src/research/mos/`](../src/research/mos/).

- **MOS:** GT, S0, S1 and S2 on 40 test sentences. A Latin square over four listener groups ensures that nobody hears the same sentence twice in this part.
- **CMOS:** direct comparison of S2 with S1 on 15 sentences, in random order.
- **Listeners:** 15 to 20 native speakers are planned.
- **Exclusion rules, fixed in advance:** not a native speaker, wrong rating of the hidden low or high anchor, or fewer than 90% of answers.
- **Analysis:** bootstrap over both listeners and sentences, then Wilcoxon and Holm.

## 9. Reproducibility and verification

| Measure | Where |
|---|---|
| Fixed dependency versions and upstream commit | `requirements-research.txt`, `scripts/setup_gpu_machine.sh` |
| Hashes of raw data and split | `manifests/SHA256SUMS` |
| Generated, never hand-edited run configs | `src/research/configs/make_configs.py` |
| Commit, versions and settings stored with every run | `run_info.json` |
| Audio and scores recomputed when a checkpoint changes | `synth_all.py`, `run_eval.py` |
| Tables generated from result files | `make_tables.py` |

**What the automatic tests cover:** normaliser and G2P rules, α = 0 giving the MMS output, alignment, metrics, the split, dataset building,
and a resumed run giving the same model as an uninterrupted one.

**Verified on Tesla T4 GPUs, on Colab and on Kaggle** (commit `682bcd4`): all 205 tests passed, and S1 and S2 training, exact resuming, synthesis and evaluation ran
to the end. S2 training took 2.0 s per step on Colab and 1.55 s on Kaggle, with at most 7.7 GB of GPU memory. The trained S2 model also runs in the web app on a
Windows laptop without a GPU.

The scores of those 40 to 50 step runs are deliberately not reported here. They show that the pipeline works and say nothing about the
quality of S1 or S2.

## 10. Limitations

**Data**
- The corpus is small (2.71 h for training), and all speakers are male. Results may not transfer to other voices or styles.
- Punctuation and expressive speech are limited, so claims about emotion or expressiveness are not supported.

**Front-end**
- The gold sets (147 normaliser rows, 300 words, 156 sentences) have **not been verified by a native speaker**. No accuracy is claimed.
- Known problems in version 2.0.1:

| Input | Current output | Problem |
|---|---|---|
| `₹5 ಲಕ್ಷ` | ಐದು ರೂಪಾಯಿ ಲಕ್ಷ | Wrong word order |
| `₹250ಕ್ಕೆ` | ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ ಕ್ಕೆ | The case suffix is detached |
| `ಶೇ.50` | ಶೇ. ಐವತ್ತು | The abbreviation is not expanded, and a pause is added |
| `WhatsApp` | unchanged | Longer Latin words have no pronunciation |

**Method**
- The linguistic encoder learns only through the KL loss, so its effect may be small or slow to appear.
- The ablations have one seed each.
- CER depends on one speech recogniser from the same MMS family. A second recogniser is supported and recommended.
- A null or negative result for S2 against S1 is possible and must be reported.

**Licence**
- MMS is CC BY-NC 4.0, so the fine-tuned models may not be used commercially.

## 11. Code map

| Path | Content |
|---|---|
| `src/kannada_frontend/` | `normalizer.py`, `numbers.py`, `g2p.py`, `phonemes.py` |
| `src/research/data/` | Download, preparation, split, verification, export, other corpora |
| `src/research/hkl/modeling_hkl.py` | Kannada linguistic encoder, text encoder, prosody head, model variants |
| `src/research/hkl/train_hkl.py` | Training, validation, checkpoints, resuming |
| `src/research/hkl/monotonic_align.py` | Alignment search, compiled with numba |
| `src/research/hkl/synthesize.py` | Synthesis |
| `src/research/configs/` | `base.json`, config generator, run configs |
| `src/research/eval/` | Synthesis of test sets, metrics, statistics, tables, figures |
| `src/research/mos/` | Listening test and its analysis |
| `src/research/gold/` | Gold sets awaiting verification |
| `tests/` | Automatic tests |

## 12. References

1. J. Kim, J. Kong, J. Son. *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech* (VITS). ICML 2021.
2. V. Pratap et al. *Scaling Speech Technology to 1,000+ Languages* (MMS). 2023.
3. F. He et al. *Open-source Multi-speaker Speech Corpora for Building Gujarati, Kannada, Malayalam, Marathi, Tamil and Telugu Speech Synthesis Systems*. LREC 2020. (OpenSLR-79)
4. T. Bachlechner et al. *ReZero is All You Need: Fast Convergence at Large Depth*. UAI 2021.
5. A. Fan, E. Grave, A. Joulin. *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop). ICLR 2020.
6. J. Kong, J. Kim, J. Bae. *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*. NeurIPS 2020.
7. M. Morise, F. Yokomori, K. Ozawa. *WORLD: A Vocoder-Based High-Quality Speech Synthesis System for Real-Time Applications*. IEICE Transactions, 2016.
