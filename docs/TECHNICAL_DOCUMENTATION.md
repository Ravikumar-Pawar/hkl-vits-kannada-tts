# HKL-VITS: Gated Grapheme–Phoneme Fusion for Kannada Speech Synthesis

**Research report and technical documentation**

| | |
|---|---|
| Base model | `facebook/mms-tts-kan` (MMS, VITS architecture) |
| Corpus | OpenSLR-79 Kannada, 36 male speakers, 2.71 h for training |
| Front-end version | 2.0.3 |

## Abstract

The complex part of Kannada text-to-speech is the relation between spelling and sound. Kannada spelling is close to its
pronunciation, but some signs, such as the anusvara `ಂ`, change their sound with the context, and numbers follow Kannada grammar when they are spoken. We present HKL-VITS (Hybrid Kannada Linguistic VITS), a hybrid model that combines
written Kannada rules, a new neural encoder and the VITS speech generator with pretrained Kannada MMS weights. The rules cover the Kannada script, its sound system and its number
words. The Kannada linguistic encoder reads the text as letters and as sounds, matches the two
with cross-attention, and adds the result to the MMS text encoder through a gate that starts at zero. It has 2.72 million parameters, which makes the
speech generator 6.9% larger than in the baseline. We test whether it improves on ordinary fine-tuning with the same data, settings and clip order, using ablations, repeated
training runs and a listening test.

**How to read this document.** If the topic is new to you, start with [Concepts](CONCEPTS.md). The mathematics, the cost and a comparison with other Kannada models are in
[HKL-VITS explained](MODEL_EXPLAINED.md). To train the model, see the [README](../README.md); to work on the code, see the [contributor guide](CONTRIBUTING.md).

## Contents

1. [Introduction](#1-introduction)
2. [Related work](#2-related-work)
3. [System overview](#3-system-overview)
4. [Kannada front-end](#4-kannada-front-end)
5. [Model](#5-model)
6. [Data](#6-data)
7. [Training](#7-training)
8. [Synthesis](#8-synthesis)
9. [Evaluation](#9-evaluation)
10. [Reproducibility and verification](#10-reproducibility-and-verification)
11. [Interpretation of results](#11-interpretation-of-results)
12. [Limitations](#12-limitations)
13. [Code map](#13-code-map)
14. [References](#14-references)

## 1. Introduction

### 1.1 Problem

This work is about Kannada. Its spelling is close to its pronunciation, but a speech model must still get these properties of the language right:

| Property of Kannada | Example | What the model has to do |
|---|---|---|
| **Built-in vowel** | ಮರ → `m a r a` | Speak an `a` that is not written. The final `a` is spoken too, unlike in Hindi |
| **Virama and ottakshara** (conjuncts) | ರಾಷ್ಟ್ರ → `r aː ʂ ʈ r a` | Remove the built-in vowel and join the consonants |
| **Anusvara** | ಅಂದ → `a n d a`, ಬೆಂಗಳೂರು → `b e ŋ g a ɭ uː r u` | Choose the nasal from the next consonant |
| **Double consonants** | ಹತ್ತು → `h a t t u` | Hold the consonant longer |
| **Vowel length** | ಬೆಳೆ (crop) → `b e ɭ e`, ಬೇಳೆ (dal) → `b eː ɭ e` | Keep short and long apart, because the meaning changes |
| **Retroflex sounds** | ಹಲ್ಲಿ (lizard) → `h a l l i`, ಹಳ್ಳಿ (village) → `h a ɭ ɭ i` | Keep `l` and `ɭ` apart, because the meaning changes |
| **Aspirated sounds** | ದನ (cattle) → `d a n a`, ಧನ (wealth) → `dʰ a n a` | Keep the two apart, because the meaning changes |

The first three are not visible in a single letter: the sound depends on the neighbouring signs. The others are written in the script, but a network must learn from recordings how
each one sounds. A model fine-tuned on a few hours of speech must infer all of this from examples. HKL-VITS supplies the sounds directly.
[Section 4.4](#44-kannada-features-in-the-training-text) shows how common these properties are.

Numbers and symbols do not show their sound at all. The normaliser writes them as words for the baseline and for HKL-VITS alike, so this is not
part of the difference between the two.

### 1.2 Research question and hypotheses

> **Does explicit Kannada linguistic knowledge improve a pretrained VITS model beyond ordinary fine-tuning, and when?**

| | Hypothesis | Comparison | Supported if |
|---|---|---|---|
| **H1** | The HKL model is better than ordinary fine-tuning | S2 against S1 | S2 has a lower character error rate (CER) in all three seeds, and the paired test is significant |
| **H2** | The gain comes from the explicit sounds, not from extra parameters | S2 against A1 (no sounds) and A4 (similar size, MMS states only) | S2 has a lower CER than both |
| **H3** | The trained model relies on the linguistic encoder | S2 against S2-alpha0 (encoder switched off) | S2 has a lower CER |

The main measure is the CER on the test set. Naturalness is judged by listeners. The other metrics describe *how* the systems differ. In addition, S2 against
A3 tests whether cross-attention is better than simple joining. All systems are defined in [section 9.1](#91-systems).

### 1.3 Approach

**HKL-VITS is the complete model, and it is hybrid**: written Kannada rules, a new neural encoder and the pretrained MMS-VITS model work together.

| Design choice | Reason |
|---|---|
| Rule-based normaliser and G2P for Kannada | Pronunciation rules are stated explicitly and can be checked and corrected |
| Grapheme Transformer and phoneme BiLSTM | The text is read both as it is written and as it sounds |
| Cross-attention between them | Each letter can find its own sounds, without a fixed one-to-one mapping |
| VITS with pretrained weights as the speech generator | The research concentrates on the linguistic problem instead of on training a speech generator from the beginning |
| Gate α that starts at 0 | The new encoder is added gradually, so training is stable from the first step |
| Joint fine-tuning with the VITS losses | The linguistic encoder and MMS learn together from recorded speech |
| Baseline, ablations and several seeds | The effect of the linguistic encoder can be separated from other causes |

### 1.4 Contributions

1. **A model for Kannada:** a hybrid model with a gated linguistic encoder that combines Kannada letters with their sounds.
2. **A Kannada front-end:** a rule-based normaliser with Kannada number grammar, and a G2P with a Kannada phone set. Training, evaluation and the web demo use the same code.
3. **A controlled experiment on Kannada speech:** a baseline that differs only in the linguistic encoder, ablations, a targeted set of Kannada difficulties, and criteria for
   interpreting each outcome.

The neural building blocks (Transformer, LSTM, cross-attention, gate) are general methods. What is specific to Kannada is what they receive and how they are tested: the rules, the
phone set, the pretrained weights, the recordings and the test sentences. All results apply to Kannada only.

## 2. Related work

**Pretrained speech models.** VITS [1] generates speech from text in one network. MMS [2] provides VITS models for more than 1,000 languages, including
Kannada. This project fine-tunes the Kannada model.

**Kannada text-to-speech.** AI4Bharat Indic-TTS [6] and several later models support Kannada. [HKL-VITS explained](MODEL_EXPLAINED.md#5-comparison-with-other-kannada-models)
compares published results.

**Letters and sounds together.** Using both is not new. PnG BERT [5] reads graphemes and phonemes in one pretrained encoder, for English. The
same paper describes earlier systems that join both embeddings or use attention over both sequences.

**Linguistic encoders in VITS.** Morpho-VITS [10] replaces the VITS phoneme encoder with a morpheme encoder and a phoneme-to-morpheme cross-encoder, to model tone in Kinyarwanda.
HKL-VITS addresses a different problem, Kannada pronunciation, and is connected differently: letters attend to phonemes, and the result is added to the pretrained text
encoder, which is kept.

**Gates that start at zero.** ReZero [4] introduced them to make deep networks easier to train. Here, the gate protects the pretrained model.

**Position of this work.** HKL-VITS combines a rule-based Kannada G2P, letter-to-sound cross-attention and a zero-start gate on a pretrained VITS model. The
experiment then separates the effect of the explicit sounds from the effect of fine-tuning and of model size. The theoretical reasons for using explicit sounds are given in
[HKL-VITS explained, section 3.9](MODEL_EXPLAINED.md#39-why-explicit-pronunciation-can-help).

## 3. System overview

![Kannada text is normalised, read by the MMS text encoder and the Kannada linguistic encoder, added together, and turned into speech by VITS](../assets/model.svg)

1. The **normaliser** rewrites numbers, dates and symbols as Kannada words.
2. The **MMS text encoder** turns the characters into hidden states.
3. The **G2P** (grapheme-to-phoneme rules) turns the same text into phonemes, and the **Kannada linguistic encoder** combines letters and phonemes.
4. The output of this encoder, scaled by the learned gate α, is **added** to the encoder states.
5. The remaining VITS parts predict durations and generate a 16 kHz waveform in the chosen speaker's voice.

**The final model is S2**, trained with the Kannada linguistic encoder. The baseline S1 has the same design without it. The two are trained separately from the same MMS weights,
with the same code, data, settings and clip order; their run configurations differ only in `hkl_enabled` and in the run name and folder.

## 4. Kannada front-end

Code: [`src/kannada_frontend/`](../src/kannada_frontend/). It is rule-based and deterministic, and training, evaluation and the web demo all
use the same code. Its version is stored in every checkpoint, and synthesis warns if the versions differ.

### 4.1 Normaliser

The stages run in this order:

| Stage | What it does |
|---|---|
| 1. Unicode | NFC form, unified quotes and dashes, Kannada digits to ASCII, joiners (ZWJ/ZWNJ) removed |
| 2. Tags and splits | Removes corpus acronym tags; separates letters from following digits: `ಟಿ20` → ಟಿ ಇಪ್ಪತ್ತು |
| 3. Abbreviations | For example `ಡಾ.` → ಡಾಕ್ಟರ್ |
| 4. Numbers | Currency, dates, times, percentages, fractions, ranges, decimals, case suffixes; phone numbers digit by digit |
| 5. Latin letters | All-capital words and words of up to 3 letters are spelled with Kannada letter names: `GPS` → ಜಿ ಪಿ ಎಸ್ |
| 6. Symbols and punctuation | Symbols become words; `;` and `:` become a comma; only `. , ? !` are kept |

Numbers are handled before punctuation, so the dot in `3.5` cannot be read as a full stop.

**Kannada number grammar.** Kannada number words change their form when something follows them. The normaliser builds these forms with rules (`numbers.py`):

| Rule | Input | Output |
|---|---|---|
| Hundreds have their own words, and change before a following number | `250` | ಇನ್ನೂರ ಐವತ್ತು (ಇನ್ನೂರು → ಇನ್ನೂರ) |
| Lakh and crore instead of million | `1,25,000` | ಒಂದು ಲಕ್ಷದ ಇಪ್ಪತ್ತೈದು ಸಾವಿರ |
| Tens and units are joined with sandhi | `25` | ಇಪ್ಪತ್ತೈದು (ಇಪ್ಪತ್ತು + ಐದು) |
| The case ending is joined to the number | `1906ರಲ್ಲಿ` | ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ |
| The dative changes its form | `100ಕ್ಕೆ` | ನೂರಕ್ಕೆ |
| Ordinals | `4ನೇ` | ನಾಲ್ಕನೇ |
| "And a half" is one word | `6:30ಕ್ಕೆ` | ಆರೂವರೆ ಗಂಟೆಗೆ |
| Ranges use the ending "from" | `12-15` | ಹನ್ನೆರಡರಿಂದ ಹದಿನೈದು |

It also corrects a common Kannada typing error: the digit zero `೦` typed in place of the anusvara `ಂ` (ಅ೦ಗ → ಅಂಗ).

### 4.2 Grapheme-to-phoneme (G2P)

The G2P produces IPA-like phones, one token per phone.

| Rule | Example |
|---|---|
| A consonant carries the vowel `a` unless a vowel sign or virama follows | ಮರ → `m a r a` |
| The virama removes the vowel, which also gives conjuncts and double consonants | ಎಡಕ್ಕೆ → `e ɖ a k k e` |
| The anusvara becomes the nasal that matches the next consonant (table below) | ಬೆಂಗಳೂರು → `b e ŋ g a ɭ uː r u`, ಸಂಜೆ → `s a ɲ ɟ e` |
| The vowel `ಋ` and its sign become `r u` | ಕೃಷಿ → `k r u ʂ i` |
| The visarga becomes `h` | ದುಃಖ → `d u h kʰ a` |
| Nukta letters give `z` and `f` | ಜ಼ೂ → `z uː` |
| Spaces become a word boundary; `.`, `?` and `!` become a long pause and `,` a short one | `\|`, `.`, `,` |

**The anusvara rule** follows the five consonant groups (varga) of the Kannada alphabet:

| Next consonant | Nasal | Example |
|---|---|---|
| ಕ ಖ ಗ ಘ (velar) | `ŋ` | ಬೆಂಗಳೂರು |
| ಚ ಛ ಜ ಝ (palatal) | `ɲ` | ಸಂಜೆ → `s a ɲ ɟ e` |
| ಟ ಠ ಡ ಢ (retroflex) | `ɳ` | ಹಂಡೆ → `h a ɳ ɖ e` |
| ತ ಥ ದ ಧ (dental) | `n` | ಅಂದ → `a n d a` |
| ಪ ಫ ಬ ಭ (labial) | `m` | ಕಂಬ → `k a m b a` |
| Any other consonant, or the end of the word | `m` | ಸಿಂಹ → `s i m h a` |

The vocabulary has **56 tokens**: 49 phones and 7 special tokens. It is generated from the G2P tables, so the two always match. The phone set follows the Kannada
sound system: short and long vowels, separate dental and retroflex consonants, aspirated consonants, and `ɭ` for ಳ.

### 4.3 Examples

These are actual outputs of version 2.0.3.

| Input | Normalised | Phones |
|---|---|---|
| ಮನೆ 5 ಇದೆ | ಮನೆ ಐದು ಇದೆ | `m a n e \| ai d u \| i d e` |
| ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250. | ಈ ಪುಸ್ತಕದ ಬೆಲೆ ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ. | `iː \| p u s t a k a d a \| b e l e \| i n n uː r a \| ai ʋ a t t u \| r uː p aː j i .` |
| ₹5 ಲಕ್ಷ | ಐದು ಲಕ್ಷ ರೂಪಾಯಿ | `ai d u \| l a k ʂ a \| r uː p aː j i` |
| 1906ರಲ್ಲಿ | ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ | `s aː ʋ i r a d a \| o m b ai n uː r a \| aː r a r a l l i` |

The rules have unit tests. Their accuracy is measured with gold sets that a native speaker verifies ([section 12](#12-limitations)).

### 4.4 Kannada features in the training text

Counted in the normalised text of the 1,859 training recordings (11,949 words):

| Feature | Words that contain it |
|---|---|
| Long vowel (ಆ ಈ ಊ ಏ ಓ and their signs) | 54.7% |
| Retroflex consonant (ಟ ಠ ಡ ಢ ಣ ಳ ಷ) | 33.9% |
| Double consonant | 31.0% |
| Conjunct of two different consonants | 29.7% |
| Anusvara | 20.4% |
| Aspirated consonant | 12.3% |
| `ಋ` or its sign | 1.1% |
| Visarga | 0.2% |

One word in five has an anusvara. According to the rules, its 2,602 occurrences stand for five different sounds:

| `n` | `m` | `ɳ` | `ŋ` | `ɲ` |
|---|---|---|---|---|
| 1,414 (54%) | 510 (20%) | 309 (12%) | 284 (11%) | 85 (3%) |

A letter-only model must learn this choice from context. The rare cases, such as `ɲ` with 85 examples, are where explicit sounds should help most.

## 5. Model

Code: [`src/research/hkl/modeling_hkl.py`](../src/research/hkl/modeling_hkl.py). It extends the VITS training model of
[finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits), pinned at commit `6f3f51f`.

### 5.1 Base model

The MMS Kannada model is a single-speaker VITS model. The parts that matter here are:

- a 6-layer text encoder with hidden size 192, which predicts the mean and variance of the *prior* (what the speech should look like, given the text);
- a posterior encoder, which reads the recorded speech and is used only in training;
- a normalising flow, a stochastic duration predictor and a HiFi-GAN decoder [8] with a hop of 256 samples (16 ms).

A new embedding table with 256 values per speaker, and its conditioning layers, are added for the 36 speakers. They start untrained in every
trained system, S1 included.

### 5.2 Kannada linguistic encoder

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

**What each path can read.** The two paths do not cover the same signs. The MMS tokenizer drops every character that is not among its symbols; the G2P knows them:

| Sign | Letter path (MMS) | Phoneme path (G2P) |
|---|---|---|
| Full stop and comma | Dropped | A long or a short pause |
| Old letters ಱ and ೞ | Dropped | `r` and `ɻ` |
| Nukta, as in ಫ಼ and ಜ಼ | Dropped, so the letter is read as ಫ or ಜ | `f` and `z` |

The old letters and the nukta do not occur in the OpenSLR-79 transcripts used here, so in this corpus the difference consists of the pauses.

**Why cross-attention?** Letters and phonemes have different lengths and no fixed one-to-one mapping. Cross-attention lets every letter
find its own sounds, without a separate alignment step.

**Why does α start at 0?** At step 0 the model is then exactly MMS plus the new speaker layers, so an untrained encoder cannot damage the pretrained speech. $W$
starts with random values (the PyTorch default): if both were 0, neither would receive a gradient. With α = 0, α itself gets a gradient first, and the
encoder starts to learn as soon as α moves. This is the ReZero idea [4] applied to an adapter.

**Why after the encoder?** VITS multiplies its embeddings by √192, so an addition at the embedding would be comparatively small. Adding
after the encoder also gives the new encoder a direct path to the prior. System A6 tests the other position, with a frozen MMS model.

### 5.3 What trains the linguistic encoder

This follows from the VITS training graph and matters when interpreting results:

| Loss | Does its gradient reach the linguistic encoder and the MMS text encoder? | Reason |
|---|---|---|
| **KL** | **Yes** | It compares the text-based prior with the recorded speech |
| Mel, feature matching, generator | No | In training, the decoder input comes from the recording, not from the text |
| Duration | No | VITS detaches the input of the duration predictor |

So **the KL loss is the only training signal of the Kannada linguistic encoder**. Two consequences:

- Mel loss alone cannot show whether the linguistic encoder helps, so checkpoint selection includes the KL loss ([section 7.4](#74-validation-and-checkpoint-selection)).
- The encoder affects durations only indirectly: the duration predictor learns to read $h'$, but does not shape it.

An optional **prosody head** gives the encoder a second, direct signal: it predicts duration, pitch and energy per token. It is off by
default; with it, system A2 is the version without this loss.

### 5.4 Is the linguistic encoder used?

Two values are logged every 10 training steps and at every validation:

- `hkl/alpha`: the gate value;
- `hkl/delta_ratio` = ‖αWf‖ / ‖h‖: the size of the addition relative to the MMS states.

They show activity, not benefit. Switching the encoder off in the trained model (S2-alpha0) shows whether the model *relies* on it. Only the
comparison with S1 shows whether the encoder *improves* the speech, because S1 was trained without it from the start.

### 5.5 Model size

| System | Generator | Kannada linguistic encoder | Trainable, with discriminator |
|---|---|---|---|
| S1 | 39.65 M | – | 86.38 M |
| **S2** | **42.37 M** | **2.72 M** | **89.10 M** |
| A1 | 41.30 M | 1.65 M | 88.03 M |
| A3 | 42.24 M | 2.59 M | 88.97 M |
| A4 | 42.12 M | 2.47 M | 88.85 M |
| A6 | 42.37 M | 2.72 M | 49.45 M |

The linguistic encoder makes the generator about 7% larger. Source: [`results/param_counts.json`](../results/param_counts.json).

## 6. Data

Code: [`src/research/data/`](../src/research/data/).

### 6.1 Corpus and audio preparation

OpenSLR-79 `kn_in_male` has 2,214 recordings (4.17 h) of 36 male speakers at 48 kHz, licensed CC BY-SA 4.0. The downloaded files are checked
against fixed SHA-256 hashes. Each recording is then:

1. converted to mono and resampled to 16 kHz (soxr, very high quality);
2. trimmed of leading and trailing silence (45 dB below the peak, keeping 50 ms on each side);
3. levelled to −20 dBFS RMS, with peaks kept below 0.99;
4. saved as 16-bit PCM.

This leaves 3.27 h. For 74 training transcripts containing digits or Latin letters, the spoken form was written out and checked by a native speaker.

### 6.2 Split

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

### 6.3 Other corpora

`build_dataset.py` accepts any corpus as a table with the columns `speaker,wav_path,text`. It applies the same audio preparation and the
same sentence check. `convert_corpus.py` creates the table from SYSPIN, OpenSLR, LJSpeech or paired files.

## 7. Training

Code: [`src/research/hkl/train_hkl.py`](../src/research/hkl/train_hkl.py), adapted from finetune-hf-vits.

### 7.1 One training step

1. The posterior encoder and the flow turn the recorded spectrogram into latent frames.
2. The text encoder, with the linguistic encoder in S2, predicts the prior.
3. Monotonic alignment search finds which token each frame belongs to.
4. The decoder generates a random segment of 8,192 samples (0.51 s).
5. The discriminator is updated, then the generator. The discriminator is frozen during the generator update.

### 7.2 Loss

$$L_G = 35\,L_{mel} + 1.5\,L_{KL} + 1.0\,L_{dur} + 1.0\,L_{fm} + 1.0\,L_{gen}$$

| Loss | Meaning |
|---|---|
| $L_{mel}$ | L1 distance between generated and recorded log-mel spectrograms |
| $L_{KL}$ | Mismatch between the text-based prior and the recorded speech |
| $L_{dur}$ | Negative log-likelihood of the aligned durations |
| $L_{fm}$ | Feature matching in the discriminator |
| $L_{gen}$ | Least-squares adversarial loss |

The discriminator loss has weight 3. If the prosody head is on, its loss is added with weight 0.1.

### 7.3 Settings

| Setting | Value |
|---|---|
| Steps | 6,000, about 51 epochs |
| Batch size | 16, clips of similar length together |
| Optimiser | AdamW, betas 0.8 and 0.99, gradient clipping at 1.0 |
| Learning rate | 2 × 10⁻⁵; 1 × 10⁻⁴ for the Kannada linguistic encoder |
| Decay | × 0.999875 per epoch (almost constant over a run) |
| Precision | fp16 |
| Layerdrop | 0 |
| Clip length | 0.5 to 20 s |

The linguistic encoder has a higher learning rate because it starts from scratch, while MMS is already trained. The new speaker layers use 2 × 10⁻⁴ for the same reason.

**Protecting MMS.** Training on a small corpus can weaken what MMS already knows about Kannada letters and sounds, and speech then becomes less clear. Parts of MMS are therefore
kept unchanged. There are two settings, always the same one for S1 and S2:

| Setting | Kept unchanged | Trained |
|---|---|---|
| `audio` | Text encoder and posterior (audio) encoder | Flow, duration predictor, decoder, speaker layers; in S2 also the linguistic encoder |
| `voice` | All of MMS | Speaker layers; in S2 also the linguistic encoder |

A trial of 600 steps per system and setting decides. A setting passes if, for S1 and for S2, the mean validation CER of the last two validations is at most 3 percentage points above the CER before
training. If both pass, `audio` is used, because it lets the model learn more of the recorded voices. The test set plays no part in this choice.

**Layerdrop [7] is switched off for all systems.** The MMS configuration skips each text-encoder layer with a probability of 10% in every training step.
Without the skipped layer, the text-based prior no longer matches the recorded speech, and the KL loss can jump. In a small test model with one encoder layer, skipping it raised the KL loss
from 15 to 346 on the same batch. Batches with a KL loss above 15 are written to `kl_outliers.csv`.

### 7.4 Validation and checkpoint selection

Validation runs every 250 steps on the 109 validation recordings, always with the same random noise. The best checkpoint has the lowest

$$35\,L_{mel}^{full} + 1.5\,L_{KL} + 1.0\,L_{dur} + 20\,\mathrm{CER}$$

where $L_{mel}^{full}$ covers whole utterances instead of random segments, and CER (0 to 1) is the character error rate of the MMS speech recogniser on the validation sentences spoken by the model. The test set is never used for selection.

**The model to use** is the `best/` checkpoint of an S2 run. Among several S2 seeds, it is the run with the lowest value of the formula above. This choice concerns only speech
generation: the reported scores are the mean over all seeds.

### 7.5 Fair comparison and resuming

- The clip order depends only on the seed and the epoch, so with the same seed S1 and S2 see the same batches.
- Validation and checkpoint export do not change the random state of training.
- A stopped run continues with the next batch and the same learning rate, optimiser state and random state.
- Starting a finished run again does nothing.

### 7.6 Output of a run

`results/runs/<run>/` contains:

| File or folder | Content |
|---|---|
| `best/`, `last/` | Models for synthesis |
| `checkpoint-N/` | Full state for resuming |
| `train_log.csv`, `val_log.csv`, `kl_outliers.csv` | Losses, α, unusual batches |
| `run_info.json` | Git commit, library versions, model settings, parameter counts, GPU name, final step |
| `train_config.json`, `pip_freeze.txt` | Exact settings and packages |
| `speaker_map.json`, `vocab.json`, `phoneme_tokenizer.json` | Speaker names, letters and phonemes; needed for synthesis |
| `console.log` | Everything the program printed |
| `samples/` | Validation sentences as audio |

## 8. Synthesis

Code: [`src/research/hkl/synthesize.py`](../src/research/hkl/synthesize.py), used by both the evaluation and the web demo.

- Speaking does not need the training code: without it, the same weights run on the VITS model of the `transformers` library. For S1 and S2 the audio was identical
  to that of the training code.
- Text goes through the same normaliser, tokenizer and G2P as in training.
- Speakers are selected by name. An unknown name causes an error, because a wrong voice would silently spoil the scores. If no speaker is given, as in the
  web demo and the targeted set, the first speaker is used.
- Noise scales are the MMS defaults: 0.667 for the prior and 0.8 for durations.
- The random seed is derived from the sentence id, so all systems are compared under the same seed for each sentence.
- **Pauses in the web demo** ([`pauses.py`](../src/research/hkl/pauses.py)). The MMS letters do not include `. , : ; ? !`, so the demo sets these pauses itself. Each sentence
  is spoken separately, and the sentences are joined with 0.5 s of silence. After `,`, `:` and `;`, the predicted durations locate the gap between the words, and silence
  is added there until it lasts at least 0.3 s for a comma and 0.45 s for the other two. The evaluation does not add pauses: it scores the speech exactly as the models produce it.

## 9. Evaluation

Code: [`src/research/eval/`](../src/research/eval/). `run_eval.py` runs synthesis, speech recognition, comparison with the recordings, front-end accuracy, statistics, tables
and figures. The speed (RTF) is measured with a separate script, `rtf.py`.

### 9.1 Systems

| System | Definition | Training seeds |
|---|---|---|
| S0 | MMS, raw text | – |
| S0n | MMS, normalised text | – |
| **S1** | MMS fine-tuned, without the linguistic encoder | 1, 2, 3 |
| **S2** | **HKL-VITS, the final model**: MMS fine-tuned together with the Kannada linguistic encoder | 1, 2, 3 |
| A1 | S2 without the phoneme encoder | 1 |
| A2 | S2 without the prosody loss; exists only if S2 uses that loss | 1 |
| A3 | S2 with phonemes stretched to the letter length and concatenated, instead of cross-attention | 1 |
| A4 | An encoder of similar size that receives only the MMS states, without separate letter or sound input | 1 |
| A5 | Trained S2, given raw text; scored on the targeted set only | – |
| A6 | MMS frozen, linguistic features added at the embedding | 1 |
| S2-alpha0 | Trained S2 with α set to 0 | – |
| GT | The human recordings | – |

### 9.2 Objective metrics

| Metric | How it is measured | Note |
|---|---|---|
| CER, WER | `facebook/mms-1b-all` (Kannada) transcribes the audio; errors against the normalised reference text | Measures intelligibility. Recordings score 6.89% CER, which is the practical floor |
| MCD | 24 mel-cepstral coefficients after DTW alignment, speech frames only | In dB; lower is better |
| F0 RMSE | WORLD [9] pitch on aligned frames voiced in both signals | In cents; 100 cents = 1 semitone |
| V/UV error | Share of aligned frames with a voicing mismatch | |
| Speaking rate | Speech duration of the recording ÷ that of the synthesis | 1.0 is a match; above 1 is too fast |
| RTF | Generation time ÷ audio duration | Reported with the device name |

MCD, pitch and speaking rate need the same speaker as the recording, so they are not reported for S0 and S0n. PESQ and STOI are not used, because
synthetic and recorded speech are not time-aligned.

Besides the test set, a **targeted set** of 156 sentences is prepared. It tests the difficulties of Kannada one by one, and its scores are reported per category:

| Group | Categories (sentences) |
|---|---|
| Pronunciation | Conjuncts (15), double consonants (15), anusvara (10), long vowels (10), rare letters (10) |
| Numbers in Kannada | Numbers (20), currency (16), percentages and decimals (10), dates (9), times (9), years (9), phone numbers (8) |
| Foreign words | Acronyms and English words (15) |

Only sentences verified by a native speaker are scored. The pronunciation group is the most direct test of the linguistic encoder. The numbers mainly test the normaliser, which S1 and
S2 share.

### 9.3 Statistics

- Each run has a bootstrap 95% confidence interval over sentences (10,000 resamples). Systems with several seeds are reported as mean ± standard deviation.
- Pairs of systems are compared per sentence, averaged over the training seeds that both systems have, with a two-sided Wilcoxon signed-rank test.
  Holm correction is applied within each metric.

> **Important.** This test covers variation between sentences, **not between training runs**. With one seed, a "significant" difference can come from
> the training run alone. The tables therefore show the number of seeds. A claim about S2 and S1 should hold across all three seeds, and
> single-seed ablations should be described as indicative.

**Unequal numbers of seeds.** S2 has three seeds, but the ablations and S2-alpha0 have only seed 1. These pairs are compared with seed 1 of S2 only,
so that like is compared with like. The systems without training (S0, S0n) are compared with the average of all seeds.

### 9.4 Listening test

Code: [`src/research/mos/`](../src/research/mos/).

- **MOS:** GT, S0, S1 and S2 on 40 test sentences of 3 to 10 seconds. A Latin square over four listener groups ensures that nobody hears the same sentence twice in this part.
- **CMOS:** direct comparison of S2 with S1 on 15 other sentences, in random order.
- **Presentation:** all clips have the same loudness (−23 dBFS) and random names, so the system cannot be recognised.
- **Listeners:** 15 to 20 native speakers are planned.
- **Anchors:** two hidden control clips, a recording mixed with equally loud noise (low) and a clean recording (high).
- **Exclusion rules, fixed in advance:** not a native speaker, low anchor rated 3 or more, high anchor rated 2 or less, or fewer than 90% of answers.
- **Analysis of MOS:** confidence intervals by bootstrap over listeners and sentences; Wilcoxon tests with Holm correction for S2 against S1, S1 against S0, and S2 against
  the recordings.
- **Analysis of CMOS:** confidence interval by bootstrap over listeners and sentences, and one Wilcoxon test on the mean rating of each sentence.

## 10. Reproducibility and verification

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

**Hardware.** The complete pipeline (training of S1 and S2, resuming, synthesis and evaluation) runs on one Tesla T4 with 16 GB. The web app runs without a GPU.

## 11. Interpretation of results

The evaluation writes all scores to `results/tables/RESULTS.md`. Each conclusion needs specific evidence:

| Conclusion | Evidence needed |
|---|---|
| The HKL model is better than ordinary fine-tuning | H1 holds: S2 is better than S1 in all three seeds |
| The gain comes from the explicit sounds | H2 holds: S2 is also better than A1 and A4 |
| The trained model uses the linguistic encoder | H3 holds: S2 is better than S2-alpha0 |
| The speech sounds more natural | Listeners prefer S2 to S1 in the CMOS test |
| It is better than another Kannada model | Both models are tested on the same sentences, with the same recogniser and listeners |

One seed per system gives an indication; three seeds show whether a difference is larger than the variation between training runs.

## 12. Limitations

**Data**
- One training clip of 24 s is longer than the 20 s limit, so 1,858 of the 1,859 training clips are used.
- The corpus is small (2.71 h for training), and all speakers are male. Results may not transfer to other voices or styles.
- Punctuation and expressive speech are limited, so emotion and expressiveness are outside the scope.

**Front-end**
- The gold sets (147 normaliser rows, 300 words, 156 sentences) must be verified by a native speaker before the front-end accuracy can be measured.
- The G2P gives the careful, formal reading of a word. Regional and everyday pronunciations, such as shortened vowels, are not modelled.
- `ಫ` is always read as the aspirated `pʰ`, unless it is written with a nukta. Loanwords are usually written without one, so ಫೋನ್ becomes `pʰ oː n` although many speakers say `f`.
- `f`, `z` and `ɻ` do not occur in the training text, so their phoneme embeddings are not trained.
- Before ಶ, ಸ, ಹ, ಯ and ವ, the anusvara is always `m`. This is a simplification.
- Questions have no intonation of their own: the MMS tokenizer drops `?`, and the G2P treats it like a full stop.
- Longer words in Latin letters, such as `WhatsApp`, have no pronunciation unless they are in the small loanword list: the G2P returns `<unk>`.

**Method**
- The G2P is a fixed function of the text. For Kannada words it does not add information that the letters lack; it makes the pronunciation *explicit*. With enough data, a
  model may learn the same rules by itself, so any benefit may shrink as the training data grows.
- The phoneme path also carries pauses, which the MMS tokenizer drops. In training, 841 of 1,859 sentences end with a mark and 68 have one inside; in the test set, 101 and 10 of
  219. S1, A1 and A4 do not see these marks, so a small part of a difference may come from pauses. Comparing sentences with and without marks shows how much.
- The test speakers also occur in training. New speakers are outside the scope.
- The linguistic encoder learns only through the KL loss, so its effect may be small or slow to appear.
- The ablations have one seed each.
- CER depends on one speech recogniser from the same MMS family. A second recogniser is supported and recommended.

**Licence**
- MMS is CC BY-NC 4.0, so the fine-tuned models may not be used commercially.

## 13. Code map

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

## 14. References

1. J. Kim, J. Kong, J. Son. *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech* (VITS). ICML 2021.
2. V. Pratap et al. *Scaling Speech Technology to 1,000+ Languages* (MMS). 2023.
3. F. He et al. *Open-source Multi-speaker Speech Corpora for Building Gujarati, Kannada, Malayalam, Marathi, Tamil and Telugu Speech Synthesis Systems*. LREC 2020. (OpenSLR-79)
4. T. Bachlechner et al. *ReZero is All You Need: Fast Convergence at Large Depth*. UAI 2021.
5. Y. Jia et al. [*PnG BERT: Augmented BERT on Phonemes and Graphemes for Neural TTS*](https://arxiv.org/abs/2103.15060). Interspeech 2021.
6. [*Towards Building Text-To-Speech Systems for the Next Billion Users*](https://arxiv.org/abs/2211.09536) (AI4Bharat Indic-TTS). 2022.
7. A. Fan, E. Grave, A. Joulin. *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop). ICLR 2020.
8. J. Kong, J. Kim, J. Bae. *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*. NeurIPS 2020.
9. M. Morise, F. Yokomori, K. Ozawa. *WORLD: A Vocoder-Based High-Quality Speech Synthesis System for Real-Time Applications*. IEICE Transactions, 2016.
10. A. Nzeyimana. [*Morpho-VITS: Variational Inference with Morphological Modeling for End-to-End Speech Synthesis of a Tonal Bantu Language*](https://arxiv.org/abs/2609.24310). arXiv:2609.24310, 2026.
