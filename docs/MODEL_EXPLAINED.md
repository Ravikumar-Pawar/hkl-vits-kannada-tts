# HKL-VITS explained: mathematics, construction, efficiency and comparison

New to the topic? Read [Concepts](CONCEPTS.md) first: it explains the same ideas without formulas.

This document explains, before the full training starts:

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [How the model is built](#2-how-the-model-is-built)
3. [The mathematics](#3-the-mathematics)
4. [How efficient it is](#4-how-efficient-it-is)
5. [Comparison with other Kannada models](#5-comparison-with-other-kannada-models)
6. [What must be shown before claiming more](#6-what-must-be-shown-before-claiming-more)
7. [Sources](#7-sources)

Data, evaluation and code details are in the [technical documentation](TECHNICAL_DOCUMENTATION.md).

> **Status, 30 December 2026.** Only test runs of 40 to 50 steps exist. The design and the efficiency numbers below are facts.
> **Whether HKL improves the speech is not known yet**, and nothing here claims that HKL-VITS is the best Kannada model.

## 1. The idea in one minute

A pretrained model (MMS) already speaks Kannada, but it reads only letters. It was never told the pronunciation rules. For example, the
letter `ಂ` sounds like `ŋ` in ಬೆಂಗಳೂರು and like `ɲ` in ಸಂಜೆ.

The **HKL model** (Hybrid Kannada Linguistic) adds a small second reader, the **Kannada linguistic encoder**. It sees the letters **and** the sounds produced by written Kannada
rules. What it learns is added to MMS through a gate, α, that starts at 0. Training therefore starts from the working model, and the new
part is used only as far as training opens the gate.

"Hybrid" describes the complete HKL model: **written Kannada rules + the linguistic encoder + pretrained MMS-VITS**.

## 2. How the model is built

![Text goes through the normaliser, the MMS encoder and the Kannada linguistic encoder, and VITS turns the result into speech](../assets/model.svg)

| Step | Part | What it does | Learned? |
|---|---|---|---|
| 1 | Normaliser | `₹250` → ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ | No, rules |
| 2 | G2P | ಬೆಂಗಳೂರು → `b e ŋ g a ɭ uː r u` | No, rules |
| 3 | MMS text encoder | Letters → hidden states | Pretrained, then fine-tuned |
| 4 | **Kannada linguistic encoder** | Letters + sounds → a correction of the hidden states | **New, trained from scratch** |
| 5 | Duration predictor | How long each letter lasts | Pretrained, then fine-tuned |
| 6 | Flow and decoder | Hidden states → 16 kHz sound | Pretrained, then fine-tuned |
| 7 | Speaker layers | One of 36 voices | New |

### Inside the Kannada linguistic encoder

![The word Bengaluru is read as letters and as sounds, matched by cross-attention, passed through an adapter and a gate, and added to the MMS result](../assets/linguistic_encoder.svg)

| Part | Design | Parameters |
|---|---|---|
| Letter embedding | 75 symbols × 256 | 19,200 |
| Letter encoder | Transformer, 2 layers, 4 heads | 1,579,520 |
| Phoneme embedding | 56 symbols × 256 | 14,336 |
| Phoneme encoder | Bidirectional LSTM, 2 layers | 790,528 |
| Fusion | Cross-attention, 4 heads | 263,168 |
| Two normalisation layers | LayerNorm | 1,024 |
| Adapter | Linear layer, 256 → 192 | 49,344 |
| Gate | α | 1 |
| **Total** | | **2,717,121** |

### How it is trained

1. Start from the public MMS Kannada model and add a discriminator, which is needed only for training.
2. Add the speaker layers and, for S2, the Kannada linguistic encoder.
3. Train everything together on 2.71 hours of recorded speech from 36 speakers.
4. Train S1, the same model without the Kannada linguistic encoder, in the same way. **S2 against S1 is the test of the idea.**

## 3. The mathematics

**The whole section in words.** Each row is explained by the formulas in the section named on the right.

| In words | Section |
|---|---|
| MMS turns the letters into hidden states $h$ | 3.2 |
| The Kannada linguistic encoder reads letters and sounds, matches them, and adds the result × α to $h$ | 3.3 |
| α starts at 0, and the encoder can still learn | 3.4 |
| The text predicts what the speech should look like, and an alignment decides which letter belongs to which moment | 3.5 |
| Several losses measure the mistakes | 3.6 |
| Only one of them, the KL loss, teaches the linguistic encoder | 3.7 |
| To speak, the model predicts durations and generates all sound at once | 3.8 |

### 3.1 Notation

| Symbol | Meaning |
|---|---|
| $x_1 \dots x_T$ | Letters of the normalised text. MMS puts a blank symbol between letters; it counts as a letter here |
| $q_1 \dots q_P$ | Phonemes of the same text; usually $P \neq T$ |
| $s$ | Speaker vector, 256 values |
| $y$, $Y$ | Recorded waveform and its spectrogram |
| $d = 256$ | Width of the Kannada linguistic encoder |
| $\odot$ | Element-wise product |

Padding masks and dropout are left out of the formulas.

### 3.2 MMS text encoder

The MMS encoder has 6 Transformer layers of width 192:

$$h = \mathrm{Enc}_{\mathrm{MMS}}\left(\sqrt{192}  E_{\mathrm{MMS}}(x)\right) \in \mathbb{R}^{T \times 192}$$

### 3.3 Kannada linguistic encoder

**Letters.** A Transformer with sinusoidal positions $\mathrm{PE}$ reads the letters in context:

$$g = \mathrm{LayerNorm}\left(\mathrm{Transformer}\left(E_g(x) + \mathrm{PE}\right)\right) \in \mathbb{R}^{T \times d}$$

**Sounds.** An LSTM reads the phonemes in both directions, with 128 values per direction:

$$p_j = \left[\overrightarrow{\mathrm{LSTM}}(E_p(q))_j  ;  \overleftarrow{\mathrm{LSTM}}(E_p(q))_j\right] \in \mathbb{R}^{d}$$

**Fusion.** Each letter looks for its own sounds. For one attention head with $d_k = 64$:

$$a_{ij} = \frac{\exp\left(g_i W_Q (p_j W_K)^\top / \sqrt{d_k}\right)}{\sum_{j'=1}^{P} \exp\left(g_i W_Q (p_{j'} W_K)^\top / \sqrt{d_k}\right)}, \qquad c_i = \sum_{j=1}^{P} a_{ij} p_j W_V$$

Here $a_{ij}$ says how much letter $i$ listens to sound $j$. The four heads are joined by a linear layer into $c_i$, and

$$f_i = \mathrm{LayerNorm}(g_i + c_i)$$

**Gate.** The result is added to the MMS states:

$$\boxed{h' = h + \alpha(fW + b)}, \qquad \alpha_{\text{start}} = 0$$

$W$ is a 256 × 192 matrix, $b$ a bias and $\alpha$ a single learned number. S1 is the special case $h' = h$.

### 3.4 Why the gate can start at 0 and still learn

For a loss $L$, the gradients are

$$\frac{\partial L}{\partial \alpha} = \left\langle \frac{\partial L}{\partial h'},  fW + b \right\rangle, \qquad \frac{\partial L}{\partial W} = \alpha f^\top \frac{\partial L}{\partial h'}$$

- At α = 0 the output equals the model without the linguistic encoder, so an untrained encoder does no harm.
- The gradient of α is generally not 0, so α moves first. After that, $W$ and the letter and sound encoders receive gradients too.
- If $W$ also started at 0, both gradients would be 0 and the encoder could never learn. So $W$ starts with random values.

The sign of α has no meaning, because $W$ can change its sign as well. What matters is the relative size of the addition:

$$r = \frac{\lVert \alpha (fW + b) \rVert}{\lVert h \rVert}$$

In the 50-step test run α was −0.0043 and $r$ was 0.7%. The encoder had started to learn, but its effect was still very small.

### 3.5 From text to a distribution of speech

VITS is a variational autoencoder. The text predicts a normal distribution for each letter, the *prior*:

$$[\mu_i, \log\sigma_i] = \mathrm{Proj}(h'_i), \qquad \mu_i, \sigma_i \in \mathbb{R}^{192}$$

In training, the posterior encoder turns the recording into latent frames $z$, and the flow $F_s$ makes them comparable with the prior:

$$z = \mu_q + \sigma_q \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I), \qquad z_p = F_s(z)$$

**Alignment.** Nobody labels which letter belongs to which moment. Monotonic alignment search finds the best left-to-right path $A$
from frames to letters, by dynamic programming:

$$A = \arg\max_{A' \text{ monotonic}} \sum_{t} \log \mathcal{N}\left(z_{p,t}; \mu_{A'(t)}, \sigma_{A'(t)}^2\right)$$

The duration of a letter is the number of frames on it, $n_i = \sum_t [A(t) = i]$ for the best path. One frame is 16 ms.

### 3.6 Training losses

**Text against recording (KL).** This is summed over the 192 channels $k$ and averaged over the $N$ frames. $\mu_p$ and $\sigma_p$ are the prior values of
the letter aligned to each frame:

$$L_{KL} = \frac{1}{N}\sum_{t=1}^{N}\sum_{k=1}^{192}\left[\log\sigma_{p} - \log\sigma_{q} - \frac{1}{2} + \frac{(z_{p} - \mu_{p})^2}{2\sigma_{p}^2}\right]_{t,k}$$

**Sound quality.** The mel loss compares spectrograms of the generated sound $\hat{y}$ and the recording:

$$L_{mel} = \mathrm{mean}\left(\left|\mathrm{Mel}(y) - \mathrm{Mel}(\hat{y})\right|\right)$$

**Discriminators.** The networks $D_m$ learn to separate real from generated sound, and the generator learns to pass as real:

$$L_{D} = \sum_m \left(\mathrm{mean}\left[(1 - D_m(y))^2\right] + \mathrm{mean}\left[D_m(\hat{y})^2\right]\right)$$

$$L_{gen} = \sum_m \mathrm{mean}\left[(1 - D_m(\hat{y}))^2\right], \qquad L_{fm} = 2\sum_{m,l} \mathrm{mean}\left(\left|D_m^{(l)}(y) - D_m^{(l)}(\hat{y})\right|\right)$$

$D_m^{(l)}$ is the output of layer $l$ of discriminator $m$.

**Durations.** The stochastic duration predictor minimises an upper bound of the negative log-likelihood of the durations, per letter:

$$L_{dur} \geq -\frac{1}{T}\log p\left(n_1 \dots n_T \mid \mathrm{sg}(h'), \mathrm{sg}(s)\right)$$

$\mathrm{sg}$ means *stop gradient*: this loss trains the predictor, but not the linguistic encoder.

**Total for the generator:**

$$L_G = 35L_{mel} + 1.5L_{KL} + L_{dur} + L_{fm} + L_{gen}$$

### 3.7 What teaches the linguistic encoder

In training, the decoder hears the latent frames of the *recording*, not of the text. Mel, feature and generator losses therefore never reach the
text side, and the duration loss is stopped. Only one path is left:

$$\frac{\partial L_G}{\partial \theta_{ling}} = 1.5\frac{\partial L_{KL}}{\partial \theta_{ling}}$$

$\theta_{ling}$ are the parameters of the Kannada linguistic encoder.

The encoder learns only to make the text predict the recorded speech better. So **the validation KL loss is the first number to watch** when comparing S2 with S1.

### 3.8 Speaking

$$n_i = \left\lceil \exp(\ell_i) \right\rceil, \quad \ell \sim \mathrm{DP}(h', s; \text{noise } 0.8)$$

$$z_p = \mu_p + 0.667\sigma_p \odot \epsilon, \qquad \hat{y} = \mathrm{Decoder}\left(F_s^{-1}(z_p), s\right)$$

All frames are generated at once, not one after another, which is why this kind of model is fast.

## 4. How efficient it is

### 4.1 The cost of the Kannada linguistic encoder

| | S1, fine-tuned MMS | S2, HKL model | Difference |
|---|---|---|---|
| Parameters, generator | 39.65 M | 42.37 M | +6.9% |
| Parameters used for speaking | 30.83 M | 33.55 M | +8.8% |
| Model file | 159 MB | 170 MB | +11 MB |
| Training time per step, T4, batch 16 | 1.45 s | 1.55 s | +7% |
| GPU memory in training, T4 | 7.5 GB | 7.7 GB | +0.2 GB |
| Speaking time ÷ audio length, laptop CPU | 0.78 | 0.79 | about the same |

- **The linguistic encoder itself takes about 21 ms per sentence, 0.7% of the speaking time.** Nearly all time goes to the decoder, which is the same in both systems.
- Speaking was measured on 8 test sentences on an Intel i5-8265U laptop, 4 threads, PyTorch 2.16. Below 1.0 is faster than real time.
- Training time is the median of 40 steps on Kaggle. Memory is the highest value of the 40-step runs (S1 on Kaggle, S2 on Colab).

### 4.2 The cost of an experiment

A full run has 6,000 steps. At 1.55 s per step, that is **about 2.6 hours on a T4**, plus validation and saving. This is an estimate; the 800-step
pilot will give the real number. The model fits on a free GPU, because it starts from MMS and needs only 2.71 hours of speech.

### 4.3 Why the cost grows slowly

For a sentence with $T$ letters and $P$ sounds, the linguistic encoder costs

$$O(T^2 d) + O(P d^2) + O(T P d)$$

for the Transformer, the LSTM and the cross-attention. A sentence has tens to a few hundred letters, while the decoder must produce 16,000 samples per
second of speech.

## 5. Comparison with other Kannada models

### 5.1 Published results

The widest comparison we found is on the page of the *Indic Tiny TTS* model (read on 30 December 2026). All models read the same 100 Kannada news sentences, and a speech
recogniser counted the wrong characters (CER, lower is better).

| Model | Parameters | CER |
|---|---|---|
| AI4Bharat IndicF5 | 350.6 M | **0.70%** |
| Kokoro-82M Kannada | 131.4 M | 0.96% |
| Indic Tiny TTS Kannada | 22.5 M | 1.05% |
| AI4Bharat Indic-TTS | 65.6 M | 1.23% |
| AI4Bharat VITS Rasa | 31.3 M | 1.78% |
| SYSPIN VITS Kannada | 29.1 M | 2.13% |
| AI4Bharat Indic Parler-TTS | 937.8 M | 2.30% |
| **MMS Kannada, our starting point** | 29.1 M | 3.31% |
| VITS OpenBible Kannada | 29.1 M | 5.90% |
| HKL-VITS | 33.5 M | **not tested** |

How to read this table:

- It was made by the authors of one of the models and has not been repeated independently.
- CER measures whether speech is *understandable*, not whether it sounds *natural*.
- Our own CER values use another recogniser and other sentences, so they **must not be placed in this table**.

Ratings by listeners exist for two of these models. They come from different tests with different scales, so they cannot be compared with each other:

| Model | Result for Kannada |
|---|---|
| AI4Bharat Indic-TTS (2022) | MOS 3.68 of 5; the human recordings scored 4.11 |
| Indic Parler-TTS | Native speaker score 88.17 ± 2.81% |

### 5.2 Is HKL-VITS the best Kannada model?

**There is no evidence for that, and it must not be claimed.** The model has not been fully trained or compared with the models above. The table also shows two hard
facts:

- **Our starting point is one of the weaker models in that test.** Fine-tuning and the linguistic encoder would have to remove at least two thirds of its errors to reach the best three.
- **It is not the smallest model.** Indic Tiny TTS has 22.5 M parameters.

The larger models also learned from far more speech: IndicF5 from 1,417 hours in 11 languages, Indic Parler-TTS from 1,806 hours. This project uses 2.71 hours.

### 5.3 What is different about HKL-VITS

| Property | HKL-VITS | Why it matters |
|---|---|---|
| Explicit Kannada pronunciation | Rules feed a separate phoneme encoder | Rules can be read, checked and corrected |
| Keeps the pretrained model | Added through a gate that starts at 0 | Starts from working speech |
| Measurable | α can be set to 0 after training | Shows what the trained linguistic encoder contributes |
| Controlled experiment | S1 has the same data, seeds and batches | The difference can be attributed to the linguistic encoder |
| Capacity control | A4 has an encoder of similar size without new information | Separates *knowledge* from *more parameters* |
| Little data and cost | 2.71 hours, one T4 | Others can repeat it |

These are properties of the **design**. They make it a good experiment, but do not prove better speech.

### 5.4 Related ideas

Combining letters and phonemes is **not new**:

- **PnG BERT** (2021) reads both in one pretrained encoder, for English.
- The same paper describes earlier systems that join both embeddings or use attention over both sequences.
- **ReZero** (2020) introduced gates that start at 0.

What this project combines is a **Kannada rule-based G2P, letter-to-sound cross-attention and a zero-start gate on a pretrained VITS model**, tested with controls. In a short search
we found no paper with this combination for Kannada. That search is not enough to write "the first"; a proper literature review is still needed.

### 5.5 A claim that can be defended

Now, before training:

> We add explicit Kannada spelling-to-sound knowledge to a pretrained VITS model through a gated linguistic encoder, and measure when it helps.

Only if the results support it:

> With the same data and training, the HKL model improves on ordinary fine-tuning across three training runs, and the control without linguistic
> information does not show the same gain.

## 6. What must be shown before claiming more

| Claim | Evidence needed |
|---|---|
| The HKL model is better than fine-tuned MMS | S2 better than S1 across all three seeds |
| The gain comes from linguistic knowledge | S2 better than A4 |
| The linguistic encoder is really used | S2 better than S2 with α = 0 |
| It sounds more natural | Listening test with native speakers |
| It is better than another Kannada model | Both models on the same sentences, with the same recogniser and listeners |

**Before the full training on a paid GPU**

1. **Run the 800-step pilot** for S1 and S2. Check the KL loss, α and the speaking speed.
2. **Check the speaking speed.** The test runs spoke 28% (S1) and 38% (S2) faster than the recordings. If this stays, it must be fixed first.
3. **Add other Kannada models to the evaluation**, at least Indic-TTS, SYSPIN VITS and IndicF5. Reviewers will ask for them.
4. **Have the pronunciation gold sets verified** by a native speaker, because the HKL model depends on these rules.
5. **Decide on the final data.** Better and longer recordings may improve quality more than any change to the model. S1 and S2 must both use them.

S2 may turn out equal to or worse than S1. That is also a result, and it must be reported.

## 7. Sources

Model pages were read on 30 December 2026.

1. J. Kim, J. Kong, J. Son. *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech* (VITS). ICML 2021.
2. V. Pratap et al. *Scaling Speech Technology to 1,000+ Languages*. 2023. Model: [facebook/mms-tts-kan](https://huggingface.co/facebook/mms-tts-kan)
3. T. Bachlechner et al. *ReZero is All You Need: Fast Convergence at Large Depth*. UAI 2021 (preprint 2020).
4. Y. Jia et al. [*PnG BERT: Augmented BERT on Phonemes and Graphemes for Neural TTS*](https://arxiv.org/abs/2103.15060). Interspeech 2021.
5. [*Towards Building Text-To-Speech Systems for the Next Billion Users*](https://arxiv.org/abs/2211.09536) (AI4Bharat Indic-TTS), Table 1. 2022.
6. [Indic Tiny TTS: Kannada](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-kannada), section "Other open Kannada models, same test".
7. [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts), model page.
8. [IndicF5](https://huggingface.co/ai4bharat/IndicF5), model page.
9. [SYSPIN VITS Kannada Male](https://huggingface.co/SYSPIN/vits_Kannada_Male), model page.

Our own numbers: [`results/param_counts.json`](../results/param_counts.json), and the Colab and Kaggle test runs of 29 and 30 December 2026 (commit `682bcd4`).
