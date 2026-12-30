# HKL-VITS concepts: the theory from the beginning

This document explains the ideas behind HKL-VITS without formulas. You do not need to know machine learning or Kannada phonetics.

1. [The project in five sentences](#1-the-project-in-five-sentences)
2. [The problem: Kannada letters and sounds](#2-the-problem-kannada-letters-and-sounds)
3. [The starting point: how MMS speaks](#3-the-starting-point-how-mms-speaks)
4. [The idea: the Kannada linguistic encoder](#4-the-idea-the-kannada-linguistic-encoder)
5. [How the model learns](#5-how-the-model-learns)
6. [How we test the idea](#6-how-we-test-the-idea)
7. [Common misunderstandings](#7-common-misunderstandings)
8. [Where the name HKL comes from](#8-where-the-name-hkl-comes-from)
9. [What to read next](#9-what-to-read-next)

## 1. The project in five sentences

1. MMS is a public model that already speaks Kannada, but it reads only the **letters**.
2. Some Kannada letters change their sound with their neighbours, and MMS was never told these rules.
3. Our model, **HKL (Hybrid Kannada Linguistic)**, gets the **sounds** as well: we write the rules down, and an added **Kannada linguistic encoder** learns to use them.
4. HKL is *hybrid* because written language rules and learned neural networks work together in one model.
5. We train the HKL model, and MMS alone, on the same recordings, and measure whether HKL speaks better.

**The answer is not known yet**, because the full training has not been done.

## 2. The problem: Kannada letters and sounds

A written letter is a **grapheme**. A spoken sound is a **phoneme**. In Kannada they are close, but not the same.

### Letters are built from parts

A consonant contains the vowel `a`, unless a sign changes it:

| Written | Sounds | What happened |
|---|---|---|
| ಕ | `k a` | The consonant with its built-in `a` |
| ಕಾ | `k aː` | A sign makes the vowel long (`ː` means long) |
| ಕಿ | `k i` | A sign replaces the vowel |
| ಕ್ | `k` | A sign (virama) removes the vowel |
| ಕ್ಷಮೆ | `k ʂ a m e` | Without its vowel, the first consonant joins the next one |

### One letter can have several sounds

The dot `ಂ` (anusvara) is always written in the same way, but it takes its sound from the next consonant:

| Word | Sounds | `ಂ` becomes |
|---|---|---|
| ಕಂಬ | `k a m b a` | `m` |
| ಅಂದ | `a n d a` | `n` |
| ಹಂಡೆ | `h a ɳ ɖ e` | `ɳ` |
| ಸಂಜೆ | `s a ɲ ɟ e` | `ɲ` |
| ಬೆಂಗಳೂರು | `b e ŋ g a ɭ uː r u` | `ŋ` |

A model that sees only letters must discover this from recordings. With many hours of speech it may succeed. We have 2.71 hours, so it
could help to give it the rule directly. That is the idea this project tests.

All sounds in this document are real outputs of the project's rules.

## 3. The starting point: how MMS speaks

**MMS** is a collection of speech models published by Meta. The Kannada one uses a design called **VITS**, which turns text into sound in one network:

| Step | Question it answers | Part |
|---|---|---|
| 1 | What do these letters mean for the speech? | Text encoder |
| 2 | How long does each one last? | Duration predictor |
| 3 | What are the details of the voice at each moment? | Flow |
| 4 | What does the sound wave look like? | Decoder |

A network can only calculate with numbers. The text encoder therefore gives each letter a list of 192 numbers that describe it *in its
context*. These lists are called **hidden states**. Everything after the encoder depends on them, so this is where the HKL model adds its Kannada knowledge.

Before the text reaches the network, the **normaliser** writes numbers and symbols as words: `5` becomes ಐದು.

## 4. The idea: the Kannada linguistic encoder

The **HKL model** is the complete system, from text to speech:

| Part of the HKL model | Kind | Origin |
|---|---|---|
| Normaliser and G2P | Written rules | Built for Kannada in this project |
| **Kannada linguistic encoder** | Neural network | **New in this project**, trained from scratch |
| MMS-VITS | Neural network | Pretrained by Meta, fine-tuned here |

This section explains the new part, the Kannada linguistic encoder.

![The word Bengaluru is read as letters and as sounds, matched by cross-attention, passed through an adapter and a gate, and added to the MMS result](../assets/linguistic_encoder.svg)

The encoder works beside the MMS text encoder and reads the same text in two ways. Take the word ಬೆಂಗಳೂರು:

### 4.1 Rules produce the sounds

The **G2P** (grapheme-to-phoneme) rules turn ಬೆಂಗಳೂರು into `b e ŋ g a ɭ uː r u`. Nothing is learned here. A person can read, check and correct
every rule.

### 4.2 Two readers

| Reader | Reads | Network | How it works |
|---|---|---|---|
| Letter reader | `ಬ ೆ ಂ ಗ ಳ ೂ ರ ು` | Transformer | Each letter can look at all other letters at once |
| Sound reader | `b e ŋ g a ɭ uː r u` | BiLSTM | Reads the sounds in order, once forwards and once backwards, so each sound knows its neighbours |

### 4.3 Cross-attention matches them

The word has 8 written signs but 9 sounds, so they cannot simply be paired one by one. **Cross-attention** lets each letter ask: *"which of these
sounds are mine?"* We would like it to find this:

| Letter | ಬ + ೆ | ಂ | ಗ | ಳ + ೂ | ರ + ು |
|---|---|---|---|---|---|
| Sounds | `b e` | `ŋ` | `g a` | `ɭ uː` | `r u` |

Nobody gives the model this table. It has to learn the matching in training. Whether it does so is something to check in the trained model.

### 4.4 The gate decides how much to use

The **adapter** converts the result to 192 numbers, the size MMS uses. Then it is multiplied by one learned number, the gate **alpha (α)**, and added:

> **new hidden state = MMS hidden state + α × linguistic result**

Think of α as a volume knob for the Kannada linguistic encoder:

- **At the start, α = 0.** The new encoder is silent and the text encoder works exactly as in MMS. An untrained part cannot damage it.
- **In training, α can move away from 0**, up or down, if that makes the model fit the recordings better.
- **After training, we can set α back to 0** and hear what the trained model does without the new encoder.

Only the size of the addition matters. A negative α is not worse than a positive one.

## 5. How the model learns

### Fine-tuning

We do not start from nothing. **Fine-tuning** continues the training of MMS on our recordings, in small steps. The Kannada linguistic encoder is new, so it
learns with larger steps.

### Losses: measuring the mistakes

A **loss** is a number that says how wrong the model is. Training changes the model to make it smaller.

| Loss | Question |
|---|---|
| **KL** | Did the text side predict the recorded speech well? |
| **Mel** | Does the generated sound match the recording? |
| **Duration** | Are the lengths of the sounds right? |
| **Discriminator losses** | Can a second network tell our sound from a real recording? |

### Only the KL loss teaches the linguistic encoder

During training, the decoder practises on information taken from the *recording*, not from the text. The mel and discriminator losses
therefore improve the voice, but never reach the text side. The duration loss is cut off from it by design.

Only the **KL loss** connects text and recording, so only this loss teaches the linguistic encoder. To see whether it is helping, look first at the
validation KL loss, not at the mel loss.

## 6. How we test the idea

If we only trained the HKL model and it sounded good, we would not know why. Perhaps the fine-tuning alone did it. So we compare systems that differ in one thing:

| Comparison | Question |
|---|---|
| **S2** (the HKL model) against **S1** (MMS alone, fine-tuned) | Does the HKL model speak better? **This is the main question** |
| **S2** against **A4** (similar size, no Kannada information) | Is it the knowledge, or only a bigger model? |
| **S2** against **S2-alpha0** (linguistic encoder switched off) | Does the trained model really use the encoder? |

S1 and S2 get the same recordings, the same text cleaning, the same settings and the same order of clips.

Training also contains chance. We train S1 and S2 three times each, with different **seeds**. If S2 wins only once, it may be luck.

We measure with a speech recogniser (how many characters does it get wrong?), with comparisons to the recordings, and with human listeners.
The other systems and all scores are explained in the [README keywords](../README.md#keywords).

## 7. Common misunderstandings

| It is easy to think… | In fact… |
|---|---|
| HKL is only the added part | HKL is the complete hybrid model of 42.37 M parameters. The Kannada linguistic encoder is 2.72 M of them |
| We built the whole HKL model from scratch | The speech generator comes from MMS-VITS. Our part is the Kannada rules, the linguistic encoder and the way they are connected |
| The HKL model learned Kannada from our data | MMS already spoke Kannada. We adapt it and add knowledge |
| The linguistic encoder makes numbers readable | The normaliser does that, and S1 has it too. The encoder adds the *sounds* and the matching |
| If α moves away from 0, HKL works | It shows that the linguistic encoder is active. Only the comparison with S1 shows whether it helps |
| Combining letters and sounds is new | Others have done it. Our combination and the controlled test for Kannada are the contribution |
| The test runs show how good the model is | They had only 40 to 50 steps and prove only that the program works |

## 8. Where the name HKL comes from

The name first appears in the project's initial report of **22 June 2026**: [HKL-VITS, Part 1](https://github.com/Ravikumar-Pawar/hkl-vits-kannada-tts/blob/c36904a101d5afbbe77c4b489b14957ed1d0c1a9/docs/report/part1.md).
There it stands for *Hybrid Kannada Linguistic Enhanced VITS*. The project now uses the shorter form **Hybrid Kannada Linguistic VITS**, because
"enhanced" would claim a result that has not been measured yet.

That report already has the central idea: Kannada pronunciation has rules that can be modelled explicitly, using a letter Transformer, a sound
BiLSTM and attention between them. The current version connects this design to the speech generator, trains it on real speech and
tests it. The [technical documentation](TECHNICAL_DOCUMENTATION.md#11-how-the-project-developed) lists what changed.

The early reports explain the first idea. Do not use their scores: they do not measure the HKL model.

## 9. What to read next

| You want… | Read |
|---|---|
| The formulas, the cost and other Kannada models | [HKL-VITS explained](MODEL_EXPLAINED.md) |
| How data, training and evaluation are implemented | [Technical documentation](TECHNICAL_DOCUMENTATION.md) |
| To train the model | [README](../README.md#train-with-one-command) |
| To work on the code | [Contributor guide](CONTRIBUTING.md) |
