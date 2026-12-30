# HKL-VITS: Gated Grapheme–Phoneme Fusion for Kannada Speech Synthesis

**HKL-VITS** (Hybrid Kannada Linguistic VITS) is a hybrid Kannada text-to-speech model. It focuses on the hard part of Kannada speech: the relation between how a word is written and how it sounds.
The research question: **does explicit linguistic knowledge make the speech better than ordinary fine-tuning?**

## The idea

- **The problem.** Kannada letters do not always show their sound. The dot `ಂ` is `m` in ಕಂಬ, `n` in ಅಂದ and `ŋ` in ಬೆಂಗಳೂರು.
  The right sound depends on the neighbouring letters. Vowel length, double consonants, ottakshara (conjuncts) and sounds such as ಲ and ಳ must also be kept apart.
- **Built for Kannada.** The pronunciation rules, the 49 sounds, the number words (`1906ರಲ್ಲಿ` → ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ), the pretrained weights, the recordings and the
  test sentences are all Kannada.
- **Our model.** **HKL (Hybrid Kannada Linguistic)** is the complete system. It is hybrid because written Kannada rules and learned neural networks work together:
  **Kannada rules + Kannada linguistic encoder + MMS-VITS**.
- **What is new in it.** The **Kannada linguistic encoder** gives the model the sounds as well as the letters. It learns which sounds belong to which letter.
- **Why VITS.** VITS handles the general task of producing sound. Building on it lets the research concentrate on Kannada pronunciation instead of
  rebuilding a speech generator.
- **How they are connected.** The encoder is added through a learned gate, `alpha`, that starts at 0, so training is stable from the first step.
- **Fair test.** We fine-tune MMS alone (**S1**) and train the HKL model (**S2**) on the same recordings, and compare them.

## The models we compare: the S series

The code, the results and the documents use short names. **S stands for "system"**: one complete version of the text-to-speech model.

| Name | Meaning | Reads letters | Gets Kannada sounds | Trained on our recordings |
|---|---|---|---|---|
| **S0** | **Original MMS**, raw text | Yes | No | No |
| **S0n** | **Original MMS**, with numbers and symbols first written as Kannada words | Yes | No | No |
| **S1** | **Fine-tuned MMS**: the baseline | Yes | No | Yes |
| **S2** | **HKL-VITS**: our complete hybrid model, **the final model of this project** | Yes | **Yes** | Yes |
| **S2-alpha0** | The trained S2 with its Kannada linguistic encoder switched off | Yes | No | Same model as S2 |
| **GT** | The real human recording ("ground truth") | – | – | – |

**Example, ಬೆಂಗಳೂರು:** S1 sees only the letters and must learn from the recordings that `ಂ` sounds like `ŋ` here. S2 also receives the sounds `b e ŋ g a ɭ uː r u`.

**S2 is the final model.** To generate speech, use the `best/` checkpoint of an S2 run. The other systems exist only for comparison.

**The main question is S2 against S1.** Both start from the same public MMS weights and are trained separately, on the same recordings with the same settings. S2 is not
built on a trained S1. The comparison therefore shows what the Kannada linguistic encoder adds.

Names that start with **A** (A1 to A6) are *ablations*: versions of S2 with one part changed, to show whether that part matters. They are listed under [Keywords](#keywords).

## Quick start

This runs the web app on an ordinary computer with a current Python; no GPU is needed:

```bash
git clone -b ravi-changes https://github.com/Ravikumar-Pawar/hkl-vits-kannada-tts
cd hkl-vits-kannada-tts
pip install -r requirements.txt
python run.py                       # then open http://localhost:8080
```

Trained models are not part of the repository. Without one in the `model/` folder, the app speaks with the baseline **S0n** (public MMS weights + our text
normaliser). To hear the HKL model, [train it](#train-with-one-command) and [add it to the app](#use-the-trained-model-in-the-web-app).

To write one sentence to a WAV file instead (`outputs/demo/text.wav`):

```bash
python src/research/hkl/synthesize.py --mms facebook/mms-tts-kan --text "ನಮಸ್ಕಾರ" --out_dir outputs/demo      # baseline S0n
python src/research/hkl/synthesize.py --ckpt model --text "ನಮಸ್ಕಾರ" --out_dir outputs/demo                          # a trained model
```

## Documents, in reading order

| | Document | What you learn | Needed before |
|---|---|---|---|
| 1 | [Concepts](docs/CONCEPTS.md) | The theory from the beginning, without formulas | Nothing |
| 2 | [HKL-VITS explained](docs/MODEL_EXPLAINED.md) | The mathematics, the cost, and other Kannada models | Concepts, basic linear algebra |
| 3 | [Research report and technical documentation](docs/TECHNICAL_DOCUMENTATION.md) | Hypotheses, related work, method, evaluation and limitations | Concepts |
| 4 | [Contributor guide](docs/CONTRIBUTING.md) | How to work on the code: layout, setup, rules and open tasks | Technical documentation |

## Find your way

| I want to… | Go to |
|---|---|
| Try it now | [Quick start](#quick-start) |
| Understand the theory | [Concepts](docs/CONCEPTS.md) |
| Know how the model is built and tested | [Building Model](#building-model) |
| Know what S0, S1 and S2 are | [The models we compare](#the-models-we-compare-the-s-series) |
| Look up any other name or term, such as A1 or CER | [Keywords](#keywords) |
| **Set up a GPU and start training** | [GPU setup and training, step by step](#gpu-setup-and-training-step-by-step) |
| Train everything, on Kaggle for free or on a rented GPU | [Train with one command](#train-with-one-command) |
| Listen to a trained model on your computer | [Web app](#use-the-trained-model-in-the-web-app) |
| Train on my own recordings | [Training on your own dataset](#training-on-your-own-dataset) |
| Fix a problem | [If something goes wrong](#if-something-goes-wrong) |

## Building Model

### How the model turns text into speech

Follow the arrows from left to right. The example is the real output of this code for `ಮನೆ 5 ಇದೆ`.

![Kannada text is normalised, read by the MMS text encoder and the Kannada linguistic encoder, added together, and turned into speech by VITS](assets/model.svg)

The dashed blue frame is the complete **HKL model**. **Blue** = the pretrained MMS model. **Green** = the Kannada linguistic encoder we add. **Grey** = input, text
preparation and output (the same for every trained system).

| Step | In simple words |
|---|---|
| 1. Normaliser | Text has symbols that cannot be read letter by letter, so `5` becomes ಐದು |
| 2. MMS text encoder | The pretrained model turns the letters into numbers that describe the speech |
| 3. Kannada linguistic encoder | Reads the same text twice, as **letters** and as **sounds**, and works out which sounds belong to which letter |
| 4. Add | Its result × `alpha` is added to the MMS result. At the start `alpha` = 0, so the model is exactly MMS |
| 5. VITS | Decides how long to hold each sound (duration predictor), then produces the audio in the chosen speaker's voice (flow + decoder) |

**Trained with the Kannada linguistic encoder, this is S2, our final model. Trained without it, it is S1, the baseline.** Switching the encoder off in a trained S2 does not
give S1; that is S2-alpha0.

### Inside the Kannada linguistic encoder

![The word Bengaluru is read as letters and as sounds, matched by cross-attention, passed through an adapter and a gate, and added to the MMS result](assets/linguistic_encoder.svg)

Each part is explained in [Concepts, section 4](docs/CONCEPTS.md#4-the-idea-the-kannada-linguistic-encoder).

### From recordings to results

![Recordings are split into train, validation and test sets; S1 and S2 are trained, the best checkpoints are chosen, and both are tested](assets/workflow.svg)

### Model size

| System | Generator size |
|---|---|
| S1 | 39.65 M parameters |
| S2 | 42.37 M parameters (Kannada linguistic encoder: 2.72 M) |

### Dataset Preparation

Corpus: OpenSLR-79 Kannada male, 2,214 recordings, 36 speakers, 4.17 h (3.27 h after trimming silence).

1. Convert audio to 16 kHz mono, trim silence and level the loudness.
2. Convert text to Unicode NFC. In training, numbers, dates, currency and abbreviations are expanded to spoken Kannada.
3. Split by speaker with a fixed seed (1234). The split is committed in `manifests/` and is not regenerated.

| Split | Recordings | Speakers | Hours |
|---|---|---|---|
| Train | 1,859 | 36 | 2.71 |
| Validation | 109 | 32 | 0.17 |
| Test | 219 | 33 | 0.36 |

No sentence is shared between splits, also when spaces and punctuation are ignored. For this, 27 recordings were left out of
training because their words match a validation or test sentence (listed in `manifests/split_report.json`).

```bash
# OpenSLR-79 (downloaded, prepared and checked; step 3 of the GPU guide already does this)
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
| Steps / batch size | 6,000 / 16 (about 51 epochs) |
| Optimiser | AdamW, betas 0.8 / 0.99 |
| Learning rate | 2e-5 for MMS, 1e-4 for the Kannada linguistic encoder |
| Loss weights | mel 35, KL 1.5, duration 1, generator 1, feature maps 1, discriminator 3 |
| Precision | fp16 |
| Seeds | 1, 2, 3 for S1 and S2; 1 for the ablations |

Commands: [steps 3 to 5](#gpu-setup-and-training-step-by-step).

### Validation Setup

- Runs every 250 steps (100 in the pilots) on the 109 validation recordings, with the same random noise each time.
- The best checkpoint has the lowest `val_loss_select` = 35 × mel + 1.5 × KL + 1 × duration. It is saved in `best/`, and the
  model after the last step in `last/`. The test set is never used to choose a checkpoint.
- `val_log.csv` records every loss and `alpha`. If `hkl/delta_ratio` in `train_log.csv` stays near 0, the Kannada linguistic encoder has almost no effect.
- 10 validation sentences are synthesised for listening.

The test set is scored after training, in [step 6](#step-6-evaluation).

### Final Result

The evaluation scripts write the scores to `results/tables/RESULTS.md`. Each system is measured as follows:

| System | CER ↓ | MCD ↓ | F0 RMSE ↓ | MOS ↑ |
|---|---|---|---|---|
| Recorded speech | yes | – | – | yes |
| S0 (MMS) | yes | – | – | yes |
| S1 (fine-tuned MMS) | yes | yes | yes | yes |
| S2 (HKL model) | yes | yes | yes | yes |

↓ lower is better, ↑ higher is better. The scores are explained in [Keywords](#scores). MCD and F0 RMSE do not apply to S0,
because it speaks with a different voice from the recordings.

## Keywords

### Systems (the models we compare)

A "system" is one version of the model. All systems speak the same test sentences, so their scores can be compared.

**S = main systems**

| Name | What it is | Trained? | Why we need it |
|---|---|---|---|
| **S0** | The public MMS model, unchanged, given the raw text | No | The starting point |
| **S0n** | S0, but numbers, dates and symbols are first written out as Kannada words | No | Shows what text cleaning alone gives |
| **S1** | MMS fine-tuned on our recordings, without the Kannada linguistic encoder | Yes, 3 times | The baseline to beat |
| **S2** | **The HKL model (HKL-VITS), our final model**: MMS + the Kannada linguistic encoder, fine-tuned together | Yes, 3 times | The main comparison is **S2 against S1** |

**A = ablations.** An ablation changes one part of S2, to show whether that part matters.

| Name | What changes compared with S2 | Question it answers |
|---|---|---|
| **A1** | No sound (phoneme) input, only letters | Do the sounds help? |
| **A2** | No prosody loss. Exists only when configs are made with `--prosody` | Does training on pitch and timing help? |
| **A3** | Letters and sounds are joined simply, without cross-attention | Is cross-attention needed? |
| **A4** | Similar size, but no letters or sounds go into the added encoder | Is it the added input, or just a bigger model? |
| **A5** | The trained S2, given raw text (no new training) | How much does text cleaning matter? |
| **A6** | MMS is frozen; only the Kannada linguistic encoder and the speaker layers learn | Is fine-tuning MMS needed? |
| **S2-alpha0** | The trained S2 with the Kannada linguistic encoder switched off (no new training) | Does S2 rely on the encoder? |

**GT** (ground truth) is the real human recording. It shows the best score a system could be expected to reach.

### Reading a run name

`S2_s1_20261230_audio` = system **S2**, seed **1**, config date **2026-12-30**, setting **audio**. Capital `S` is the system and small `s` is the seed.
`pilot_S2_20261230_audio` is the 800-step pilot of S2, and `trial_S2_audio` is its 600-step trial run.

The **setting** says how much of MMS stays unchanged in training. `audio`: its text encoder and audio encoder. `voice`: all of MMS, so only the new layers learn.

### Model

| Term | Meaning |
|---|---|
| **TTS** | Text-to-speech |
| **VITS** | The neural network design used here; it turns text directly into audio |
| **MMS** | Meta's collection of speech models. We start from its Kannada one, `facebook/mms-tts-kan` |
| **HKL model (HKL-VITS)** | Hybrid Kannada Linguistic: our complete model = Kannada rules + Kannada linguistic encoder + MMS-VITS |
| **Hybrid** | Written language rules and learned neural networks in one model |
| **Kannada linguistic encoder** | The part we add to MMS. It reads the text as letters and as sounds |
| **Front-end** | The rules that prepare the text: normaliser + G2P |
| **Normaliser** | Writes numbers, dates and symbols as words: `250` → ಇನ್ನೂರ ಐವತ್ತು |
| **G2P** | Grapheme-to-phoneme: letters → sounds, ಮನೆ → `m a n e` |
| **Grapheme / phoneme** | A written letter / a spoken sound |
| **Gated grapheme–phoneme fusion** | The core of our method: letters and sounds are joined by cross-attention, and a learned gate (alpha) sets how much of the result is used |
| **Cross-attention** | The layer that lets each letter look up the sounds that belong to it |
| **alpha (α)** | The gate that sets how much the Kannada linguistic encoder is used. It starts at 0 (= plain MMS) and is learned |
| **Backbone** | The original MMS part of the model |
| **Discriminator** | A helper network used only in training; it tries to tell real audio from generated audio |

### Training

| Term | Meaning |
|---|---|
| **Fine-tuning** | Continuing to train an existing model on new data |
| **Train / validation / test** | Data to learn from / to choose the best checkpoint / for the final scores only |
| **Seed** | The number that fixes the randomness. Training S1 and S2 with 3 seeds shows whether a difference is real or luck |
| **Step / batch / epoch** | One update of the model / the clips used in one step / one pass over all training data |
| **Pilot** | A short 800-step run to find problems and measure the cost |
| **Config** | The JSON file with all settings of one run, in `src/research/configs/` |
| **Checkpoint** | A saved model. `best/` = best on validation, `last/` = end of training, `checkpoint-N/` = for resuming |
| **Mel loss** | How far the generated sound is from the recording |
| **KL loss** | How well the text side of the model predicts the speech |
| **Duration loss** | How well the length of each sound is predicted |
| **fp16** | Faster, half-precision calculation on the GPU |
| **Manifest** | A CSV that lists the clips of one split, in `manifests/` |

### Scores

| Score | Meaning | Better |
|---|---|---|
| **CER / WER** | Character / word error rate: a speech recogniser (ASR) writes down the audio, and we count the mistakes | Lower |
| **MCD** | Mel-cepstral distortion: difference in sound quality from the real recording, in dB | Lower |
| **F0 RMSE** | Difference in pitch from the real recording, in cents (100 cents = 1 semitone) | Lower |
| **RTF** | Real-time factor: time to generate ÷ length of the audio. Below 1 is faster than real time | Lower |
| **Speaking rate** | Length of the recording ÷ length of the generated speech. Above 1 is too fast | Close to 1 |
| **MOS** | Mean opinion score: listeners rate naturalness from 1 to 5 | Higher |
| **CMOS** | Listeners compare S2 and S1 directly; above 0 means S2 is better | Higher |

The **test set** is 219 held-out recordings. The **targeted set** is a list of hard sentences (numbers, dates and so on), and the **gold sets**
are correct answers for the front-end. The last two must be checked by a native Kannada speaker before they are scored.

## Train with one command

On a Linux machine with an NVIDIA GPU:

```bash
git clone -b ravi-changes https://github.com/Ravikumar-Pawar/hkl-vits-kannada-tts
cd hkl-vits-kannada-tts
bash train_model.sh pilot      # 800 steps, to check everything first
bash train_model.sh            # trial, then full training of S1 and S2, 6,000 steps each
```

[train_model.sh](train_model.sh) installs everything, prepares the data, trains, evaluates and writes `train_results_<mode>.zip`. If it stops, run the same
command again and it continues from the last checkpoint.

The full training starts with a trial of about half an hour on two GPUs. [scripts/choose_settings.py](scripts/choose_settings.py) then picks the setting with which the
character error rate on the validation sentences stays within 3 points of plain MMS, for both S1 and S2; `audio` is preferred. If neither setting passes, the script stops
before the full training. `PROTECT=audio bash train_model.sh` (or `voice`) skips the trial.

| Command | Trains | Evaluates |
|---|---|---|
| `bash train_model.sh pilot` | S1 and S2, 800 steps | Recordings, S0n, S1, S2, S2-alpha0 |
| `bash train_model.sh trial` | S1 and S2 with the settings `audio` and `voice`, 600 steps each | CER on the validation recordings |
| `bash train_model.sh` | The trial, then S1 and S2 with seed 1, 6,000 steps | Recordings, S0n, S1, S2, S2-alpha0 |
| `bash train_model.sh all` | The trial, then 10 runs: S1 and S2 with 3 seeds, A1, A3, A4, A6 | Recordings and all systems |

With several GPUs, each GPU trains one run at a time.
On a rented machine, start it inside `tmux`, so that it keeps running when you disconnect.

**On Kaggle (free):** import [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb), turn on Internet, choose GPU T4 x2, then **Save Version → Save & Run All**.

## Use the trained model in the web app

The `model/` folder holds one trained model: the weights in `model/model.safetensors` and everything else in `model/config/`. If the folder is empty, the app
uses plain MMS. `scripts/use_model.py` puts a model there and replaces the previous one. From a zip file it takes the HKL model (S2) that finished training last; `--run NAME`
chooses another one. If you trained S2 with several seeds, use the run with the lowest `val_loss_select`, never the best test score. The app needs no GPU and none of the training setup. The app speaks with one fixed voice, the first of the 36 speakers.
In the project folder on your Windows computer:

```powershell
pip install -r requirements.txt                                                            # once
python scripts/use_model.py "$HOME\Downloads\train_results_main.zip"                       # replaces the model in model\
python run.py
```

Open http://localhost:8080. To hear S1 instead, add `--run S1_s1_20261230_audio` to the `use_model.py` command and start the app again.

## GPU setup and training, step by step

`train_model.sh` does steps 3, 5 and 6 below for you. Follow this from an empty GPU machine to the final results. Run every command from the repository folder.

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

Linux (Ubuntu) with one NVIDIA GPU. In the full training on a Tesla T4 (16 GB),
batch size 16 used about 9,700 MiB of GPU memory and 1.2 s per step.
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

### Step 4. Trial and pilot

```bash
bash train_model.sh trial                              # ends with: chosen setting: audio (or voice)
python src/research/configs/make_configs.py --date 20261230 --protect audio --pilot    # write the configs with the chosen setting
bash scripts/train.sh src/research/configs/pilot_S1_20261230_audio.json
bash scripts/train.sh src/research/configs/pilot_S2_20261230_audio.json
```

In a second terminal:

```bash
bash scripts/run_status.sh                             # step, losses, alpha
tail -f results/runs/pilot_S2_20261230_audio/console.log     # live log, with seconds per step
tensorboard --logdir results/runs --port 6006          # curves
```

To open TensorBoard, run `ssh -L 6006:localhost:6006 USER@HOST` on your own computer and go to http://localhost:6006.

Check before you continue:

- [ ] No loss is `nan`, and the validation losses in `val_log.csv` go down.
- [ ] For S2, `hkl/alpha` moves away from 0.
- [ ] `kl_outliers.csv` in the run folder is missing or short. It lists batches with a KL loss above 15 and their worst clip.
- [ ] The validation samples in the run folder sound like Kannada speech.
- [ ] You know the cost: seconds per step × 6,000 ÷ 3,600 = hours per run. The full plan is 10 runs.

### Step 5. Full training

The run names below use the setting `audio`; write `voice` instead if the trial chose it. One command runs all 10 configs. With one GPU they run one after another; with several GPUs, one per GPU.

```bash
nohup bash scripts/run_parallel.sh src/research/configs/S1_s*_20261230_audio.json src/research/configs/S2_s*_20261230_audio.json \
    src/research/configs/A*_20261230_audio.json > launcher.log 2>&1 &
bash scripts/run_status.sh
```

To spend less, train only the main comparison first: `S1_s1_20261230_audio.json` and `S2_s1_20261230_audio.json`.

If the machine stops, run the same command with `RESUME=1`; it continues from the last checkpoint (saved every 1,000 steps)
with the next batch, and skips runs that are already finished:

```bash
RESUME=1 nohup bash scripts/run_parallel.sh <the same configs> > launcher.log 2>&1 &
RESUME=1 bash scripts/train.sh src/research/configs/S2_s1_20261230_audio.json      # a single run
```

Each run is saved in `results/runs/<run>/`: `best/` (use this one), `last/`, `checkpoint-N/`, `train_log.csv`, `val_log.csv`.

### Step 6. Evaluation

```bash
sed -i 's/_DATE"/_20261230_audio"/' src/research/eval/systems.json    # once: tell the evaluation which runs to use
python src/research/eval/run_eval.py                            # synthesis, CER, MCD, F0, tables, figures
cat results/tables/RESULTS.md
```

Runs that do not exist are skipped. The targeted and front-end scores stay empty until a native speaker has verified the gold sets.
The speed (RTF) is measured separately, once per model and device; `make_tables.py` then adds it to the tables:

```bash
python src/research/eval/rtf.py --ckpt results/runs/S2_s1_20261230_audio/best --name S2 --device cuda
python src/research/eval/make_tables.py
```

Listen to the model:

```bash
python src/research/hkl/synthesize.py --ckpt results/runs/S2_s1_20261230_audio/best --text "ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?" --out_dir outputs/demo
HKL_CHECKPOINT=results/runs/S2_s1_20261230_audio/best python run.py   # web demo on port 8080
```

### Step 7. Save the results, then stop the machine

Models and audio are not stored in git. Run this **on your own computer** before deleting the machine:

```bash
rsync -av --exclude 'checkpoint-*' USER@HOST:PATH/hkl-vits-kannada-tts/results/ ./results/
rsync -av USER@HOST:PATH/hkl-vits-kannada-tts/outputs/ ./outputs/
```

Check that `results/runs/<run>/best/` arrived, then stop the machine so it no longer costs money.

## Training on your own dataset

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

## If something goes wrong

| Problem | What to do |
|---|---|
| `CUDA not available` in step 3 | The driver is older than 570: delete `.venv` and run the setup with `CUDA_TAG=cu126` |
| `CUDA out of memory` | In `src/research/configs/base.json` set `per_device_train_batch_size` to 8 and `gradient_accumulation_steps` to 2, then run `python src/research/configs/make_configs.py --date 20261230 --protect audio --pilot`. Use the same setting for every model you compare |
| Loss becomes `nan` | Set `"fp16": false` in `base.json`, regenerate the configs the same way, and restart that run in a clean run folder |
| A run shows `FAILED` | Read the end of `results/runs/<run>/console.log`, fix it, and restart with `RESUME=1` |
| `[skip] ... checkpoint not found` in step 6 | The run is missing, or the `sed` line was not run |
| Disk full | Delete `checkpoint-*` folders of **finished** runs; keep `best/` and `last/` |

## Project layout

| Folder | Contents |
|---|---|
| `src/kannada_frontend/` | Normaliser and G2P |
| `src/research/` | `data/`, `configs/`, `hkl/` (model, training, synthesis), `eval/`, `mos/` (listening test), `gold/` |
| `src/app/` | Web demo |
| `docs/` | All documents except this README: concepts, mathematics, technical documentation, contributor guide |
| `scripts/` | GPU setup, training and status scripts; `use_model.py` for the web app |
| `manifests/` | The fixed data split |
| `tests/` | Automatic tests, run by the GPU setup: `pytest tests -q -p no:warnings` |
| `notebooks/` | Full training on Kaggle |
| `model/` | The one trained model of the web app: weights, and its settings in `config/` |
| `results/`, `outputs/` | Created by training and evaluation |

## Licences

OpenSLR-79 data: CC BY-SA 4.0. The MMS base model is CC BY-NC 4.0 (non-commercial), and models fine-tuned from it inherit this.
