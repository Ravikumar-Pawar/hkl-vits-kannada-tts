# research/hkl: HKL-VITS model, training and synthesis

| File | What |
|---|---|
| `modeling_hkl.py` | `HKLVitsConfig`, `HKLBranch` (grapheme Transformer + phoneme BiLSTM + fusion + gated adapter), `HKLVitsTextEncoder`, `HKLProsodyHead`, `HKLVitsModelForPreTraining` |
| `train_hkl.py` | training script (adapted from finetune-hf-vits `run_vits_finetuning.py`) |
| `synthesize.py` | one synthesizer for all systems (eval pipeline + web app) |
| `monotonic_align.py` | MAS in numba (no C compiler needed; identical output to the Cython kernel, tested) |
| `param_counts.py` | `results/param_counts.json` |

## Architecture (as implemented)

```
h  = MMS text-encoder Transformer output                [B, T, 192]
g  = GraphemeTransformer(MMS token ids)                  [B, T, 256]  2 layers, 4 heads, pre-LN, sinusoidal positions
p  = PhonemeBiLSTM(G2P phone ids)                        [B, P, 256]  2 layers, packed (masked)
f  = LayerNorm(g + CrossAttn(q=g, k=p, v=p, key_padding_mask))       (A3: length-interpolated concat + linear)
h' = h + alpha * W_adapt(f) * mask                       alpha: learnable scalar, init 0
h' -> prior projection (m_p, logs_p) and duration predictor
```

**Deviation from PLAN §P1.4b, decided 2026-11-12.** PLAN asked for `W_adapt` zero-initialised *and* α = 0.
With both at zero, both gradients are zero and the branch can never start learning. Implemented instead:
`W_adapt` keeps its default init and **α = 0** (ReZero gating). Step 0 is still bit-identical to MMS
(tested: max |Δ| ≤ 1e-5 with the same seed), and α receives a non-zero gradient from the first step.

**Injection point:** after the encoder Transformer, before `project` (not at `embed_tokens`, whose
output is multiplied by √192 inside the encoder). The duration predictor detaches its input (l.1096/1192
in `utils/modeling_vits_training.py`), so the duration loss never reaches HKL. The optional prosody head
(`hkl_prosody_aux`) gives HKL a direct per-token duration/F0/energy target, with MAS-aligned targets and loss weight 0.1.

**Speakers:** the 1-speaker MMS-kan checkpoint gets a new 36 × 256 speaker embedding plus speaker-conditioning
layers in the flow, decoder, duration predictor and posterior encoder (`resize_speaker_embeddings`, upstream code).
These conditioning layers start from random init (upstream behaviour). Speaker ids map OpenSLR ids in sorted order (`speaker_map.json`).

## Diff against upstream `run_vits_finetuning.py` (commit 6f3f51f)
- model class → `HKLVitsModelForPreTraining`; the `hkl_*` fields are config/CLI arguments
- dataset: local `load_from_disk(dataset/hf_openslr79)`, audio decoded with soundfile (no torchcodec), text normalised by `kannada_frontend`, phone ids added
- collator: `phoneme_ids`/`phoneme_attention_mask` (+ `f0`/`voiced`/`energy` for the prosody head)
- speaker map sorted, so it is deterministic (upstream iterates a `set`)
- optimizer: two parameter groups (backbone LR, HKL LR × `hkl_lr_multiplier`); A6 freezes the backbone
- validation: on the **val** split (upstream evaluates on train); adds a deterministic full-utterance mel L1 (`val_loss_mel_full`), the checkpoint-selection criterion
- saving: `best/` (lowest `val_loss_mel_full`) and `last/`, weight-norm-free and loadable with `from_pretrained`; `checkpoint-N/` accelerate states for resume
- logs: `train_log.csv`, `val_log.csv` (incl. `hkl/alpha`, `hkl/delta_ratio`), `run_info.json` (git commit, versions, param counts, speaker map), `pip_freeze.txt`, 10 val samples
- removed: wandb, hub push, uroman

## Running (GPU machine)
```
bash scripts/setup_gpu_machine.sh                       # once
bash scripts/train.sh research/configs/pilot_S1_<date>.json
RESUME=1 bash scripts/train.sh <config>                 # continue after an interruption
```
The local 4 GB laptop runs only `research/configs/smoke_local.json` (6 steps on 9 clips): a plumbing test, not a result.
