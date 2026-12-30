#!/usr/bin/env python
# coding=utf-8
"""HKL-VITS / MMS fine-tuning on OpenSLR-79 Kannada (PLAN.md §P1.4d, §P1.9).

Adapted from finetune-hf-vits/run_vits_finetuning.py (Apache-2.0, ylacombe, commit 6f3f51f).
What changed (search for "HKL:" in this file):
  * model = research.hkl.modeling_hkl.HKLVitsModelForPreTraining (hkl_* fields in the JSON config);
  * dataset = local DatasetDict from src/research/data/export_hf.py (audio decoded with soundfile, no torchcodec);
  * text goes through kannada_frontend.KannadaNormalizer, phoneme ids through KannadaG2P + PhonemeTokenizer;
  * speaker ids are mapped deterministically (sorted), speaker embeddings added to the 1-speaker MMS checkpoint;
  * optional prosody auxiliary loss (pyworld F0 + energy targets, MAS-aligned);
  * HKL parameters get their own learning-rate multiplier; optional frozen backbone (A6);
  * validation on the *val* split with fixed noise; best checkpoint = lowest val_loss_select, the weighted
    full-utterance mel + KL + duration loss (mel alone never sees the text encoder, so it cannot rank HKL);
  * the discriminator is frozen during the generator step, so generator gradients cannot leak into it;
  * the clip order depends only on the seed and the epoch: every system sees the same batches, and a resumed
    run continues with the next batch; starting a finished run again does nothing;
  * batches with an unusually high KL loss are written to kl_outliers.csv with their worst clip;
  * CSV logs, run_info.json (git commit, pip freeze, front-end version, param counts), 10 val samples;
  * no wandb / hub push / uroman.

Usage:
    accelerate launch src/research/hkl/train_hkl.py src/research/configs/S2_s1.json
    python src/research/hkl/train_hkl.py src/research/configs/S2_s1.json          # single GPU, no accelerate CLI
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parents[2]
REPO = SRC.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO / "third_party" / "finetune-hf-vits"))

import datasets  # noqa: E402
import transformers  # noqa: E402
from accelerate import Accelerator, DistributedDataParallelKwargs, skip_first_batches  # noqa: E402
from accelerate.utils import ProjectConfiguration, set_seed  # noqa: E402
from datasets import Audio, DatasetDict, load_from_disk  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402
from transformers import AutoTokenizer, HfArgumentParser, TrainingArguments  # noqa: E402
from transformers.trainer_pt_utils import get_length_grouped_indices  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from kannada_frontend import FRONTEND_VERSION, KannadaG2P, KannadaNormalizer, PhonemeTokenizer  # noqa: E402
from research.hkl.modeling_hkl import HKL_DEFAULTS, HKLVitsConfig, HKLVitsModelForPreTraining, count_parameters  # noqa: E402
from research.hkl.monotonic_align import BACKEND as MAS_BACKEND, maximum_path  # noqa: E402
from utils import VitsDiscriminator, VitsFeatureExtractor, slice_segments  # noqa: E402

logger = logging.getLogger(__name__)


# ============================================================================= arguments
@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "converted MMS checkpoint (P1.4a) or a trained HKL checkpoint"})
    cache_dir: Optional[str] = None
    speaker_embedding_size: int = 256
    override_speaker_embeddings: bool = True
    hkl_lr_multiplier: float = field(default=5.0, metadata={"help": "LR multiplier for the HKL branch + prosody head"})
    text_encoder_lr_multiplier: float = field(default=1.0, metadata={"help": "LR multiplier for the MMS text encoder; 0 = frozen"})
    freeze_posterior_encoder: bool = field(default=False, metadata={"help": "keep the MMS audio (posterior) encoder unchanged"})
    speaker_lr_multiplier: float = field(default=1.0, metadata={"help": "LR multiplier for the new speaker embedding + conditioning layers"})
    layerdrop: float = field(default=0.0, metadata={"help": "chance to skip a whole text-encoder layer in a training step. "
                                                    "The MMS config has 0.1, which makes the KL loss jump; VITS itself has none"})
    # HKL: every hkl_* field of HKLVitsConfig can be set here (see HKL_DEFAULTS)
    hkl_enabled: bool = HKL_DEFAULTS["hkl_enabled"]
    hkl_hidden: int = HKL_DEFAULTS["hkl_hidden"]
    hkl_grapheme_layers: int = HKL_DEFAULTS["hkl_grapheme_layers"]
    hkl_heads: int = HKL_DEFAULTS["hkl_heads"]
    hkl_phoneme_lstm_layers: int = HKL_DEFAULTS["hkl_phoneme_lstm_layers"]
    hkl_dropout: float = HKL_DEFAULTS["hkl_dropout"]
    hkl_use_phoneme_branch: bool = HKL_DEFAULTS["hkl_use_phoneme_branch"]
    hkl_fusion: str = HKL_DEFAULTS["hkl_fusion"]
    hkl_input: str = HKL_DEFAULTS["hkl_input"]
    hkl_inject: str = HKL_DEFAULTS["hkl_inject"]
    hkl_alpha_init: float = HKL_DEFAULTS["hkl_alpha_init"]
    hkl_freeze_backbone: bool = HKL_DEFAULTS["hkl_freeze_backbone"]
    hkl_prosody_aux: bool = HKL_DEFAULTS["hkl_prosody_aux"]
    hkl_prosody_weight: float = HKL_DEFAULTS["hkl_prosody_weight"]

    def hkl_config_overrides(self, phoneme_vocab_size: int) -> dict:
        d = {k: getattr(self, k) for k in HKL_DEFAULTS if hasattr(self, k)}
        d["hkl_phoneme_vocab_size"] = phoneme_vocab_size
        d["frontend_version"] = FRONTEND_VERSION
        return d


@dataclass
class DataTrainingArguments:
    dataset_dir: str = field(default=str(REPO / "dataset" / "hf_openslr79"), metadata={"help": "export_hf.py output"})
    train_split_name: str = "train"
    eval_split_name: str = "val"
    text_column_name: str = "text_clean"
    speaker_id_column_name: Optional[str] = "speaker_id"
    apply_normalizer: bool = field(default=True, metadata={"help": "run kannada_frontend normalizer on the text"})
    max_duration_in_seconds: float = 20.0
    min_duration_in_seconds: float = 0.5
    max_tokens_length: int = 500
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    preprocessing_num_workers: Optional[int] = None
    preprocessing_only: bool = False
    full_generation_sample_text: str = "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಧ್ವನಿ ಸಂಶ್ಲೇಷಣೆಯ ಪರೀಕ್ಷೆ."
    num_val_samples_to_save: int = 10
    run_id: Optional[str] = field(default=None, metadata={"help": "e.g. S2_s1_20261124; defaults to output_dir name"})


@dataclass
class VITSTrainingArguments(TrainingArguments):
    do_step_schedule_per_epoch: bool = True
    lr_decay: float = 0.999875
    weight_duration: float = 1.0
    weight_kl: float = 1.5
    weight_mel: float = 35.0
    weight_disc: float = 3.0
    weight_gen: float = 1.0
    weight_fmaps: float = 1.0
    val_cer: bool = field(default=False, metadata={"help": "also speak the validation sentences and measure CER with the MMS recogniser"})
    weight_val_cer: float = field(default=20.0, metadata={"help": "weight of the validation CER (0..1) in val_loss_select"})
    project_name: str = "hkl_vits"


# ============================================================================= data
def decode_audio(example_audio: dict) -> np.ndarray:
    import soundfile as sf

    if example_audio.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(example_audio["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(example_audio["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32), sr


def f0_and_energy(wav: np.ndarray, sr: int, hop: int, n_frames: int, spec: np.ndarray):
    """Per-frame log-F0 (0 where unvoiced), voiced flag and log-energy, all of length n_frames."""
    import pyworld as pw

    x = wav.astype(np.float64)
    frame_period = 1000.0 * hop / sr
    f0, t = pw.dio(x, sr, frame_period=frame_period, f0_floor=60.0, f0_ceil=400.0)
    f0 = pw.stonemask(x, f0, t, sr)
    voiced = (f0 > 0).astype(np.float32)
    logf0 = np.where(f0 > 0, np.log(np.maximum(f0, 1e-5)), 0.0).astype(np.float32)

    def fit(a):
        if len(a) >= n_frames:
            return a[:n_frames]
        return np.pad(a, (0, n_frames - len(a)))

    energy = np.log(np.sqrt((spec.astype(np.float32) ** 2).sum(axis=0)) + 1e-5).astype(np.float32)  # spec: [bins, frames]
    return fit(logf0), fit(voiced), fit(energy)


@dataclass
class DataCollatorHKL:
    tokenizer: Any
    feature_extractor: Any
    phoneme_pad_id: int = 0
    with_prosody: bool = False

    def _pad_1d(self, seqs: List[np.ndarray], value: float = 0.0, dtype=torch.float32):
        L = max(len(s) for s in seqs)
        out = torch.full((len(seqs), L), value, dtype=dtype)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.as_tensor(s, dtype=dtype)
            mask[i, : len(s)] = 1
        return out, mask

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad([{"input_ids": f["input_ids"]} for f in features], return_tensors="pt",
                                   return_attention_mask=True)
        # HKL: phoneme ids
        pid, pmask = self._pad_1d([np.asarray(f["phoneme_ids"], dtype=np.int64) for f in features],
                                  value=self.phoneme_pad_id, dtype=torch.long)
        batch["phoneme_ids"], batch["phoneme_attention_mask"] = pid, pmask
        # waveform [B, T, 1] like upstream
        wav, _ = self._pad_1d([np.asarray(f["waveform"], dtype=np.float32) for f in features])
        batch["waveform"] = wav.unsqueeze(-1)
        # spectrogram labels [B, bins, F] + mask
        labels = [np.asarray(f["labels"], dtype=np.float32) for f in features]   # [bins, F]
        F_ = max(l.shape[1] for l in labels)
        lab = torch.zeros(len(labels), labels[0].shape[0], F_)
        lmask = torch.zeros(len(labels), F_, dtype=torch.long)
        for i, l in enumerate(labels):
            lab[i, :, : l.shape[1]] = torch.from_numpy(l); lmask[i, : l.shape[1]] = 1
        batch["labels"], batch["labels_attention_mask"] = lab, lmask
        mels = [np.asarray(f["mel_scaled_input_features"], dtype=np.float32) for f in features]  # [80, F]
        mel = torch.zeros(len(mels), mels[0].shape[0], F_)
        for i, m in enumerate(mels):
            mel[i, :, : m.shape[1]] = torch.from_numpy(m[:, :F_])
        batch["mel_scaled_input_features"] = mel
        batch["speaker_id"] = torch.tensor([int(f["speaker_id"]) for f in features]) if "speaker_id" in features[0] else None
        if self.with_prosody:
            for key in ("f0", "voiced", "energy"):
                t, _ = self._pad_1d([np.asarray(f[key], dtype=np.float32) for f in features])
                batch[key] = t
        batch["ids"] = [f["id"] for f in features]
        return batch


class EpochSampler(torch.utils.data.Sampler):
    """Shuffled order that depends only on (seed, epoch), with clips of similar length together if lengths are given.

    The global random state is not used: it differs between systems (HKL has extra layers to initialise)
    and between a resumed and an uninterrupted run.
    """

    def __init__(self, n: int, seed: int, batch_size: int = 1, lengths: Optional[List[int]] = None):
        self.n, self.seed, self.batch_size, self.lengths, self.epoch = n, seed, batch_size, lengths, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        if self.lengths is None:
            return iter(torch.randperm(self.n, generator=g).tolist())
        return iter(get_length_grouped_indices(self.lengths, self.batch_size, generator=g))


# ============================================================================= losses (from upstream)
def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    real_losses = 0
    generated_losses = 0
    for disc_real, disc_generated in zip(disc_real_outputs, disc_generated_outputs):
        real_loss = torch.mean((1 - disc_real) ** 2)
        generated_loss = torch.mean(disc_generated**2)
        loss += real_loss + generated_loss
        real_losses += real_loss
        generated_losses += generated_loss
    return loss, real_losses, generated_losses


def feature_loss(feature_maps_real, feature_maps_generated):
    loss = 0
    for feature_map_real, feature_map_generated in zip(feature_maps_real, feature_maps_generated):
        for real, generated in zip(feature_map_real, feature_map_generated):
            real = real.detach()
            loss += torch.mean(torch.abs(real - generated))
    return loss * 2


def generator_loss(disc_outputs):
    total_loss = 0
    gen_losses = []
    for disc_output in disc_outputs:
        disc_output = disc_output
        loss = torch.mean((1 - disc_output) ** 2)
        gen_losses.append(loss)
        total_loss += loss
    return total_loss, gen_losses


def kl_loss(prior_latents, posterior_log_variance, prior_means, prior_log_variance, labels_mask):
    kl = prior_log_variance - posterior_log_variance - 0.5
    kl += 0.5 * ((prior_latents - prior_means) ** 2) * torch.exp(-2.0 * prior_log_variance)
    kl = torch.sum(kl * labels_mask)
    loss = kl / torch.sum(labels_mask)
    return loss


KL_OUTLIER = 15.0  # normal batches are at about 8 when training starts and 4 soon after


def kl_per_clip(prior_latents, posterior_log_variance, prior_means, prior_log_variance, labels_mask):
    """kl_loss of every clip in the batch on its own [B]."""
    with torch.no_grad():
        return torch.stack([kl_loss(*(t[i: i + 1].float() for t in (prior_latents, posterior_log_variance, prior_means,
                                                                    prior_log_variance, labels_mask)))
                            for i in range(prior_latents.size(0))])


# ============================================================================= helpers
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def pip_freeze() -> str:
    try:
        return subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    except Exception:
        return ""


class CsvLogger:
    def __init__(self, path: Path, enabled: bool):
        self.path, self.enabled, self._fields = path, enabled, None

    def log(self, row: dict) -> None:
        if not self.enabled:
            return
        new = not self.path.exists()
        if self._fields is None:
            self._fields = list(row.keys())
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def drop_rows_after(path: Path, step: int) -> None:
    """Remove log rows of steps that are about to be trained again (the run stopped after its last checkpoint)."""
    if not path.exists():
        return
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    keep = [r for r in rows if int(r["step"]) <= step]
    if len(keep) == len(rows):
        return
    if not keep:
        path.unlink()
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)


def is_finished(out_dir: Path, max_steps: int) -> bool:
    info = out_dir / "run_info.json"
    if max_steps <= 0 or not info.exists() or not (out_dir / "last").is_dir():
        return False
    return json.loads(info.read_text(encoding="utf-8")).get("final_step", -1) >= max_steps


def save_training_state(accelerator: Accelerator, path: Path) -> None:
    """Full state for resuming (weights, optimizers, schedulers, RNG).

    Not safetensors: on a GPU the HKL BiLSTM keeps all its weights in one memory block. accelerate takes
    those for copies of one tensor, drops all but one when saving, and then fails to load the checkpoint.
    """
    accelerator.save_state(str(path), safe_serialization=False)


def save_checkpoint(accelerator: Accelerator, out_dir: Path, step: int, keep: Optional[int]) -> None:
    """Write checkpoint-<step>, then delete the older ones beyond ``keep``.

    It gets its name only when it is complete, so a run that stops while saving still has a checkpoint to continue from.
    """
    partial, final = out_dir / f"saving-{step}", out_dir / f"checkpoint-{step}"
    if accelerator.is_main_process:
        for d in out_dir.glob("saving-*"):
            shutil.rmtree(d)
    accelerator.wait_for_everyone()
    save_training_state(accelerator, partial)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if final.exists():
            shutil.rmtree(final)
        partial.rename(final)
        checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
        for d in checkpoints[:-keep] if keep else []:
            shutil.rmtree(d, ignore_errors=True)
    accelerator.wait_for_everyone()


@contextmanager
def keep_random_state():
    """Restore the random state afterwards. NumPy too: the text encoder draws from it, even in eval mode."""
    state = np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        np.random.set_state(state)


def generator_param_groups(model, lr: float, hkl_mult: float, text_mult: float, speaker_mult: float) -> list[dict]:
    """Trainable generator parameters, each in exactly one group with its own learning rate."""
    named = {"hkl": (model.hkl_parameters(), hkl_mult), "speaker": (model.speaker_parameters(), speaker_mult),
             "text_encoder": (model.text_encoder.backbone_parameters(), text_mult)}
    groups, taken = [], set()
    for name, (params, mult) in named.items():
        params = [p for p in params if p.requires_grad]
        taken.update(id(p) for p in params)
        if params:
            groups.append({"params": params, "lr": lr * mult, "name": name})
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in taken]
    if rest:
        groups.insert(0, {"params": rest, "lr": lr, "name": "backbone"})
    return groups


def export_inference_checkpoint(model, discriminator, out_dir: Path, extra: dict) -> None:
    """Save a weight-norm-free copy of the generator (+discriminator) that from_pretrained() can load.

    Modules with torch.nn.utils.weight_norm hooks cannot be deep-copied, so a fresh CPU model is
    built from the config, the same weight norms are applied (to match parameter names), the live
    state dict is loaded, and the norms are removed before saving.
    """
    gen_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    disc_state = {k: v.detach().cpu().clone() for k, v in discriminator.state_dict().items()}
    with keep_random_state():  # the throw-away initial weights must not change the training noise
        m = HKLVitsModelForPreTraining(model.config).cpu().float()
    m.decoder.apply_weight_norm()
    for flow in m.flow.flows:
        torch.nn.utils.weight_norm(flow.conv_pre)
        torch.nn.utils.weight_norm(flow.conv_post)
    d = m.discriminator
    for disc in d.discriminators:
        disc.apply_weight_norm()
    missing, unexpected = m.load_state_dict({**gen_state, **{f"discriminator.{k}": v for k, v in disc_state.items()}}, strict=False)
    missing = [k for k in missing if not k.endswith(".attn.bias")]
    if missing or unexpected:
        raise RuntimeError(f"export mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for disc in d.discriminators:
        disc.remove_weight_norm()
    m.decoder.remove_weight_norm()
    for flow in m.flow.flows:
        torch.nn.utils.remove_weight_norm(flow.conv_pre)
        torch.nn.utils.remove_weight_norm(flow.conv_post)
    out_dir.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out_dir, safe_serialization=True)
    (out_dir / "checkpoint_info.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    del m, d, gen_state, disc_state


# ============================================================================= main
def main() -> None:
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, VITSTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        config_path = os.path.abspath(sys.argv[1])
        cfg_dict = json.loads(Path(config_path).read_text(encoding="utf-8"))
        cfg_dict = {k: v for k, v in cfg_dict.items() if not k.startswith("_")}  # "_comment" keys
        model_args, data_args, training_args = parser.parse_dict(cfg_dict)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        config_path = None

    t_start = time.time()
    out_dir = Path(training_args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = data_args.run_id or out_dir.name

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "train.log", encoding="utf-8")])
    logger.setLevel(logging.INFO)
    logger.info("run_id=%s  MAS backend=%s  front-end=%s", run_id, MAS_BACKEND, FRONTEND_VERSION)
    logger.info("Training/evaluation parameters %s", training_args)

    if not torch.cuda.is_available():
        logger.warning("CUDA is not available. Training VITS on CPU is impractically slow (PLAN §0.3).")

    last_checkpoint = None
    if out_dir.is_dir() and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(str(out_dir))
        if not data_args.preprocessing_only and is_finished(out_dir, training_args.max_steps):
            logger.info("***** %s is already finished (%d steps), nothing to do *****", run_id, training_args.max_steps)
            return
    set_seed(training_args.seed)

    # ---------------------------------------------------------------- dataset
    raw: DatasetDict = load_from_disk(data_args.dataset_dir)
    raw = raw.cast_column("audio", Audio(decode=False))  # HKL: decode with soundfile ourselves
    raw_datasets = DatasetDict()
    if training_args.do_train:
        raw_datasets["train"] = raw[data_args.train_split_name]
    if training_args.do_eval:
        raw_datasets["eval"] = raw[data_args.eval_split_name]
    if data_args.max_train_samples is not None and "train" in raw_datasets:
        raw_datasets["train"] = raw_datasets["train"].select(range(data_args.max_train_samples))
    if data_args.max_eval_samples is not None and "eval" in raw_datasets:
        raw_datasets["eval"] = raw_datasets["eval"].select(range(data_args.max_eval_samples))

    # ---------------------------------------------------------------- front-end + tokenizers
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir, verbose=False)
    feature_extractor = VitsFeatureExtractor.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)
    normalizer = KannadaNormalizer()
    g2p = KannadaG2P()
    phoneme_tokenizer = PhonemeTokenizer()
    hkl_overrides = model_args.hkl_config_overrides(phoneme_tokenizer.vocab_size)
    config = HKLVitsConfig.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)
    for k, v in hkl_overrides.items():
        setattr(config, k, v)
    config.layerdrop = model_args.layerdrop
    with_prosody = bool(config.hkl_enabled and config.hkl_prosody_aux)

    # speaker map (HKL: sorted => deterministic across runs)
    speaker_col = data_args.speaker_id_column_name
    speaker_id_dict: dict[int, int] = {}
    speaker_names: dict[str, int] = {}
    new_num_speakers = 0
    if speaker_col is not None and training_args.do_train:
        uniq = sorted(set(int(s) for s in raw_datasets["train"][speaker_col]))
        speaker_id_dict = {s: i for i, s in enumerate(uniq)}
        new_num_speakers = len(speaker_id_dict)
        # saved with the run: original speaker name -> embedding index, which is what synthesis looks up
        name_col = "speaker" if "speaker" in raw_datasets["train"].column_names else speaker_col
        speaker_names = {str(n): speaker_id_dict[int(s)]
                         for n, s in zip(raw_datasets["train"][name_col], raw_datasets["train"][speaker_col])}
        unseen = set(int(s) for s in raw_datasets["eval"][speaker_col]) - set(uniq) if "eval" in raw_datasets else set()
        if unseen and new_num_speakers > 1:
            msg = f"{len(unseen)} validation speaker(s) have no training clips: {sorted(unseen)[:10]}"
            if data_args.max_train_samples is None:
                raise ValueError(msg)
            logger.warning("%s (max_train_samples is set; they are validated as speaker 0)", msg)

    sampling_rate = feature_extractor.sampling_rate
    hop = feature_extractor.hop_length
    max_len = int(data_args.max_duration_in_seconds * sampling_rate)
    min_len = int(data_args.min_duration_in_seconds * sampling_rate)
    max_tokens_length = data_args.max_tokens_length
    text_col = data_args.text_column_name
    apply_norm = data_args.apply_normalizer

    def prepare_dataset(batch):
        wav, sr = decode_audio(batch["audio"])
        if sr != sampling_rate:
            raise ValueError(f"expected {sampling_rate} Hz audio, got {sr}")
        audio_inputs = feature_extractor(wav, sampling_rate=sr, return_attention_mask=False, do_normalize=False)
        spec = np.asarray(audio_inputs.get("input_features")[0], dtype=np.float32)                  # [bins, F]
        batch["labels"] = spec
        batch["mel_scaled_input_features"] = np.asarray(audio_inputs.get("mel_scaled_input_features")[0], dtype=np.float32)
        text = batch[text_col]
        text = normalizer.normalize(text) if apply_norm else text
        batch["normalized_text"] = text
        batch["input_ids"] = tokenizer(text, return_attention_mask=False)["input_ids"][: max_tokens_length + 1]
        ph = phoneme_tokenizer.encode(g2p.text_to_phones(text))
        batch["phoneme_ids"] = ph if ph else [phoneme_tokenizer.unk_id]
        batch["waveform"] = wav
        batch["waveform_input_length"] = len(wav)
        batch["tokens_input_length"] = len(batch["input_ids"])
        if speaker_col is not None and new_num_speakers > 1:
            batch["speaker_id"] = speaker_id_dict.get(int(batch[speaker_col]), 0)
        if with_prosody:
            f0, voiced, energy = f0_and_energy(wav, sr, hop, spec.shape[1], spec)
            batch["f0"], batch["voiced"], batch["energy"] = f0, voiced, energy
        return batch

    def in_length_range(audio, text):
        n = audio.get("bytes")
        length = (len(n) - 44) // 2 if n is not None else max_len - 1  # 16-bit PCM wav bytes
        return min_len < length < max_len and text is not None

    with training_args.main_process_first(desc="filter + preprocess"):
        vectorized = raw_datasets.filter(in_length_range, input_columns=["audio", text_col],
                                         num_proc=data_args.preprocessing_num_workers)
        remove_cols = [c for c in next(iter(raw_datasets.values())).column_names if c not in ("id", speaker_col)]
        vectorized = vectorized.map(prepare_dataset, remove_columns=remove_cols,
                                    num_proc=data_args.preprocessing_num_workers, desc="preprocess")
        vectorized = vectorized.filter(lambda x: x < max_tokens_length, input_columns=["tokens_input_length"],
                                       num_proc=data_args.preprocessing_num_workers)
    if data_args.preprocessing_only:
        logger.info("preprocessing done: %s", {k: len(v) for k, v in vectorized.items()})
        return

    # ---------------------------------------------------------------- model
    model = HKLVitsModelForPreTraining.from_pretrained(model_args.model_name_or_path, config=config,
                                                       cache_dir=model_args.cache_dir)
    with training_args.main_process_first(desc="apply_weight_norm"):
        model.decoder.apply_weight_norm()
        for flow in model.flow.flows:
            torch.nn.utils.weight_norm(flow.conv_pre)
            torch.nn.utils.weight_norm(flow.conv_post)
        if model_args.override_speaker_embeddings and speaker_col is not None and new_num_speakers > 1 \
                and new_num_speakers != config.num_speakers:
            logger.info("Resizing speaker embeddings %d -> %d (dim %d)", config.num_speakers, new_num_speakers,
                        model_args.speaker_embedding_size)
            model.resize_speaker_embeddings(new_num_speakers, model_args.speaker_embedding_size)
    if config.hkl_freeze_backbone:
        model.freeze_backbone()
        logger.info("Backbone frozen; only HKL and speaker-conditioning parameters train (A6 setting)")
    if model_args.text_encoder_lr_multiplier == 0:
        model.text_encoder.freeze_backbone()
        logger.info("MMS text encoder frozen")
    if model_args.freeze_posterior_encoder:
        model.freeze_posterior_encoder()
        logger.info("MMS posterior encoder frozen")

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    param_counts = count_parameters(model)
    logger.info("parameter counts: %s", param_counts)

    # save configs / provenance
    if training_args.local_rank in (-1, 0):
        feature_extractor.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        model.config.save_pretrained(out_dir)
        phoneme_tokenizer.save(out_dir / "phoneme_tokenizer.json")
        (out_dir / "speaker_map.json").write_text(json.dumps(speaker_names, indent=1, ensure_ascii=False), encoding="utf-8")
        if config_path:
            shutil.copy(config_path, out_dir / "train_config.json")
        (out_dir / "pip_freeze.txt").write_text(pip_freeze(), encoding="utf-8")
        (out_dir / "run_info.json").write_text(json.dumps({
            "run_id": run_id, "git_commit": git_commit(), "frontend_version": FRONTEND_VERSION,
            "mas_backend": MAS_BACKEND, "torch": torch.__version__, "transformers": transformers.__version__,
            "datasets": datasets.__version__, "param_counts": param_counts, "hkl_config": hkl_overrides, "layerdrop": config.layerdrop,
            "n_train": len(vectorized.get("train", [])), "n_eval": len(vectorized.get("eval", [])),
            "speaker_map": speaker_names, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }, indent=2), encoding="utf-8")

    data_collator = DataCollatorHKL(tokenizer=tokenizer, feature_extractor=feature_extractor,
                                    phoneme_pad_id=phoneme_tokenizer.pad_id, with_prosody=with_prosody)
    full_generation_sample = tokenizer(normalizer.normalize(data_args.full_generation_sample_text), return_tensors="pt")
    full_generation_phonemes = torch.tensor([phoneme_tokenizer.encode(
        g2p.text_to_phones(normalizer.normalize(data_args.full_generation_sample_text)))])

    # ---------------------------------------------------------------- accelerate
    logging_dir = os.path.join(training_args.output_dir, training_args.logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        log_with=training_args.report_to if training_args.report_to else None,
        project_config=ProjectConfiguration(project_dir=training_args.output_dir, logging_dir=logging_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        mixed_precision="fp16" if training_args.fp16 else ("bf16" if training_args.bf16 else "no"),
    )
    per_device_bs = training_args.per_device_train_batch_size or 1
    train_dataset = vectorized["train"]
    eval_dataset = vectorized.get("eval")

    train_sampler = EpochSampler(
        len(train_dataset), training_args.seed, per_device_bs,
        list(train_dataset["tokens_input_length"]) if training_args.group_by_length else None,
    ) if training_args.do_train else None
    train_dataloader = DataLoader(
        train_dataset, collate_fn=data_collator, batch_size=per_device_bs, num_workers=training_args.dataloader_num_workers,
        sampler=train_sampler, generator=torch.Generator().manual_seed(training_args.seed),  # not the global random state
    ) if training_args.do_train else None
    eval_dataloader = DataLoader(eval_dataset, shuffle=False, collate_fn=data_collator,
                                 batch_size=training_args.per_device_eval_batch_size,
                                 num_workers=training_args.dataloader_num_workers) if training_args.do_eval else None

    model_segment_size = model.segment_size
    config_segment_size = model.config.segment_size

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / training_args.gradient_accumulation_steps)
    if training_args.max_steps == -1:
        training_args.max_steps = int(training_args.num_train_epochs * num_update_steps_per_epoch)
    training_args.num_train_epochs = math.ceil(training_args.max_steps / num_update_steps_per_epoch)

    # separate discriminator module (upstream hack for multi-device training)
    with tempfile.TemporaryDirectory() as tmp:
        model.discriminator.save_pretrained(tmp)
        discriminator = VitsDiscriminator.from_pretrained(tmp)
        for disc in discriminator.discriminators:
            disc.apply_weight_norm()
    del model.discriminator

    # HKL: parameter groups
    hkl_params = [p for p in model.hkl_parameters() if p.requires_grad]
    groups = generator_param_groups(model, training_args.learning_rate, model_args.hkl_lr_multiplier,
                                    model_args.text_encoder_lr_multiplier, model_args.speaker_lr_multiplier)
    logger.info("learning rates: %s", {g["name"]: (g["lr"], sum(p.numel() for p in g["params"])) for g in groups})
    gen_optimizer = torch.optim.AdamW(groups, training_args.learning_rate,
                                      betas=[training_args.adam_beta1, training_args.adam_beta2], eps=training_args.adam_epsilon)
    disc_optimizer = torch.optim.AdamW(discriminator.parameters(), training_args.learning_rate,
                                       betas=[training_args.adam_beta1, training_args.adam_beta2], eps=training_args.adam_epsilon)
    if training_args.do_step_schedule_per_epoch:
        gen_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(gen_optimizer, gamma=training_args.lr_decay)
        disc_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(disc_optimizer, gamma=training_args.lr_decay)
    else:
        from transformers import get_scheduler

        n_steps = training_args.max_steps * accelerator.num_processes
        warm = training_args.get_warmup_steps(n_steps)
        gen_lr_scheduler = get_scheduler(training_args.lr_scheduler_type, gen_optimizer, warm or None, n_steps)
        disc_lr_scheduler = get_scheduler(training_args.lr_scheduler_type, disc_optimizer, warm or None, n_steps)

    (model, discriminator, gen_optimizer, gen_lr_scheduler, disc_optimizer, disc_lr_scheduler,
     train_dataloader, eval_dataloader) = accelerator.prepare(
        model, discriminator, gen_optimizer, gen_lr_scheduler, disc_optimizer, disc_lr_scheduler,
        train_dataloader, eval_dataloader)
    # with several GPUs each one gets only its share of the batches
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / training_args.gradient_accumulation_steps)
    training_args.num_train_epochs = math.ceil(training_args.max_steps / num_update_steps_per_epoch)
    if accelerator.is_main_process and training_args.report_to:
        accelerator.init_trackers(training_args.project_name, training_args.to_sanitized_dict())

    unwrapped = accelerator.unwrap_model(model)
    disc_module = accelerator.unwrap_model(discriminator)
    num_speakers = unwrapped.config.num_speakers
    train_csv = CsvLogger(out_dir / "train_log.csv", accelerator.is_main_process)
    val_csv = CsvLogger(out_dir / "val_log.csv", accelerator.is_main_process)
    kl_csv = CsvLogger(out_dir / "kl_outliers.csv", accelerator.is_main_process)

    logger.info("***** Running training *****")
    logger.info("  examples=%d epochs=%d bs/device=%d accum=%d total steps=%d  HKL params=%d (lr x%.1f)",
                len(train_dataset), training_args.num_train_epochs, per_device_bs,
                training_args.gradient_accumulation_steps, training_args.max_steps,
                sum(p.numel() for p in hkl_params), model_args.hkl_lr_multiplier)

    global_step, first_epoch = 0, 0
    if training_args.resume_from_checkpoint:
        path = None
        if training_args.resume_from_checkpoint != "latest":
            path = os.path.basename(training_args.resume_from_checkpoint)
        else:
            dirs = sorted([d for d in os.listdir(out_dir) if d.startswith("checkpoint")], key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if dirs else None
        if path:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(out_dir, path))
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_steps_per_epoch
    elif last_checkpoint is not None:
        accelerator.print(f"Resuming from detected checkpoint {last_checkpoint}")
        accelerator.load_state(last_checkpoint)
        global_step = int(os.path.basename(last_checkpoint).split("-")[1])
        first_epoch = global_step // num_update_steps_per_epoch

    skip_batches = (global_step % num_update_steps_per_epoch) * training_args.gradient_accumulation_steps
    if accelerator.is_main_process:
        for log_file in ("train_log.csv", "val_log.csv", "kl_outliers.csv"):
            drop_rows_after(out_dir / log_file, global_step or -1)  # from the start: also the row of step 0

    best_val = {"val_loss_select": float("inf"), "step": -1}
    best_path = out_dir / "best_val.json"
    if best_path.exists():
        saved = json.loads(best_path.read_text(encoding="utf-8"))
        if saved["step"] <= global_step:  # a later step will be trained and validated again
            best_val = saved

    def speaker_embeddings_for(spk):
        if num_speakers > 1 and spk is not None:
            return unwrapped.embed_speaker(spk).unsqueeze(-1)
        return None

    # ---------------------------------------------------------------- validation
    recogniser = None

    def validation_cer() -> float:
        """Corpus CER of the spoken validation sentences, same recogniser and scoring as the final evaluation."""
        nonlocal recogniser
        from research.eval.asr_cer import MMSASR, edit_counts
        from research.eval.common import text_for_scoring

        if recogniser is None:
            recogniser = MMSASR(device=str(accelerator.device))
        columns = [c for c in ("input_ids", "phoneme_ids", "speaker_id", "normalized_text") if c in eval_dataset.column_names]
        wavs, refs = [], []
        for i, ex in enumerate(eval_dataset.select_columns(columns)):
            ids = torch.tensor([ex["input_ids"]], device=accelerator.device)
            pid = torch.tensor([ex["phoneme_ids"]], device=accelerator.device)
            spk = torch.tensor([ex["speaker_id"]], device=accelerator.device) if "speaker_id" in ex else None
            torch.manual_seed(1234 + i)
            wav = unwrapped(input_ids=ids, attention_mask=torch.ones_like(ids), speaker_id=spk,
                            phoneme_ids=pid, phoneme_attention_mask=pid.ne(0).long()).waveform[0]
            wavs.append(wav.float().cpu().numpy()); refs.append(text_for_scoring(ex["normalized_text"]))
        edits = chars = 0
        order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
        for s in range(0, len(order), 8):
            idx = order[s: s + 8]
            for i, hyp in zip(idx, recogniser.transcribe([wavs[i] for i in idx])):
                n_chars, n_edits, _, _ = edit_counts(refs[i], text_for_scoring(hyp))
                chars += n_chars; edits += n_edits
        return edits / max(chars, 1)

    def run_validation(step: int) -> dict:
        # Same noise at every validation (comparable steps/runs) without disturbing the training RNG.
        with keep_random_state(), torch.no_grad():
            torch.manual_seed(1234)
            return _run_validation(step)

    def _run_validation(step: int) -> dict:
        model.eval()
        sums = {"val_loss_mel": 0.0, "val_loss_kl": 0.0, "val_loss_mel_full": 0.0, "val_loss_duration": 0.0}
        n = 0
        for batch in eval_dataloader:
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"],
                        labels_attention_mask=batch["labels_attention_mask"], speaker_id=batch["speaker_id"],
                        phoneme_ids=batch["phoneme_ids"], phoneme_attention_mask=batch["phoneme_attention_mask"],
                        return_dict=True, monotonic_alignment_function=maximum_path)
            mel_target = slice_segments(batch["mel_scaled_input_features"], out.ids_slice, model_segment_size)
            mel_gen = feature_extractor._torch_extract_fbank_features(out.waveform.squeeze(1))[1]
            loss_mel = torch.nn.functional.l1_loss(mel_target, mel_gen)
            loss_kl = kl_loss(out.prior_latents, out.posterior_log_variances, out.prior_means, out.prior_log_variances,
                              out.labels_padding_mask)
            # full-utterance mel L1 (decode the whole posterior latent, no random slice)
            spk = speaker_embeddings_for(batch["speaker_id"])
            wav_full = unwrapped.decoder(out.latents * out.labels_padding_mask, spk).squeeze(1)
            mel_full = feature_extractor._torch_extract_fbank_features(wav_full)[1]
            tgt = batch["mel_scaled_input_features"]
            F_ = min(mel_full.size(-1), tgt.size(-1))
            m = out.labels_padding_mask[:, :, :F_]
            l_full = ((mel_full[:, :, :F_] - tgt[:, :, :F_]).abs() * m).sum() / (m.sum() * tgt.size(1))
            bs = batch["input_ids"].size(0)
            sums["val_loss_mel"] += float(loss_mel) * bs
            sums["val_loss_kl"] += float(loss_kl) * bs
            sums["val_loss_mel_full"] += float(l_full) * bs
            sums["val_loss_duration"] += float(torch.sum(out.log_duration)) * bs
            n += bs
        res = {k: v / max(n, 1) for k, v in sums.items()}
        # Selection criterion: the non-adversarial training objective. KL and duration depend on the text
        # encoder (and HKL); mel_full covers only the posterior encoder and decoder.
        res["val_loss_select"] = (training_args.weight_mel * res["val_loss_mel_full"]
                                  + training_args.weight_kl * res["val_loss_kl"]
                                  + training_args.weight_duration * res["val_loss_duration"])
        res.update(unwrapped.hkl_stats())
        if training_args.val_cer:
            res["val_cer"] = validation_cer()
            res["val_loss_select"] += training_args.weight_val_cer * res["val_cer"]
        res["step"] = step
        model.train()
        return res

    def save_samples(tag: str) -> None:
        if not accelerator.is_main_process or eval_dataset is None:
            return
        import soundfile as sf

        sdir = out_dir / "samples" / tag
        sdir.mkdir(parents=True, exist_ok=True)
        unwrapped.eval()
        with torch.no_grad():
            for i in range(min(data_args.num_val_samples_to_save, len(eval_dataset))):
                ex = eval_dataset[i]
                ids = torch.tensor([ex["input_ids"]], device=accelerator.device)
                pid = torch.tensor([ex["phoneme_ids"]], device=accelerator.device)
                spk = torch.tensor([ex["speaker_id"]], device=accelerator.device) if "speaker_id" in ex else None
                torch.manual_seed(1234)
                wav = unwrapped(input_ids=ids, attention_mask=torch.ones_like(ids), speaker_id=spk,
                                phoneme_ids=pid, phoneme_attention_mask=pid.ne(0).long()).waveform[0]
                sf.write(sdir / f"{ex['id']}.wav", wav.float().cpu().numpy(), sampling_rate)
            torch.manual_seed(1234)
            wav = unwrapped(**full_generation_sample.to(accelerator.device),
                            speaker_id=torch.tensor([0], device=accelerator.device) if num_speakers > 1 else None,
                            phoneme_ids=full_generation_phonemes.to(accelerator.device)).waveform[0]
            sf.write(sdir / "full_generation_sample.wav", wav.float().cpu().numpy(), sampling_rate)
        unwrapped.train()

    # ---------------------------------------------------------------- train loop
    if training_args.val_cer and global_step == 0:  # starting point, before any training
        res = run_validation(0)
        if accelerator.is_main_process:
            val_csv.log(res)
            logger.info("validation @0: %s", {k: round(v, 5) for k, v in res.items() if isinstance(v, float)})
    progress = tqdm(range(training_args.max_steps), initial=global_step, desc="steps", disable=not accelerator.is_local_main_process)
    model.train()
    done = False
    for epoch in range(first_epoch, training_args.num_train_epochs):
        if global_step >= training_args.max_steps:
            break
        # through the loader: accelerate counts epochs itself, from 0 after a resume, and overrides the sampler
        train_dataloader.set_epoch(epoch)
        epoch_batches = train_dataloader
        if skip_batches:  # resumed inside this epoch: its learning rate is already set, its first batches are done
            epoch_batches, skip_batches = skip_first_batches(train_dataloader, skip_batches), 0
        elif training_args.do_step_schedule_per_epoch:
            disc_lr_scheduler.step(); gen_lr_scheduler.step()
        for batch in epoch_batches:
            with accelerator.accumulate(model, discriminator):
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"],
                            labels_attention_mask=batch["labels_attention_mask"], speaker_id=batch["speaker_id"],
                            phoneme_ids=batch["phoneme_ids"], phoneme_attention_mask=batch["phoneme_attention_mask"],
                            return_dict=True, monotonic_alignment_function=maximum_path)
                mel_target = slice_segments(batch["mel_scaled_input_features"], out.ids_slice, model_segment_size)
                mel_gen = feature_extractor._torch_extract_fbank_features(out.waveform.squeeze(1))[1]
                target_wav = slice_segments(batch["waveform"].transpose(1, 2), out.ids_slice * hop, config_segment_size)

                # --- discriminator
                disc_real, _ = discriminator(target_wav)
                disc_fake, _ = discriminator(out.waveform.detach())
                loss_disc, loss_real_disc, loss_fake_disc = discriminator_loss(disc_real, disc_fake)
                accelerator.backward(loss_disc * training_args.weight_disc)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(discriminator.parameters(), training_args.max_grad_norm)
                disc_optimizer.step()
                if not training_args.do_step_schedule_per_epoch:
                    disc_lr_scheduler.step()
                disc_optimizer.zero_grad()

                # --- generator
                # Frozen here: the generator loss must not leave gradients for the next discriminator step.
                disc_module.requires_grad_(False)
                _, fmaps_real = disc_module(target_wav)
                disc_fake2, fmaps_fake = disc_module(out.waveform)
                loss_duration = torch.sum(out.log_duration)
                loss_mel = torch.nn.functional.l1_loss(mel_target, mel_gen)
                loss_kl = kl_loss(out.prior_latents, out.posterior_log_variances, out.prior_means, out.prior_log_variances,
                                  out.labels_padding_mask)
                loss_fmaps = feature_loss(fmaps_real, fmaps_fake)
                loss_gen, _ = generator_loss(disc_fake2)
                total = (loss_duration * training_args.weight_duration + loss_mel * training_args.weight_mel
                         + loss_kl * training_args.weight_kl + loss_fmaps * training_args.weight_fmaps
                         + loss_gen * training_args.weight_gen)
                prosody_logs = {}
                if with_prosody:  # HKL: auxiliary prosody loss
                    loss_pros, prosody_logs = unwrapped.prosody_aux_loss(out, batch["f0"], batch["voiced"], batch["energy"])
                    total = total + loss_pros * unwrapped.config.hkl_prosody_weight
                accelerator.backward(total)
                disc_module.requires_grad_(True)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), training_args.max_grad_norm)
                gen_optimizer.step()
                if not training_args.do_step_schedule_per_epoch:
                    gen_lr_scheduler.step()
                gen_optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress.update(1)
                global_step += 1
                logs = {"step": global_step, "epoch": epoch, "lr": gen_lr_scheduler.get_last_lr()[0],
                        "loss_total_gen": float(total), "loss_duration": float(loss_duration), "loss_mel": float(loss_mel),
                        "loss_kl": float(loss_kl), "loss_fmaps": float(loss_fmaps), "loss_gen": float(loss_gen),
                        "loss_disc": float(loss_disc), "loss_real_disc": float(loss_real_disc), "loss_fake_disc": float(loss_fake_disc)}
                logs.update(unwrapped.hkl_stats()); logs.update(prosody_logs)
                if logs["loss_kl"] > KL_OUTLIER:
                    per_clip = kl_per_clip(out.prior_latents, out.posterior_log_variances, out.prior_means,
                                           out.prior_log_variances, out.labels_padding_mask).tolist()
                    worst = max(range(len(per_clip)), key=per_clip.__getitem__)
                    kl_csv.log({"step": global_step, "loss_kl": logs["loss_kl"], "worst_clip": batch["ids"][worst],
                                "worst_clip_kl": per_clip[worst], "median_clip_kl": float(np.median(per_clip))})
                if global_step % training_args.logging_steps == 0:
                    train_csv.log(logs)
                    if training_args.report_to:
                        accelerator.log(logs, step=global_step)
                progress.set_postfix(mel=f"{logs['loss_mel']:.3f}", kl=f"{logs['loss_kl']:.3f}",
                                     alpha=f"{logs.get('hkl/alpha', 0):.4f}")

                if training_args.do_eval and training_args.eval_steps and global_step % training_args.eval_steps == 0:
                    res = run_validation(global_step)
                    if accelerator.is_main_process:
                        val_csv.log(res)
                        if training_args.report_to:
                            accelerator.log(res, step=global_step)
                        logger.info("validation @%d: %s", global_step, {k: round(v, 5) for k, v in res.items() if isinstance(v, float)})
                        if res["val_loss_select"] < best_val["val_loss_select"]:
                            best_val = {**res, "step": global_step}
                            export_inference_checkpoint(unwrapped, accelerator.unwrap_model(discriminator), out_dir / "best",
                                                        {"run_id": run_id, "selection": "lowest val_loss_select", **best_val})
                            best_path.write_text(json.dumps(best_val, indent=2), encoding="utf-8")
                            logger.info("new best val_loss_select %.5f at step %d -> %s", res["val_loss_select"], global_step, out_dir / "best")
                    accelerator.wait_for_everyone()

                # after the validation: a run that stops in between repeats this validation instead of missing it
                if training_args.save_steps and global_step % training_args.save_steps == 0:
                    accelerator.wait_for_everyone()
                    save_checkpoint(accelerator, out_dir, global_step, training_args.save_total_limit)

                if global_step >= training_args.max_steps:
                    done = True
                    break
        if done:
            break

    # ---------------------------------------------------------------- final
    accelerator.wait_for_everyone()
    last_eval_step = (global_step // training_args.eval_steps) * training_args.eval_steps if training_args.eval_steps else -1
    if training_args.do_eval and eval_dataloader is not None and last_eval_step != global_step:
        res = run_validation(global_step)
        if accelerator.is_main_process:
            val_csv.log(res)
            if res["val_loss_select"] < best_val["val_loss_select"]:
                best_val = {**res, "step": global_step}
                export_inference_checkpoint(unwrapped, accelerator.unwrap_model(discriminator), out_dir / "best",
                                            {"run_id": run_id, "selection": "lowest val_loss_select", **best_val})
                best_path.write_text(json.dumps(best_val, indent=2), encoding="utf-8")
    if accelerator.is_main_process:
        export_inference_checkpoint(unwrapped, accelerator.unwrap_model(discriminator), out_dir / "last",
                                    {"run_id": run_id, "step": global_step})
        save_samples("last")
        info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
        info.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "final_step": global_step, "best_val": best_val,
                     "final_hkl_stats": unwrapped.hkl_stats(), "wall_clock_h": round((time.time() - t_start) / 3600, 3),
                     "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    accelerator.end_training()
    logger.info("***** Training done: %s (best val_loss_select %.5f @ step %s) *****", run_id,
                best_val["val_loss_select"], best_val["step"])


if __name__ == "__main__":
    main()
