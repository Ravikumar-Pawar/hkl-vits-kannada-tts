"""Stopping and resuming the real training script must give the same model as never stopping.

Uses a tiny random model and generated tones, so it needs no checkpoint and no GPU.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("utils.configuration_vits", reason="third_party/finetune-hf-vits missing")

REPO = Path(__file__).resolve().parents[1]
WORDS = ["ಅವನು", "ಮನೆಗೆ", "ಹೋದನು", "ಪುಸ್ತಕ", "ಓದಿದಳು", "ನಮಸ್ಕಾರ", "ಕನ್ನಡ", "ನಾಡು"]


def make_dataset(folder: Path) -> None:
    import io

    import soundfile as sf
    from datasets import Audio, Dataset, DatasetDict

    rng = np.random.default_rng(0)

    def split(name: str, n: int) -> Dataset:
        rows = {k: [] for k in ("id", "speaker", "speaker_id", "text_clean", "audio")}
        for i in range(n):
            seconds = 0.8 + 0.1 * (i % 5)
            t = np.arange(int(16000 * seconds)) / 16000
            wav = 0.3 * np.sin(2 * np.pi * (120 + 15 * i) * t) + 0.01 * rng.standard_normal(len(t))
            buf = io.BytesIO(); sf.write(buf, wav, 16000, format="WAV", subtype="PCM_16")
            rows["id"].append(f"{name}{i}"); rows["speaker"].append(f"spk{i % 2}"); rows["speaker_id"].append(i % 2)
            rows["text_clean"].append(" ".join(WORDS[(i + j) % len(WORDS)] for j in range(1 + i % 3)))
            rows["audio"].append({"bytes": buf.getvalue(), "path": None})
        return Dataset.from_dict(rows).cast_column("audio", Audio(sampling_rate=16000, decode=False))

    DatasetDict({"train": split("t", 6), "val": split("v", 2)}).save_to_disk(str(folder))


def make_model(folder: Path) -> None:
    from transformers import VitsTokenizer
    from utils.feature_extraction_vits import VitsFeatureExtractor

    from kannada_frontend import PhonemeTokenizer
    from research.hkl.modeling_hkl import HKLVitsConfig, HKLVitsModelForPreTraining

    folder.mkdir()
    chars = [" "] + sorted(set("".join(WORDS))) + ["<unk>"]
    (folder / "vocab.json").write_text(json.dumps({c: i for i, c in enumerate(chars)}, ensure_ascii=False), encoding="utf-8")
    VitsTokenizer(str(folder / "vocab.json"), pad_token=" ", unk_token="<unk>", language="kan", add_blank=True,
                  normalize=True, phonemize=False, is_uroman=False).save_pretrained(folder)
    VitsFeatureExtractor(sampling_rate=16000).save_pretrained(folder)
    torch.manual_seed(0)
    config = HKLVitsConfig(
        vocab_size=len(chars), hidden_size=32, num_hidden_layers=1, ffn_dim=32, flow_size=32, spectrogram_bins=513,
        prior_encoder_num_flows=2, prior_encoder_num_wavenet_layers=1, posterior_encoder_num_wavenet_layers=1,
        duration_predictor_num_flows=2, duration_predictor_filter_channels=32, upsample_initial_channel=32,
        discriminator_periods=[2], discriminator_period_channels=[1, 4, 8], discriminator_scale_channels=[1, 16, 16],
        sampling_rate=16000, segment_size=4096, hkl_enabled=False, hkl_hidden=16, hkl_grapheme_layers=1, hkl_heads=2,
        hkl_phoneme_vocab_size=PhonemeTokenizer().vocab_size)
    HKLVitsModelForPreTraining(config).save_pretrained(folder)


def train(tmp: Path, name: str, steps: int, resume: bool = False, **settings) -> str:
    cfg = dict(model_name_or_path=str(tmp / "model"), dataset_dir=str(tmp / "data"), output_dir=str(tmp / name), run_id=name,
               override_speaker_embeddings=True, speaker_embedding_size=16, do_train=True, do_eval=True, max_steps=steps,
               per_device_train_batch_size=2, per_device_eval_batch_size=2, group_by_length=True, learning_rate=1e-3,
               logging_steps=1, eval_steps=2, save_steps=2, num_val_samples_to_save=1, report_to=[], seed=1, lr_decay=0.5,
               hkl_enabled=True, hkl_hidden=16, hkl_grapheme_layers=1, hkl_heads=2, use_cpu=True,
               full_generation_sample_text="ನಮಸ್ಕಾರ ಕನ್ನಡ", overwrite_output_dir=False)
    cfg.update(settings)
    if resume:
        cfg["resume_from_checkpoint"] = "latest"
    path = tmp / f"{name}_{steps}.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2"}
    r = subprocess.run([sys.executable, str(REPO / "src/research/hkl/train_hkl.py"), str(path)], env=env, cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    return r.stdout


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    from safetensors.torch import load_file

    make_dataset(tmp_path / "data")
    make_model(tmp_path / "model")
    train(tmp_path, "straight", 5)             # 3 batches per epoch: step 2 is inside epoch 0
    train(tmp_path, "stopped", 2)
    with open(tmp_path / "stopped" / "train_log.csv", "a", encoding="utf-8", newline="") as f:
        f.write("3" + "," * (len(rows(tmp_path / "stopped" / "train_log.csv")[0]) - 1) + "\r\n")  # lost step after the checkpoint
    train(tmp_path, "stopped", 5, resume=True)

    a, b = rows(tmp_path / "straight" / "train_log.csv"), rows(tmp_path / "stopped" / "train_log.csv")
    assert [r["step"] for r in a] == [r["step"] for r in b] == ["1", "2", "3", "4", "5"]
    assert [float(r["lr"]) for r in a] == pytest.approx([float(r["lr"]) for r in b])
    assert [float(r["loss_total_gen"]) for r in a] == pytest.approx([float(r["loss_total_gen"]) for r in b], rel=1e-4)
    want = load_file(tmp_path / "straight" / "last" / "model.safetensors")
    got = load_file(tmp_path / "stopped" / "last" / "model.safetensors")
    assert want.keys() == got.keys()
    for k in want:
        assert torch.allclose(want[k], got[k], atol=1e-5), k

    before = (tmp_path / "stopped" / "run_info.json").read_bytes()
    assert "already finished" in train(tmp_path, "stopped", 5, resume=True)   # starting it again trains nothing
    assert (tmp_path / "stopped" / "run_info.json").read_bytes() == before
    assert len(rows(tmp_path / "stopped" / "train_log.csv")) == 5


def test_clip_order_depends_only_on_seed_and_epoch():
    from research.hkl.train_hkl import EpochSampler

    lengths = [5, 9, 3, 7, 1, 8, 2, 6]
    s = EpochSampler(8, seed=1, batch_size=2, lengths=lengths)
    first = list(s)
    torch.rand(10)                             # the global random state must not matter
    assert list(s) == first and sorted(first) == list(range(8))
    s.set_epoch(1)
    assert list(s) != first
    assert list(EpochSampler(8, seed=2, batch_size=2, lengths=lengths)) != first


def test_frozen_text_encoder_stays_the_same_while_the_rest_trains(tmp_path):
    from safetensors.torch import load_file

    make_dataset(tmp_path / "data")
    make_model(tmp_path / "model")
    out = train(tmp_path, "frozen", 2, text_encoder_lr_multiplier=0.0, speaker_lr_multiplier=10.0)
    assert "MMS text encoder frozen" in out
    before = load_file(tmp_path / "model" / "model.safetensors")
    after = load_file(tmp_path / "frozen" / "last" / "model.safetensors")
    text = [k for k in before if k.startswith("text_encoder.") and ".hkl." not in k]
    assert text and all(torch.equal(before[k], after[k]) for k in text)
    assert not torch.equal(before["decoder.conv_pre.weight"], after["decoder.conv_pre.weight"])
    assert float(after["text_encoder.hkl.alpha"]) != 0


def test_every_trainable_parameter_is_in_exactly_one_group(tmp_path):
    from research.hkl.modeling_hkl import HKLVitsModelForPreTraining
    from research.hkl.train_hkl import generator_param_groups

    make_model(tmp_path / "model")
    model = HKLVitsModelForPreTraining.from_pretrained(tmp_path / "model", hkl_enabled=True)
    model.resize_speaker_embeddings(4, 16)
    for frozen in (False, True):
        if frozen:
            model.text_encoder.freeze_backbone()
            model.train()
            assert not model.text_encoder.encoder.training and model.text_encoder.hkl.training
        groups = generator_param_groups(model, 1e-3, 5.0, 0.1, 10.0)
        ids = [id(p) for g in groups for p in g["params"]]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
        lrs = {g["name"]: g["lr"] for g in groups}
        assert lrs["speaker"] == pytest.approx(1e-2) and lrs["hkl"] == pytest.approx(5e-3)
        assert ("text_encoder" in lrs) != frozen


def test_frozen_posterior_encoder_gives_the_mms_output_for_every_speaker(tmp_path):
    from research.hkl.modeling_hkl import HKLVitsModelForPreTraining

    make_model(tmp_path / "model")
    model = HKLVitsModelForPreTraining.from_pretrained(tmp_path / "model", hkl_enabled=True).eval()
    spec, mask = torch.rand(1, model.config.spectrogram_bins, 12), torch.ones(1, 1, 12)

    def means(speaker=None):
        with torch.no_grad():
            g = None if speaker is None else model.embed_speaker(torch.tensor([speaker])).unsqueeze(-1)
            return model.posterior_encoder(spec, mask, g)[1]

    before = means()
    model.resize_speaker_embeddings(4, 16)
    assert not torch.allclose(before, means(1))       # the new speaker layer alone already changes the latents
    model.freeze_posterior_encoder()
    assert torch.allclose(before, means(1), atol=1e-6) and torch.allclose(before, means(3), atol=1e-6)


@pytest.mark.parametrize("everything", [False, True])
def test_protected_parts_of_mms_stay_the_same_in_training(tmp_path, everything):
    from safetensors.torch import load_file

    make_dataset(tmp_path / "data")
    make_model(tmp_path / "model")
    out = train(tmp_path, "protected", 2, text_encoder_lr_multiplier=0.0, speaker_lr_multiplier=10.0,
                freeze_posterior_encoder=True, hkl_freeze_backbone=everything)
    assert "MMS posterior encoder frozen" in out
    before = load_file(tmp_path / "model" / "model.safetensors")
    after = load_file(tmp_path / "protected" / "last" / "model.safetensors")
    mms = [k for k in before if ".hkl." not in k and not k.startswith("discriminator.") and k in after
           and before[k].shape == after[k].shape]
    same = {k for k in mms if torch.allclose(before[k], after[k], atol=1e-6)}
    assert {k for k in mms if k.startswith(("text_encoder.", "posterior_encoder."))} <= same
    assert ("decoder.conv_pre.weight" in same) == everything
    if everything:
        assert same == set(mms)
    assert float(after["text_encoder.hkl.alpha"]) != 0
