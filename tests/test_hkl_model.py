"""P1.4f sanity tests for the HKL-VITS model (CPU).

Needs the converted checkpoint ``checkpoints/mms-tts-kan-train`` (P1.4a); tests are skipped
when it is absent. Run:  pytest tests/test_hkl_model.py -q
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints" / "mms-tts-kan-train"
pytestmark = pytest.mark.skipif(not CKPT.is_dir(), reason="converted MMS-kan checkpoint missing (run P1.4a)")

from kannada_frontend import FRONTEND_VERSION, KannadaG2P, KannadaNormalizer, PhonemeTokenizer  # noqa: E402
from research.hkl.modeling_hkl import HKLVitsConfig, HKLVitsModelForPreTraining, count_parameters, load_hkl_model  # noqa: E402
from research.hkl.monotonic_align import maximum_path  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() // 2))

TEXTS = ["ನಮಸ್ಕಾರ, ನಾನು ಕನ್ನಡ ಮಾತನಾಡುತ್ತೇನೆ.", "ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250 ಆಗಿದೆ."]


@pytest.fixture(scope="module")
def frontend():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(CKPT))
    return tok, KannadaNormalizer(), KannadaG2P(), PhonemeTokenizer()


def make_inputs(frontend, texts=TEXTS):
    tok, norm, g2p, ptok = frontend
    normed = [norm.normalize(t) for t in texts]
    enc = tok(normed, return_tensors="pt", padding=True)
    ph = [ptok.encode(g2p.text_to_phones(t)) for t in normed]
    P = max(len(p) for p in ph)
    phoneme_ids = torch.zeros(len(ph), P, dtype=torch.long)
    for i, p in enumerate(ph):
        phoneme_ids[i, : len(p)] = torch.tensor(p)
    return enc["input_ids"], enc["attention_mask"], phoneme_ids, phoneme_ids.ne(0).long()


def load(**overrides):
    cfg = dict(hkl_enabled=True, hkl_phoneme_vocab_size=PhonemeTokenizer().vocab_size, frontend_version=FRONTEND_VERSION)
    cfg.update(overrides)
    model = load_hkl_model(str(CKPT), cfg)
    model.eval()
    return model


def fake_labels(batch_size: int, n_frames: int = 120, bins: int = 513):
    labels = torch.rand(batch_size, bins, n_frames) * 0.1
    mask = torch.ones(batch_size, n_frames)
    mask[-1, n_frames - 20:] = 0
    return labels, mask


# ----------------------------------------------------------------------------- tests
def test_alpha_zero_matches_plain_mms_bit_for_bit(frontend):
    from utils.modeling_vits_training import VitsModelForPreTraining

    ids, mask, pids, pmask = make_inputs(frontend)
    plain = VitsModelForPreTraining.from_pretrained(str(CKPT)).eval()
    hkl = load()
    assert float(hkl.hkl.alpha) == 0.0
    torch.manual_seed(1234)
    with torch.no_grad():
        ref = plain(input_ids=ids, attention_mask=mask).waveform
    torch.manual_seed(1234)
    with torch.no_grad():
        out = hkl(input_ids=ids, attention_mask=mask, phoneme_ids=pids, phoneme_attention_mask=pmask).waveform
    assert ref.shape == out.shape
    assert torch.max((ref - out).abs()).item() <= 1e-5
    stats = hkl.hkl_stats()
    assert stats["hkl/alpha"] == 0.0 and stats["hkl/delta_ratio"] == 0.0


def test_alpha_nonzero_changes_output(frontend):
    ids, mask, pids, pmask = make_inputs(frontend)
    hkl = load()
    with torch.no_grad():
        hkl.hkl.alpha.fill_(0.5)
    torch.manual_seed(0)
    with torch.no_grad():
        a = hkl(input_ids=ids, attention_mask=mask, phoneme_ids=pids, phoneme_attention_mask=pmask).waveform
    torch.manual_seed(0)
    with hkl.alpha_zeroed(), torch.no_grad():
        b = hkl(input_ids=ids, attention_mask=mask, phoneme_ids=pids, phoneme_attention_mask=pmask).waveform
    assert float(hkl.hkl.alpha) == 0.5  # restored
    assert a.shape != b.shape or not torch.allclose(a, b)
    assert hkl.hkl_stats()["hkl/delta_ratio"] == 0.0  # last call was with alpha=0


def test_training_forward_and_gradients_reach_hkl(frontend):
    ids, mask, pids, pmask = make_inputs(frontend)
    model = load()
    model.train()
    labels, lmask = fake_labels(ids.size(0))
    out = model(input_ids=ids, attention_mask=mask, labels=labels, labels_attention_mask=lmask,
                phoneme_ids=pids, phoneme_attention_mask=pmask, return_dict=True,
                monotonic_alignment_function=maximum_path)
    # attn is [B, 1, frames, tokens]; durations per token = attn.sum(2)
    assert out.waveform.dim() == 3 and out.attn.shape[-2:] == (labels.size(-1), ids.size(1))
    durations = out.attn.sum(2).squeeze(1)
    assert torch.all(durations.sum(1) == lmask.sum(1)), "every frame must be assigned to exactly one token"
    # a proxy generator loss: mel-like L1 on prior/posterior stats + duration
    loss = (out.prior_means - out.posterior_means).abs().mean() + out.log_duration.mean()
    loss.backward()
    assert model.hkl.alpha.grad is not None and model.hkl.alpha.grad.abs().item() > 0, "alpha gets no gradient"
    # with alpha=0 the adapter itself gets zero gradient by construction; after alpha moves it must not
    model.zero_grad()
    with torch.no_grad():
        model.hkl.alpha.fill_(0.1)
    out = model(input_ids=ids, attention_mask=mask, labels=labels, labels_attention_mask=lmask,
                phoneme_ids=pids, phoneme_attention_mask=pmask, return_dict=True,
                monotonic_alignment_function=maximum_path)
    ((out.prior_means - out.posterior_means).abs().mean()).backward()
    for name in ("adapter.weight", "g_embed.weight", "p_embed.weight", "fusion_attn.in_proj_weight"):
        p = dict(model.hkl.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, name
    assert dict(model.text_encoder.named_parameters())["embed_tokens.weight"].grad is not None


@pytest.mark.parametrize("overrides", [
    dict(hkl_enabled=False),                                   # S1
    dict(hkl_use_phoneme_branch=False),                        # A1
    dict(hkl_fusion="concat"),                                 # A3
    dict(hkl_input="hidden"),                                  # A4
    dict(hkl_inject="embedding", hkl_freeze_backbone=True),    # A6
    dict(hkl_prosody_aux=True),                                # S2 + prosody head
])
def test_variants_run(frontend, overrides):
    ids, mask, pids, pmask = make_inputs(frontend)
    model = load(**overrides)
    torch.manual_seed(0)
    with torch.no_grad():
        wav = model(input_ids=ids, attention_mask=mask, phoneme_ids=pids, phoneme_attention_mask=pmask).waveform
    assert wav.shape[0] == ids.size(0) and wav.shape[1] > 1000
    if overrides.get("hkl_freeze_backbone"):
        model.freeze_backbone()
        # generator side: only the HKL branch trains; the discriminator is left trainable on purpose
        gen_train = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("discriminator."))
        assert gen_train == sum(p.numel() for p in model.hkl_parameters())
        assert all(p.requires_grad for p in model.discriminator.parameters())
    if overrides.get("hkl_prosody_aux"):
        model.train()
        labels, lmask = fake_labels(ids.size(0))
        out = model(input_ids=ids, attention_mask=mask, labels=labels, labels_attention_mask=lmask,
                    phoneme_ids=pids, phoneme_attention_mask=pmask, return_dict=True,
                    monotonic_alignment_function=maximum_path)
        F_ = labels.size(-1)
        f0 = torch.rand(ids.size(0), F_) * 2 + 4; voiced = (torch.rand(ids.size(0), F_) > 0.3).float(); en = torch.randn(ids.size(0), F_)
        loss, logs = model.prosody_aux_loss(out, f0, voiced, en)
        assert torch.isfinite(loss) and set(logs) == {"prosody/dur", "prosody/f0", "prosody/energy"}
        loss.backward()
        assert model.prosody_head.out.weight.grad is not None


def test_speaker_embeddings_can_be_added(frontend):
    ids, mask, pids, pmask = make_inputs(frontend)
    model = load()
    model.resize_speaker_embeddings(36, 256)
    assert model.config.num_speakers == 36 and model.embed_speaker.weight.shape == (36, 256)
    torch.manual_seed(0)
    with torch.no_grad():
        wav = model(input_ids=ids, attention_mask=mask, speaker_id=torch.tensor([0, 35]),
                    phoneme_ids=pids, phoneme_attention_mask=pmask).waveform
    assert wav.shape[0] == 2


def test_frozen_backbone_still_trains_new_speaker_layers():
    model = load(hkl_inject="embedding", hkl_freeze_backbone=True)
    model.resize_speaker_embeddings(36, 256)
    model.freeze_backbone()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad and not n.startswith("discriminator.")}
    for prefix in ("embed_speaker.", "decoder.cond.", "duration_predictor.cond.", "posterior_encoder.wavenet.cond_layer.",
                   "flow.flows.0.wavenet.cond_layer.", "text_encoder.hkl."):
        assert any(n.startswith(prefix) for n in trainable), prefix
    # nothing pretrained may train: exactly HKL + the parameters that plain MMS does not have
    expected = {id(p) for p in model.hkl_parameters()} | {id(p) for p in model.speaker_parameters()}
    assert {id(p) for n, p in model.named_parameters() if n in trainable} == expected
    n_new = sum(p.numel() for p in model.speaker_parameters())
    assert count_parameters(model)["generator_backbone"] == 36_291_696 + n_new


def test_save_and_reload_round_trip(frontend, tmp_path):
    ids, mask, pids, pmask = make_inputs(frontend)
    model = load()
    with torch.no_grad():
        model.hkl.alpha.fill_(0.37)
        model.hkl.adapter.weight.mul_(3.0)
    model.save_pretrained(tmp_path)
    back = HKLVitsModelForPreTraining.from_pretrained(tmp_path).eval()
    assert isinstance(back.config, HKLVitsConfig) and back.config.hkl_enabled
    assert float(back.hkl.alpha) == pytest.approx(0.37)
    assert torch.equal(back.hkl.adapter.weight, model.hkl.adapter.weight)
    sa, sb = model.state_dict(), back.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)

    def encode(m):
        m.text_encoder.set_hkl_inputs(pids, pmask)
        with torch.no_grad():
            return m.text_encoder(input_ids=ids, padding_mask=mask.unsqueeze(-1).float(), attention_mask=mask)

    ea, eb = encode(model), encode(back)
    # deterministic part of the network: identical up to float noise (the sampled waveform amplifies ~1e-7 noise)
    assert torch.allclose(ea.prior_means, eb.prior_means, atol=1e-5)
    assert torch.allclose(ea.prior_log_variances, eb.prior_log_variances, atol=1e-5)


def test_param_counts_are_consistent():
    model = load()
    c = count_parameters(model)
    assert c["hkl_branch"] > 0 and c["total"] == c["generator_total"] + c["discriminator"]
    assert c["generator_backbone"] == 36_291_696, c  # facebook/mms-tts-kan generator parameter count
