"""HKL-VITS: Kannada linguistic features injected into a fine-tuned MMS-VITS text encoder.

Built on finetune-hf-vits' ``VitsModelForPreTraining`` (third_party/finetune-hf-vits/utils). Without that code
(or with PyTorch/transformers too new for it) the same model is built on transformers' own ``VitsModel``: it has the same
weights and makes the same speech, but cannot be trained.
Architecture (PLAN.md §P1.4b, decision 2026-11-12 on the ReZero form):

    x_ids = MMS tokenizer(normalised text)                   # the ids MMS itself uses
    p_ids = PhonemeTokenizer(G2P(normalised text))           # independent length
    h     = MMS text-encoder Transformer output   [B, T, 192]
    g     = GraphemeTransformer(x_ids)            [B, T, d]   (d = hkl_hidden = 256)
    p     = PhonemeBiLSTM(p_ids)                  [B, P, d]
    f     = LayerNorm(g + CrossAttn(q=g, k=p, v=p, key_padding_mask))   [B, T, d]
    h'    = h + alpha * W_adapt(f) * x_mask        alpha: learnable scalar, init 0 (ReZero)
    h' -> prior projection (m_p, logs_p) and duration predictor, exactly as in VITS.

alpha = 0 makes step 0 bit-identical to the MMS checkpoint; alpha moving away from 0 is the
evidence that the branch is used (logged as ``hkl/alpha`` and ``hkl/delta_ratio``).

Variants (all selected through :class:`HKLVitsConfig`, so one code path serves every system):
    S1  hkl_enabled=False
    S2  full: phoneme branch + cross-attention fusion
    A1  hkl_use_phoneme_branch=False       (grapheme Transformer only)
    A2  hkl_prosody_aux=False              (S2 without the auxiliary prosody loss)
    A3  hkl_fusion="concat"                (length-interpolated concat + linear instead of cross-attention)
    A4  hkl_input="hidden"                 (same branch, fed with h instead of new linguistic inputs:
                                            capacity control, no new information)
    A6  hkl_inject="embedding", hkl_freeze_backbone=True   (frozen MMS, injection at the embedding;
                                            the author's 20261111 notebook design, trained with VITS losses)
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

try:
    if int(transformers.__version__.split(".")[0]) >= 5:
        raise ImportError("the training code needs transformers 4")
    from utils.configuration_vits import VitsConfig
    from utils.modeling_vits_training import VitsModelForPreTraining, VitsTextEncoder, VitsTextEncoderOutput
    CAN_TRAIN = True
except (ImportError, AttributeError):  # speaking only: no third_party/ code, or packages too new for it
    from transformers import VitsConfig, VitsModel as VitsModelForPreTraining
    from transformers.models.vits.modeling_vits import VitsTextEncoder, VitsTextEncoderOutput
    CAN_TRAIN = False

HKL_DEFAULTS: dict[str, Any] = dict(
    hkl_enabled=True,
    hkl_hidden=256,
    hkl_grapheme_layers=2,
    hkl_heads=4,
    hkl_phoneme_lstm_layers=2,
    hkl_dropout=0.1,
    hkl_use_phoneme_branch=True,
    hkl_phoneme_vocab_size=56,
    hkl_fusion="xattn",          # xattn | concat
    hkl_input="tokens",          # tokens | hidden (capacity control)
    hkl_inject="encoder_output", # encoder_output | embedding
    hkl_alpha_init=0.0,
    hkl_freeze_backbone=False,
    hkl_prosody_aux=False,
    hkl_prosody_weight=0.1,
    frontend_version="unknown",
)


class HKLVitsConfig(VitsConfig):
    model_type = "hkl_vits"

    def __init__(self, **kwargs):
        for k, v in HKL_DEFAULTS.items():
            setattr(self, k, kwargs.pop(k, v))
        super().__init__(**kwargs)
        if self.hkl_fusion not in ("xattn", "concat"):
            raise ValueError(f"hkl_fusion must be xattn|concat, got {self.hkl_fusion}")
        if self.hkl_input not in ("tokens", "hidden"):
            raise ValueError(f"hkl_input must be tokens|hidden, got {self.hkl_input}")
        if self.hkl_inject not in ("encoder_output", "embedding"):
            raise ValueError(f"hkl_inject must be encoder_output|embedding, got {self.hkl_inject}")


# ----------------------------------------------------------------------------- branch
def sinusoidal_positions(length: int, dim: int, device, dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class HKLBranch(nn.Module):
    """Grapheme Transformer + phoneme BiLSTM + fusion -> delta added to the MMS encoder states."""

    def __init__(self, config: HKLVitsConfig):
        super().__init__()
        d = config.hkl_hidden
        self.config = config
        self.input_mode = config.hkl_input
        if self.input_mode == "tokens":
            self.g_embed = nn.Embedding(config.vocab_size, d, padding_idx=config.pad_token_id)
        else:
            self.g_in = nn.Linear(config.hidden_size, d)
        layer = nn.TransformerEncoderLayer(d, config.hkl_heads, 4 * d, config.hkl_dropout,
                                           batch_first=True, norm_first=True)
        self.g_encoder = nn.TransformerEncoder(layer, config.hkl_grapheme_layers, enable_nested_tensor=False)
        self.g_norm = nn.LayerNorm(d)

        self.use_phoneme = bool(config.hkl_use_phoneme_branch) and self.input_mode == "tokens"
        if self.use_phoneme:
            self.p_embed = nn.Embedding(config.hkl_phoneme_vocab_size, d, padding_idx=0)
            self.p_lstm = nn.LSTM(d, d // 2, config.hkl_phoneme_lstm_layers, batch_first=True, bidirectional=True,
                                  dropout=config.hkl_dropout if config.hkl_phoneme_lstm_layers > 1 else 0.0)
            if config.hkl_fusion == "xattn":
                self.fusion_attn = nn.MultiheadAttention(d, config.hkl_heads, dropout=config.hkl_dropout, batch_first=True)
            else:
                self.fusion_proj = nn.Linear(2 * d, d)
            self.fusion_norm = nn.LayerNorm(d)

        self.dropout = nn.Dropout(config.hkl_dropout)
        self.adapter = nn.Linear(d, config.hidden_size)          # normal init; alpha gates it
        self.alpha = nn.Parameter(torch.tensor(float(config.hkl_alpha_init)))

    # --- pieces
    def _grapheme(self, input_ids: torch.Tensor, mask: torch.Tensor, hidden: Optional[torch.Tensor]) -> torch.Tensor:
        if self.input_mode == "tokens":
            x = self.g_embed(input_ids)
        else:
            x = self.g_in(hidden)
        x = x + sinusoidal_positions(x.size(1), x.size(2), x.device, x.dtype).unsqueeze(0)
        x = self.dropout(x)
        x = self.g_encoder(x, src_key_padding_mask=~mask)
        return self.g_norm(x) * mask.unsqueeze(-1).to(x.dtype)

    def _phoneme(self, phoneme_ids: torch.Tensor, pmask: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.p_embed(phoneme_ids))
        lengths = pmask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.p_lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=phoneme_ids.size(1))
        return out * pmask.unsqueeze(-1).to(out.dtype)

    def _fuse(self, g: torch.Tensor, gmask: torch.Tensor, p: torch.Tensor, pmask: torch.Tensor) -> torch.Tensor:
        if self.config.hkl_fusion == "xattn":
            attn_out, _ = self.fusion_attn(g, p, p, key_padding_mask=~pmask, need_weights=False)
            f = self.fusion_norm(g + self.dropout(attn_out))
        else:
            # length-interpolate each sample's valid phoneme states onto its grapheme length
            B, T, d = g.shape
            p_al = g.new_zeros(B, T, d)
            glen, plen = gmask.sum(1), pmask.sum(1)
            for b in range(B):
                lg, lp = int(glen[b]), int(plen[b])
                if lg == 0 or lp == 0:
                    continue
                p_al[b, :lg] = F.interpolate(p[b, :lp].transpose(0, 1).unsqueeze(0), size=lg,
                                             mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
            f = self.fusion_norm(self.fusion_proj(torch.cat([g, p_al], dim=-1)))
        return f * gmask.unsqueeze(-1).to(f.dtype)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, hidden: Optional[torch.Tensor] = None,
                phoneme_ids: Optional[torch.Tensor] = None, phoneme_attention_mask: Optional[torch.Tensor] = None):
        gmask = attention_mask.bool()
        g = self._grapheme(input_ids, gmask, hidden)
        if self.use_phoneme:
            if phoneme_ids is None:
                raise ValueError("phoneme_ids are required when the phoneme branch is enabled")
            if phoneme_attention_mask is None:
                pmask = phoneme_ids.ne(0)
            else:
                pmask = phoneme_attention_mask.bool()
            empty = ~pmask.any(dim=1)
            if empty.any():
                pmask = pmask.clone()
                pmask[empty, 0] = True
            p = self._phoneme(phoneme_ids, pmask)
            f = self._fuse(g, gmask, p, pmask)
        else:
            f = g
        delta = self.alpha * self.adapter(self.dropout(f)) * gmask.unsqueeze(-1).to(g.dtype)
        return delta


# ----------------------------------------------------------------------------- text encoder
class HKLVitsTextEncoder(VitsTextEncoder):
    """VitsTextEncoder with the HKL delta added before the prior projection (or at the embedding)."""

    def __init__(self, config: HKLVitsConfig):
        super().__init__(config)
        self.hkl = HKLBranch(config) if config.hkl_enabled else None
        self._hkl_inputs: dict[str, Optional[torch.Tensor]] = {}
        self.last_hidden_prime: Optional[torch.Tensor] = None
        self.last_stats: dict[str, float] = {}
        self.backbone_frozen = False

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("hkl.")]

    def freeze_backbone(self) -> None:
        """Keep the pretrained MMS text encoder exactly as it is; the HKL encoder still trains."""
        for p in self.backbone_parameters():
            p.requires_grad_(False)
        self.backbone_frozen = True
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone_frozen:          # no dropout in frozen layers
            self.encoder.eval()
        return self

    def set_hkl_inputs(self, phoneme_ids=None, phoneme_attention_mask=None) -> None:
        self._hkl_inputs = {"phoneme_ids": phoneme_ids, "phoneme_attention_mask": phoneme_attention_mask}

    def forward(self, input_ids, padding_mask, attention_mask=None, output_attentions=None,
                output_hidden_states=None, return_dict=True):
        hidden_states = self.embed_tokens(input_ids) * math.sqrt(self.config.hidden_size)
        mask2d = padding_mask.squeeze(-1) if padding_mask.dim() == 3 else padding_mask
        if attention_mask is None:
            attention_mask = mask2d
        use_hkl = self.hkl is not None
        if use_hkl and self.config.hkl_inject == "embedding":
            delta = self.hkl(input_ids, attention_mask, hidden=hidden_states, **self._hkl_inputs)
            self._record(delta, hidden_states)
            hidden_states = hidden_states + delta

        encoder_outputs = self.encoder(hidden_states=hidden_states, padding_mask=padding_mask,
                                       attention_mask=attention_mask, output_attentions=output_attentions,
                                       output_hidden_states=output_hidden_states, return_dict=return_dict)
        last_hidden_state = encoder_outputs[0] if not return_dict else encoder_outputs.last_hidden_state

        if use_hkl and self.config.hkl_inject == "encoder_output":
            delta = self.hkl(input_ids, attention_mask, hidden=last_hidden_state, **self._hkl_inputs)
            self._record(delta, last_hidden_state)
            last_hidden_state = last_hidden_state + delta
        self.last_hidden_prime = last_hidden_state

        stats = self.project(last_hidden_state.transpose(1, 2)).transpose(1, 2) * padding_mask
        prior_means, prior_log_variances = torch.split(stats, self.config.flow_size, dim=2)
        if not return_dict:
            return (last_hidden_state, prior_means, prior_log_variances) + encoder_outputs[1:]
        return VitsTextEncoderOutput(last_hidden_state=last_hidden_state, prior_means=prior_means,
                                     prior_log_variances=prior_log_variances,
                                     hidden_states=encoder_outputs.hidden_states, attentions=encoder_outputs.attentions)

    @torch.no_grad()
    def _record(self, delta: torch.Tensor, base: torch.Tensor) -> None:
        self.last_stats = {
            "hkl/alpha": float(self.hkl.alpha.detach()),
            "hkl/delta_ratio": float(delta.norm() / (base.norm() + 1e-8)),
        }


# ----------------------------------------------------------------------------- prosody head
class HKLProsodyHead(nn.Module):
    """Per-token (log-duration, log-F0 z, energy z) regressor on h'. Optional auxiliary loss (P1.4c)."""

    def __init__(self, config: HKLVitsConfig):
        super().__init__()
        d = config.hidden_size
        self.lstm = nn.LSTM(d, d // 2, 1, batch_first=True, bidirectional=True)
        self.out = nn.Linear(d, 3)

    def forward(self, h_prime: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm(h_prime)
        return self.out(x)  # [B, T, 3]


# ----------------------------------------------------------------------------- model
class HKLVitsModelForPreTraining(VitsModelForPreTraining):
    config_class = HKLVitsConfig

    def __init__(self, config: HKLVitsConfig):
        super().__init__(config)
        # Replace the text encoder with the HKL-aware one; parameter names stay identical so the
        # converted MMS checkpoint loads without remapping.
        self.text_encoder = HKLVitsTextEncoder(config)
        self.prosody_head = HKLProsodyHead(config) if (config.hkl_enabled and config.hkl_prosody_aux) else None
        self.post_init()

    # HF may build the model with weight init skipped and then call _init_weights only for the
    # parameters that are missing from the checkpoint (i.e. the HKL branch and prosody head).
    # For those we explicitly re-apply PyTorch's default init (reset_parameters) instead of HF's
    # normal(0, 0.02), and put alpha at its configured start value (0 => step 0 == MMS).
    def _init_weights(self, module):
        if isinstance(module, HKLBranch):
            with torch.no_grad():
                module.alpha.fill_(float(self.config.hkl_alpha_init))
            return
        if isinstance(module, (HKLVitsTextEncoder, HKLProsodyHead)):
            return
        if _inside_hkl(module, self):
            _reset_torch_default(module)
            return
        super()._init_weights(module)

    # ---------------------------------------------------------------- convenience
    @property
    def hkl(self) -> Optional[HKLBranch]:
        return self.text_encoder.hkl

    def hkl_stats(self) -> dict[str, float]:
        return dict(self.text_encoder.last_stats)

    def hkl_parameters(self):
        params = list(self.hkl.parameters()) if self.hkl is not None else []
        if self.prosody_head is not None:
            params += list(self.prosody_head.parameters())
        return params

    def backbone_parameters(self):
        hkl_ids = {id(p) for p in self.hkl_parameters()}
        disc_ids = {id(p) for p in self.discriminator.parameters()} if hasattr(self, "discriminator") else set()
        return [p for p in self.parameters() if id(p) not in hkl_ids and id(p) not in disc_ids]

    def speaker_parameters(self):
        """Speaker embedding + conditioning layers. MMS is single-speaker, so these are always new."""
        return [p for n, p in self.named_parameters()
                if n.startswith(("embed_speaker.", "decoder.cond.", "duration_predictor.cond.")) or ".cond_layer." in n]

    def freeze_backbone(self) -> None:
        """Freeze the pretrained MMS weights; HKL and the newly added speaker layers stay trainable."""
        speaker_ids = {id(p) for p in self.speaker_parameters()}
        for p in self.backbone_parameters():
            if id(p) not in speaker_ids:
                p.requires_grad_(False)

    def freeze_posterior_encoder(self) -> None:
        """Keep the pretrained MMS audio encoder exactly as it is, so training cannot blur its latents.

        Its new speaker layer has random weights, so it is set to add nothing: the encoder gives the MMS output.
        """
        cond = getattr(self.posterior_encoder.wavenet, "cond_layer", None)
        if cond is not None:
            with torch.no_grad():
                (cond.weight_g if hasattr(cond, "weight_g") else cond.weight).zero_()
                cond.bias.zero_()
        for p in self.posterior_encoder.parameters():
            p.requires_grad_(False)

    @contextmanager
    def alpha_zeroed(self):
        """Temporarily set alpha=0 (P2.1c: does zeroing the branch change the output?)."""
        if self.hkl is None:
            yield
            return
        saved = self.hkl.alpha.detach().clone()
        with torch.no_grad():
            self.hkl.alpha.zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                self.hkl.alpha.copy_(saved)

    # ---------------------------------------------------------------- forward
    def forward(self, input_ids=None, attention_mask=None, speaker_id=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, labels=None, labels_attention_mask=None,
                monotonic_alignment_function=None, phoneme_ids=None, phoneme_attention_mask=None):
        self.text_encoder.set_hkl_inputs(phoneme_ids, phoneme_attention_mask)
        try:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, speaker_id=speaker_id,
                                   output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                                   return_dict=return_dict, labels=labels, labels_attention_mask=labels_attention_mask,
                                   monotonic_alignment_function=monotonic_alignment_function)
        finally:
            self.text_encoder.set_hkl_inputs(None, None)

    # ---------------------------------------------------------------- prosody auxiliary loss
    def prosody_aux_loss(self, outputs, f0_frames: torch.Tensor, voiced_frames: torch.Tensor,
                         energy_frames: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """MSE between the prosody head's per-token predictions and MAS-aligned targets.

        outputs: VitsTrainingOutput (needs .attn [B,1,T_frames,T_text] and .input_padding_mask [B,1,T_text]).
        f0_frames / voiced_frames / energy_frames: [B, T_frames] per-frame log-F0, voicing (0/1), log-energy.
        Targets are z-scored per utterance over valid tokens so the loss is speaker-independent.
        """
        if self.prosody_head is None:
            raise RuntimeError("prosody head disabled (hkl_prosody_aux=False)")
        attn = outputs.attn.squeeze(1).transpose(1, 2).float()      # [B, T_text, F]
        tok_mask = outputs.input_padding_mask.squeeze(1).bool()      # [B, T]
        T_f = attn.size(-1)
        f0 = f0_frames[:, :T_f].float(); vo = voiced_frames[:, :T_f].float(); en = energy_frames[:, :T_f].float()
        dur = attn.sum(-1)                                            # [B, T]
        voiced_cnt = (attn * vo.unsqueeze(1)).sum(-1)
        tok_f0 = (attn * (f0 * vo).unsqueeze(1)).sum(-1) / voiced_cnt.clamp(min=1)
        tok_en = (attn * en.unsqueeze(1)).sum(-1) / dur.clamp(min=1)
        f0_valid = tok_mask & (voiced_cnt >= 0.5 * dur.clamp(min=1))

        def zscore(x, m):
            mean = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            var = (((x - mean) ** 2) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            return (x - mean) / (var.sqrt() + 1e-5)

        pred = self.prosody_head(self.text_encoder.last_hidden_prime)      # [B, T, 3]
        t_dur = torch.log(dur.clamp(min=1))
        t_f0 = zscore(tok_f0, f0_valid.float())
        t_en = zscore(tok_en, tok_mask.float())
        m = tok_mask.float(); mf = f0_valid.float()
        l_dur = ((pred[..., 0] - t_dur) ** 2 * m).sum() / m.sum().clamp(min=1)
        l_f0 = ((pred[..., 1] - t_f0) ** 2 * mf).sum() / mf.sum().clamp(min=1)
        l_en = ((pred[..., 2] - t_en) ** 2 * m).sum() / m.sum().clamp(min=1)
        loss = l_dur + l_f0 + l_en
        return loss, {"prosody/dur": float(l_dur.detach()), "prosody/f0": float(l_f0.detach()),
                      "prosody/energy": float(l_en.detach())}


def _reset_torch_default(module: nn.Module) -> None:
    """Re-apply the module's own PyTorch initialisation (leaf modules only)."""
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()
    elif hasattr(module, "_reset_parameters"):  # nn.MultiheadAttention
        module._reset_parameters()


def _inside_hkl(module: nn.Module, model: nn.Module) -> bool:
    """True if ``module`` is a submodule of the HKL branch or the prosody head."""
    roots = []
    enc = getattr(model, "text_encoder", None)
    if enc is not None and getattr(enc, "hkl", None) is not None:
        roots.append(enc.hkl)
    if getattr(model, "prosody_head", None) is not None:
        roots.append(model.prosody_head)
    for r in roots:
        for m in r.modules():
            if m is module:
                return True
    return False


# ----------------------------------------------------------------------------- helpers
def count_parameters(model: HKLVitsModelForPreTraining) -> dict[str, int]:
    def n(params):
        return sum(p.numel() for p in params)

    out = {
        "total": n(model.parameters()),
        "trainable": n(p for p in model.parameters() if p.requires_grad),
        "hkl_branch": n(model.hkl.parameters()) if model.hkl is not None else 0,
        "prosody_head": n(model.prosody_head.parameters()) if model.prosody_head is not None else 0,
        "discriminator": n(model.discriminator.parameters()) if hasattr(model, "discriminator") else 0,
        "text_encoder_backbone": n(p for name, p in model.text_encoder.named_parameters() if not name.startswith("hkl.")),
        "speaker_embedding": n(model.embed_speaker.parameters()) if hasattr(model, "embed_speaker") else 0,
    }
    out["generator_total"] = out["total"] - out["discriminator"]
    out["generator_backbone"] = out["generator_total"] - out["hkl_branch"] - out["prosody_head"]
    return out


def load_hkl_model(path: str, config_overrides: Optional[dict] = None, **from_pretrained_kwargs) -> HKLVitsModelForPreTraining:
    """Load a converted MMS checkpoint (or a trained HKL checkpoint) as an HKL model.

    ``config_overrides`` sets the hkl_* fields when starting from a plain MMS checkpoint.
    """
    config = HKLVitsConfig.from_pretrained(path)
    for k, v in (config_overrides or {}).items():
        setattr(config, k, v)
    model = HKLVitsModelForPreTraining.from_pretrained(path, config=config, **from_pretrained_kwargs)
    return model
