"""P1.4e / P1.7a: one synthesizer for every system, used by the eval pipeline and the web app.

Systems and how to get them:
    S0   --mms facebook/mms-tts-kan --no-normalize        zero-shot MMS on raw text
    S0n  --mms facebook/mms-tts-kan                       zero-shot MMS + kannada_frontend normalizer
    S1/S2/A*  --ckpt results/runs/<run_id>/best          trained checkpoints (train_hkl.py)
    A5   --ckpt .../best --no-normalize                   trained system with the normalizer switched off
    P2.1c  --alpha-zero                                   trained HKL system with alpha forced to 0

Determinism: each utterance is synthesised with seed = base_seed + int(sha256(id)[:8], 16) % 2**31,
so re-running gives identical audio and every system sees the same noise sequence per utterance.
noise_scale / noise_scale_duration / speaking_rate are taken from the model config and logged.

CLI:
    python src/research/hkl/synthesize.py --ckpt results/runs/S2_s1_20261124/best \
        --manifest manifests/test.csv --out_dir outputs/S2_s1_20261124/test
    python src/research/hkl/synthesize.py --mms facebook/mms-tts-kan --text "ನಮಸ್ಕಾರ" --out_dir outputs/demo
Manifest formats: manifests/*.csv (id, speaker, text_raw, ...) or src/research/gold/targeted_testset.tsv
(id, category, raw_text, ...). The raw text column is used; normalisation is applied here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
REPO = SRC.parent
for p in (SRC, REPO / "third_party" / "finetune-hf-vits"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kannada_frontend import FRONTEND_VERSION, KannadaG2P, KannadaNormalizer, PhonemeTokenizer  # noqa: E402
from research.hkl import pauses  # noqa: E402

MMS_REVISION = "30e3c5d533e8c559c10bf0d25637fea51b95bd7c"


def utterance_seed(utt_id: str, base_seed: int = 1234) -> int:
    return (base_seed + int(hashlib.sha256(utt_id.encode("utf-8")).hexdigest()[:8], 16)) % (2**31)


@dataclass
class SynthResult:
    waveform: np.ndarray
    sampling_rate: int
    normalized_text: str
    phones: str
    seconds: float
    latency_s: float
    speaker_idx: Optional[int]


class Synthesizer:
    def __init__(self, model, tokenizer, kind: str, device: str, speaker_map: Optional[dict] = None,
                 phoneme_tokenizer: Optional[PhonemeTokenizer] = None, name: str = ""):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.kind = kind  # "hkl" | "mms"
        self.device = device
        self.speaker_map = {str(k): int(v) for k, v in (speaker_map or {}).items()}  # speaker name -> index
        self.normalizer = KannadaNormalizer()
        self.g2p = KannadaG2P()
        self.phoneme_tokenizer = phoneme_tokenizer or PhonemeTokenizer()
        self.name = name
        self.sampling_rate = int(model.config.sampling_rate)

    # ------------------------------------------------------------------ loaders
    @classmethod
    def from_mms(cls, model_id: str = "facebook/mms-tts-kan", revision: str = MMS_REVISION, device: Optional[str] = None):
        from transformers import AutoTokenizer, VitsModel

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = VitsModel.from_pretrained(model_id, revision=revision)
        return cls(model, tok, "mms", device, name=f"{model_id}@{revision[:8]}")

    @classmethod
    def from_checkpoint(cls, ckpt: str | Path, device: Optional[str] = None):
        """``ckpt`` = results/runs/<run>/best (or last); tokenizer and speaker map are read from the run folder.
        Or the web app's model/ folder, which has all settings in model/config/."""
        from transformers import AutoTokenizer

        from research.hkl.modeling_hkl import HKLVitsConfig, HKLVitsModelForPreTraining

        ckpt = Path(ckpt)
        config_dir = ckpt / "config" if (ckpt / "config" / "config.json").exists() else ckpt
        run_dir = config_dir if config_dir != ckpt else ckpt.parent if (ckpt.parent / "run_info.json").exists() or (ckpt.parent / "vocab.json").exists() else ckpt
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok_dir = ckpt if (ckpt / "vocab.json").exists() else run_dir
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
        model = HKLVitsModelForPreTraining.from_pretrained(str(ckpt), config=HKLVitsConfig.from_pretrained(str(config_dir)))
        if hasattr(model, "discriminator"):
            del model.discriminator  # inference only
        speaker_map = {}
        smap = run_dir / "speaker_map.json"
        if smap.exists():
            speaker_map = json.loads(smap.read_text(encoding="utf-8"))
        ptok = PhonemeTokenizer.load(run_dir / "phoneme_tokenizer.json") if (run_dir / "phoneme_tokenizer.json").exists() else None
        fv = getattr(model.config, "frontend_version", "unknown")
        if fv not in ("unknown", FRONTEND_VERSION):
            print(f"WARNING: checkpoint trained with front-end {fv}, running {FRONTEND_VERSION}", file=sys.stderr)
        return cls(model, tok, "hkl", device, speaker_map=speaker_map, phoneme_tokenizer=ptok, name=str(ckpt))

    # ------------------------------------------------------------------ synthesis
    def speaker_index(self, speaker: Optional[str]) -> Optional[int]:
        if self.kind != "hkl" or getattr(self.model.config, "num_speakers", 1) <= 1:
            return None
        if speaker is None or speaker == "":
            return 0  # no speaker asked for (targeted set, web app)
        for key in (str(speaker), str(speaker).zfill(5)):  # OpenSLR ids: accept 180 for 00180
            if key in self.speaker_map:
                return self.speaker_map[key]
        # never fall back silently: the wrong voice would corrupt every reference metric
        raise ValueError(f"unknown speaker {speaker!r}; this model knows {sorted(self.speaker_map)[:10]}")

    @torch.no_grad()
    def synthesize(self, text: str, speaker: Optional[str] = None, normalize: bool = True, seed: int = 1234,
                   alpha_zero: bool = False) -> SynthResult:
        normalized = self.normalizer.normalize(text) if normalize else text
        enc = self.tokenizer(normalized, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        if ids.size(1) == 0:
            raise ValueError(f"text tokenises to nothing: {text!r}")
        mask = enc["attention_mask"].to(self.device)
        phones = self.g2p.text_to_phones(normalized)
        spk_idx = self.speaker_index(speaker)
        kwargs = {}
        if self.kind == "hkl":
            pid = torch.tensor([self.phoneme_tokenizer.encode(phones) or [self.phoneme_tokenizer.unk_id]], device=self.device)
            kwargs = dict(phoneme_ids=pid, phoneme_attention_mask=pid.ne(0).long())
            if spk_idx is not None:
                kwargs["speaker_id"] = torch.tensor([spk_idx], device=self.device)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if alpha_zero and self.kind == "hkl":
            with self.model.alpha_zeroed():
                out = self.model(input_ids=ids, attention_mask=mask, **kwargs)
        else:
            out = self.model(input_ids=ids, attention_mask=mask, **kwargs)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        wav = out.waveform[0].float().cpu().numpy()
        return SynthResult(wav, self.sampling_rate, normalized, " ".join(phones), len(wav) / self.sampling_rate, latency, spk_idx)

    def speak(self, text: str, speaker: Optional[str] = None, normalize: bool = True, seed: int = 1234) -> SynthResult:
        """Like :meth:`synthesize`, for connected text: with a pause at every punctuation mark (see pauses.py)."""
        normalized = marked = text
        if normalize:   # ":" and ";" are read exactly like a comma, but stay marked because their pause is longer
            normalized = self.normalizer.normalize(text)
            marked = pauses.keep_colons(KannadaNormalizer(keep_punctuation=".,?!:;").normalize(text), normalized)
        sentences = [s for s in pauses.split_sentences(marked) if self.tokenizer(s)["input_ids"]]
        if not sentences:
            raise ValueError(f"text tokenises to nothing: {text!r}")
        config = self.model.config
        frames: list[np.ndarray] = []

        def keep_durations(_module, _inputs, log_duration):  # the same rounding as in the model
            frames.append(torch.ceil(torch.exp(log_duration.float()) / config.speaking_rate).flatten().cpu().numpy())

        hook = self.model.duration_predictor.register_forward_hook(keep_durations)
        try:
            results = [self.synthesize(pauses.as_commas(s), speaker, normalize=False, seed=seed + i) for i, s in enumerate(sentences)]
        finally:
            hook.remove()
        vocab, hop = self.tokenizer.get_vocab(), int(np.prod(config.upsample_rates))
        wavs = [pauses.widen_gaps(r.waveform, r.sampling_rate, pauses.mark_gaps(s, vocab, f, hop))
                for s, r, f in zip(sentences, results, frames)]
        wav = pauses.join_sentences(wavs, self.sampling_rate)
        return SynthResult(wav, self.sampling_rate, normalized, " ".join(r.phones for r in results),
                           len(wav) / self.sampling_rate, sum(r.latency_s for r in results), results[0].speaker_idx)

    def settings(self) -> dict:
        c = self.model.config
        return {"name": self.name, "kind": self.kind, "noise_scale": getattr(c, "noise_scale", None),
                "noise_scale_duration": getattr(c, "noise_scale_duration", None),
                "speaking_rate": getattr(c, "speaking_rate", None), "num_speakers": getattr(c, "num_speakers", 1),
                "frontend_version": FRONTEND_VERSION, "hkl_enabled": getattr(c, "hkl_enabled", False)}


# ---------------------------------------------------------------------- manifest IO
def read_items(path: Path, text_column: Optional[str] = None) -> list[dict]:
    """Return [{id, speaker, text}] from a manifest CSV or a gold TSV."""
    delim = "\t" if path.suffix == ".tsv" else ","
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=delim))
    col = text_column or next(c for c in ("text_raw", "raw_text", "text") if c in rows[0])
    return [{"id": r["id"], "speaker": r.get("speaker"), "text": r[col], "category": r.get("category", "")} for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="trained checkpoint dir (results/runs/<run>/best)")
    src.add_argument("--mms", help="HF model id for zero-shot MMS (S0/S0n)")
    ap.add_argument("--mms_revision", default=MMS_REVISION)
    inp = ap.add_mutually_exclusive_group(required=True)
    inp.add_argument("--manifest", type=Path)
    inp.add_argument("--text")
    ap.add_argument("--text_column", default=None)
    ap.add_argument("--speaker", default=None, help="speaker name (as in the manifest) for --text")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.add_argument("--alpha-zero", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import soundfile as sf

    synth = Synthesizer.from_checkpoint(args.ckpt, args.device) if args.ckpt else Synthesizer.from_mms(args.mms, args.mms_revision, args.device)
    items = read_items(args.manifest, args.text_column) if args.manifest else [{"id": "text", "speaker": args.speaker, "text": args.text, "category": ""}]
    if args.limit:
        items = items[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for i, it in enumerate(items, 1):
        seed = utterance_seed(it["id"], args.seed)
        res = synth.synthesize(it["text"], it["speaker"], normalize=args.normalize, seed=seed, alpha_zero=args.alpha_zero)
        sf.write(args.out_dir / f"{it['id']}.wav", res.waveform, res.sampling_rate, subtype="PCM_16")
        log_rows.append({"id": it["id"], "speaker": it["speaker"] or "", "speaker_idx": "" if res.speaker_idx is None else res.speaker_idx,
                         "category": it["category"], "seed": seed, "text": it["text"], "normalized_text": res.normalized_text,
                         "phones": res.phones, "audio_s": round(res.seconds, 4), "latency_s": round(res.latency_s, 5)})
        if i % 25 == 0 or i == len(items):
            print(f"  {i}/{len(items)}")
    with open(args.out_dir / "synth_log.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader(); w.writerows(log_rows)
    settings = synth.settings() | {"normalize": args.normalize, "alpha_zero": args.alpha_zero, "base_seed": args.seed,
                                   "source": args.ckpt or args.mms, "manifest": str(args.manifest) if args.manifest else None,
                                   "n": len(log_rows), "device": synth.device}
    (args.out_dir / "synth_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", len(log_rows), "wavs to", args.out_dir)


if __name__ == "__main__":
    main()
