"""P1.7b: intelligibility = CER/WER of a Kannada ASR model on synthesised (or ground-truth) speech.

ASR models:
  * primary  ``facebook/mms-1b-all`` (CTC, language adapter ``kan``)           --asr mms
  * secondary any HF CTC or Whisper Kannada model, e.g. the guide's fine-tuned
    Whisper-small, or an IndicConformer exported to HF                      --asr whisper --asr_model <id>

Reference text = what the audio should say: the normalised transcript (test split) or the
annotator's ``expected_normalized_text`` (targeted set; unverified rows only with
--allow-unverified, and then flagged). Both reference and hypothesis go through
``text_for_scoring`` (NFC, no joiners/punctuation/non-Kannada, collapsed spaces).

Per-utterance output keeps raw edit counts so corpus-level CER (sum edits / sum ref chars) and
utterance-level statistics can both be computed by stats.py.

Usage:
    # synthesised audio of one system
    python src/research/eval/asr_cer.py --set test --wav_dir outputs/S2_s1_20261124/test --out results/eval/S2_s1_20261124/test/asr_mms.csv
    # ground-truth recordings (ASR floor)
    python src/research/eval/asr_cer.py --set test --ground_truth --out results/eval/GT/test/asr_mms.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import SR, load_wav, reference_items, text_for_scoring, write_table  # noqa: E402

FIELDS = ["id", "category", "verified", "ref", "hyp", "ref_chars", "char_edits", "cer", "ref_words", "word_edits", "wer"]


class MMSASR:
    def __init__(self, model_id: str = "facebook/mms-1b-all", lang: str = "kan", device: str | None = None, fp16: bool = True):
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.set_target_lang(lang)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=lang, ignore_mismatched_sizes=True)
        self.model.load_adapter(lang)
        self.dtype = torch.float16 if (fp16 and self.device.startswith("cuda")) else torch.float32
        self.model.to(self.device, dtype=self.dtype).eval()
        self.name = f"{model_id}[{lang}]"

    @torch.no_grad()
    def transcribe(self, wavs: list[np.ndarray]) -> list[str]:
        inputs = self.processor(wavs, sampling_rate=SR, return_tensors="pt", padding=True)
        iv = inputs["input_values"].to(self.device, dtype=self.dtype)
        am = inputs.get("attention_mask")
        logits = self.model(iv, attention_mask=am.to(self.device) if am is not None else None).logits
        ids = torch.argmax(logits.float(), dim=-1)
        return self.processor.batch_decode(ids)


class WhisperASR:
    def __init__(self, model_id: str, language: str = "kannada", device: str | None = None, fp16: bool = True):
        from transformers import pipeline

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = pipeline("automatic-speech-recognition", model=model_id,
                             torch_dtype=torch.float16 if (fp16 and self.device.startswith("cuda")) else torch.float32,
                             device=self.device)
        self.gen = {"language": language, "task": "transcribe"}
        self.name = model_id

    def transcribe(self, wavs: list[np.ndarray]) -> list[str]:
        outs = self.pipe([{"raw": w, "sampling_rate": SR} for w in wavs], generate_kwargs=self.gen, batch_size=len(wavs))
        return [o["text"] for o in outs]


def edit_counts(ref: str, hyp: str) -> tuple[int, int, int, int]:
    import jiwer

    if not ref:
        return 0, len(hyp), 0, len(hyp.split())
    c = jiwer.process_characters(ref, hyp if hyp else " ")
    w = jiwer.process_words(ref, hyp if hyp else "<empty>")
    char_edits = c.substitutions + c.deletions + c.insertions
    word_edits = w.substitutions + w.deletions + w.insertions
    return len(ref), char_edits, len(ref.split()), word_edits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["test", "targeted"], required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav_dir", type=Path)
    src.add_argument("--ground_truth", action="store_true", help="transcribe the reference recordings (test set only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asr", choices=["mms", "whisper", "ctc"], default="mms")
    ap.add_argument("--asr_model", default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--allow-unverified", dest="allow_unverified", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    args = ap.parse_args()

    items = reference_items(args.set, allow_unverified=args.allow_unverified)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"no reference items for set {args.set!r} (targeted rows must be VERIFIED, or pass --allow-unverified)")
    if args.ground_truth:
        if args.set != "test":
            raise SystemExit("--ground_truth only exists for the OpenSLR test split")
        paths = [Path(it["wav_path"]) for it in items]
    else:
        paths = [args.wav_dir / f"{it['id']}.wav" for it in items]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} wavs missing in {args.wav_dir}, e.g. {missing[0]}")

    if args.asr == "mms":
        asr = MMSASR(args.asr_model or "facebook/mms-1b-all", fp16=args.fp16)
    elif args.asr == "whisper":
        asr = WhisperASR(args.asr_model, fp16=args.fp16)
    else:
        asr = MMSASR(args.asr_model, fp16=args.fp16)

    # sort by length for efficient batching, restore order afterwards
    wavs = [load_wav(p) for p in paths]
    order = np.argsort([len(w) for w in wavs])
    hyps = [""] * len(wavs)
    t0 = time.time()
    for s in range(0, len(order), args.batch_size):
        idx = order[s:s + args.batch_size]
        for i, h in zip(idx, asr.transcribe([wavs[i] for i in idx])):
            hyps[i] = h
    elapsed = time.time() - t0

    rows = []
    for it, hyp in zip(items, hyps):
        ref_s, hyp_s = text_for_scoring(it["ref_text"]), text_for_scoring(hyp)
        rc, ce, rw, we = edit_counts(ref_s, hyp_s)
        rows.append({"id": it["id"], "category": it["category"], "verified": int(it["verified"]), "ref": ref_s, "hyp": hyp_s,
                     "ref_chars": rc, "char_edits": ce, "cer": ce / rc if rc else float("nan"),
                     "ref_words": rw, "word_edits": we, "wer": we / rw if rw else float("nan")})
    write_table(args.out, rows, FIELDS)
    meta = args.out.with_suffix(".meta.json")
    import json

    meta.write_text(json.dumps({"asr": asr.name, "set": args.set, "n": len(rows), "ground_truth": args.ground_truth,
                                "wav_dir": str(args.wav_dir) if args.wav_dir else None,
                                "n_unverified_refs": sum(1 for r in rows if not r["verified"]),
                                "elapsed_s": round(elapsed, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    corpus_cer = sum(r["char_edits"] for r in rows) / max(1, sum(r["ref_chars"] for r in rows))
    corpus_wer = sum(r["word_edits"] for r in rows) / max(1, sum(r["ref_words"] for r in rows))
    print(f"{asr.name}: n={len(rows)} corpus CER {100 * corpus_cer:.2f}%  WER {100 * corpus_wer:.2f}%  ({elapsed:.0f}s)")
    if any(not r["verified"] for r in rows):
        print("WARNING: some references are UNVERIFIED drafts; do not report these numbers")
    print("written", args.out)


if __name__ == "__main__":
    main()
