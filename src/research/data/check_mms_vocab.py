"""P1.1d: which characters of our (normalised) transcripts can the MMS-kan tokenizer represent?

The MMS tokenizer is character based (``add_blank=True`` interleaves a blank id) and
silently *drops* characters that are not in its vocabulary. If the normalizer emits a
character MMS drops, that part of the text is simply never spoken. This script lists:

* the tokenizer vocabulary,
* every character in raw and normalised transcripts that MMS drops, with counts,
* the fraction of utterances affected,

and writes ``results/mms_vocab_check.json``. Decisions go into the normalizer's
``keep_punctuation`` default and into PLAN §P1.1d.

Usage:
    python src/research/data/check_mms_vocab.py [--model facebook/mms-tts-kan] [--revision <sha>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import KannadaNormalizer  # noqa: E402
from research.data.common import RESULTS_DIR, read_raw_tsv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/mms-tts-kan")
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    vocab = tok.get_vocab()
    print(f"tokenizer: {type(tok).__name__}, vocab size {len(vocab)}, is_uroman={getattr(tok, 'is_uroman', None)}, "
          f"add_blank={getattr(tok, 'add_blank', None)}, normalize={getattr(tok, 'normalize', None)}")
    chars_in_vocab = {k for k in vocab if len(k) == 1}

    norm = KannadaNormalizer()
    rows = read_raw_tsv()

    def dropped(texts: list[str]) -> tuple[Counter, int]:
        c: Counter = Counter()
        affected = 0
        for t in texts:
            miss = [ch for ch in t if ch not in chars_in_vocab]
            if miss:
                affected += 1
                c.update(miss)
        return c, affected

    raw_texts = [t for _, t in rows]
    norm_texts = [norm.normalize(t) for t in raw_texts]
    raw_drop, raw_aff = dropped(raw_texts)
    norm_drop, norm_aff = dropped(norm_texts)

    # Sanity: does the tokenizer really drop them? Encode a probe string.
    probe = "ಕನ್ನಡ, ನಾಡು. ಏನು? ಹೌದು! ಅರ್ಧ-ದಿನ 'ಸರಿ' ‌ಕ"
    ids = tok(probe)["input_ids"]
    decoded = tok.decode(ids)

    def fmt(c: Counter) -> dict:
        return {f"{ch!r} U+{ord(ch):04X}": n for ch, n in c.most_common()}

    report = {
        "model": args.model,
        "revision": args.revision,
        "vocab_size": len(vocab),
        "vocab_single_chars_sorted": sorted(chars_in_vocab, key=ord),
        "is_uroman": getattr(tok, "is_uroman", None),
        "add_blank": getattr(tok, "add_blank", None),
        "tokenizer_normalize_flag": getattr(tok, "normalize", None),
        "raw_transcripts": {"n": len(rows), "n_affected": raw_aff, "dropped_chars": fmt(raw_drop)},
        "normalized_transcripts": {"n": len(rows), "n_affected": norm_aff, "dropped_chars": fmt(norm_drop)},
        "probe": {"text": probe, "n_ids": len(ids), "decoded": decoded},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "mms_vocab_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("vocab chars:", "".join(report["vocab_single_chars_sorted"]))
    print("raw: affected", raw_aff, "dropped", fmt(raw_drop))
    print("normalized: affected", norm_aff, "dropped", fmt(norm_drop))
    print("probe decoded:", decoded)
    print("written", out)


if __name__ == "__main__":
    main()
