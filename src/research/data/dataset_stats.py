"""P1.2c: the dataset numbers for the paper -> results/dataset_stats.json.

Everything here is computed from manifests/*.csv (which come from the prepared 16 kHz
audio). The ``raw`` block re-reads dataset/raw/line_index_male.tsv so the paper can
also quote the untrimmed corpus size (for other datasets: the prepared metadata.csv).

Usage:
    python src/research/data/dataset_stats.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import (  # noqa: E402
    DATASET,
    DEFAULT_DATASET,
    MANIFEST_DIR,
    PREPARED_DIR,
    RESULTS_DIR,
    is_special_transcript,
    read_csv,
    read_raw_tsv,
)


def _dur_stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "hours": round(sum(values) / 3600, 4),
        "mean_s": round(st.mean(values), 3),
        "median_s": round(st.median(values), 3),
        "min_s": round(min(values), 3),
        "max_s": round(max(values), 3),
        "n_under_2s": sum(v < 2 for v in values),
        "n_over_15s": sum(v > 15 for v in values),
        "n_over_20s": sum(v > 20 for v in values),
    }


def _text_stats(texts: list[str]) -> dict:
    lengths = [len(t) for t in texts]
    words = [len(t.split()) for t in texts]
    chars = Counter(ch for t in texts for ch in t)
    kannada = {ch: n for ch, n in chars.items() if "ಀ" <= ch <= "೿"}
    return {
        "n_unique_sentences": len(set(texts)),
        "chars_mean": round(st.mean(lengths), 2),
        "chars_min": min(lengths),
        "chars_max": max(lengths),
        "words_mean": round(st.mean(words), 2),
        "n_kannada_codepoints": len(kannada),
        "n_special_transcripts": sum(is_special_transcript(t) for t in texts),
        "rare_kannada_chars_lt20": {
            f"{ch} U+{ord(ch):04X} {unicodedata.name(ch, '?')}": n for ch, n in sorted(kannada.items(), key=lambda x: x[1]) if n < 20
        },
    }


def main() -> None:
    splits = {k: read_csv(MANIFEST_DIR / f"{k}.csv") for k in ("train", "val", "test")}
    all_rows = [r for v in splits.values() for r in v]
    meta = {r["id"]: r for r in read_csv(PREPARED_DIR / "metadata.csv")}
    is_default = DATASET == DEFAULT_DATASET
    raw = read_raw_tsv() if is_default else [(i, r["text"]) for i, r in meta.items()]
    source_rates = sorted({int(r["source_sr"]) for r in meta.values()})
    prep_log = json.loads((PREPARED_DIR / "prepare_log.json").read_text(encoding="utf-8"))

    speakers = sorted({r["speaker"] for r in all_rows})
    per_speaker = {
        s: {
            "n_utts": sum(1 for r in all_rows if r["speaker"] == s),
            "minutes": round(sum(float(r["duration_s"]) for r in all_rows if r["speaker"] == s) / 60, 2),
            "splits": {k: sum(1 for r in v if r["speaker"] == s) for k, v in splits.items()},
        }
        for s in speakers
    }
    text_counts = Counter(t for _, t in raw)

    stats = {
        "corpus": "OpenSLR SLR79 kn_in_male (He et al., LREC 2020), licence CC BY-SA 4.0" if is_default else DATASET,
        "source_sample_rate_hz": source_rates[0] if len(source_rates) == 1 else source_rates,
        "prepared_sample_rate_hz": 16000,
        "raw": {
            "n_utterances": len(raw),
            "n_speakers": len(speakers),
            "hours_untrimmed": prep_log["hours_raw"],
            "duration_untrimmed": _dur_stats([float(meta[i]["duration_raw_s"]) for i, _ in raw]),
            "text": _text_stats([t for _, t in raw]),
            "n_sentences_read_by_more_than_one_speaker": sum(1 for n in text_counts.values() if n > 1),
            "n_utterances_with_repeated_sentence": sum(n for n in text_counts.values() if n > 1),
        },
        "prepared": {
            "hours_after_trim": prep_log["hours_after_trim"],
            "trim_top_db": prep_log["trim_top_db"],
            "target_rms_dbfs": prep_log["target_rms_dbfs"],
            "duration": _dur_stats([float(r["duration_s"]) for r in all_rows]),
        },
        "splits": {
            k: {
                "n_utterances": len(v),
                "n_speakers": len({r["speaker"] for r in v}),
                "duration": _dur_stats([float(r["duration_s"]) for r in v]),
                "text": _text_stats([r["text_clean"] for r in v]),
            }
            for k, v in splits.items()
        },
        "per_speaker": per_speaker,
        "top_speakers_by_utts": sorted(((s, d["n_utts"]) for s, d in per_speaker.items()), key=lambda x: -x[1])[:5],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "dataset_stats.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("raw", "prepared")}, indent=2, ensure_ascii=False)[:3000])
    print({k: (v["n_utterances"], v["n_speakers"], v["duration"]["hours"]) for k, v in stats["splits"].items()})
    print("written", out)


if __name__ == "__main__":
    main()
