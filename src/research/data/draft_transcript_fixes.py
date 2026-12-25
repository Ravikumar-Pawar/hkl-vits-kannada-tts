"""P1.2f (part 2): draft ``transcript_fixes.tsv`` for the native annotator.

For every special transcript (src/research/data/special_utts.tsv) this writes the
normalizer's proposed spoken form as ``cleaned`` with ``status=UNVERIFIED``. The annotator
listens to the recording (``wav_path``), corrects ``cleaned`` to what the speaker actually
said, and sets ``status=VERIFIED``. ``make_split.py`` applies only VERIFIED rows.

Never run this with ``--overwrite`` after annotation has started: it keeps existing rows and
only appends ids that are missing.

Usage:
    python src/research/data/draft_transcript_fixes.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import KannadaNormalizer  # noqa: E402

HERE = Path(__file__).resolve().parent
SPECIAL = HERE / "special_utts.tsv"
OUT = HERE / "transcript_fixes.tsv"
HEADER = ["id", "speaker", "reason", "wav_path", "original", "cleaned", "status", "note"]


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"))) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    specials = read_tsv(SPECIAL)
    existing = {r["id"]: r for r in read_tsv(OUT)} if OUT.is_file() and not args.overwrite else {}
    norm = KannadaNormalizer()
    rows = []
    n_new = 0
    for s in specials:
        if s["id"] in existing:
            rows.append(existing[s["id"]])
            continue
        n_new += 1
        rows.append({
            "id": s["id"], "speaker": s["speaker"], "reason": s["reason"],
            "wav_path": f"dataset/openslr79_16k/wavs/{s['id']}.wav",
            "original": s["text"], "cleaned": norm.normalize(s["text"]),
            "status": "UNVERIFIED",
            "note": "machine draft from kannada_frontend normalizer; listen and correct",
        })
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(HEADER) + "\n")
        for r in rows:
            f.write("\t".join(r.get(k, "") for k in HEADER) + "\n")
    print(f"{len(rows)} rows ({n_new} new drafts) -> {OUT}")
    print("verified:", sum(r.get("status") == "VERIFIED" for r in rows))


if __name__ == "__main__":
    main()
