"""P1.2f (part 1): list every transcript a human must check before it is used as a training label.

"Special" = contains ASCII digits, Kannada digits, Latin letters or the OpenSLR
``_letter`` / ``_letter-en`` acronym tags. The output is the worksheet for the native
annotator: ``src/research/data/special_utts.tsv`` (id, speaker, reason, text).

``draft_transcript_fixes.py`` (run after the P1.3 normalizer exists) turns this list into
a draft ``transcript_fixes.tsv`` with machine-proposed spoken forms marked UNVERIFIED.

Usage:
    python src/research/data/list_special_utts.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import read_raw_tsv, speaker_id_from_utt_id  # noqa: E402

OUT = Path(__file__).resolve().parent / "special_utts.tsv"

REASONS = [
    ("letter_tag", re.compile(r"_letter(?:-en)?")),
    ("ascii_digit", re.compile(r"[0-9]")),
    ("kannada_digit", re.compile(r"[೦-೯]")),
    ("latin", re.compile(r"[A-Za-z]")),
    ("slash", re.compile(r"/")),
]


def main() -> None:
    rows = read_raw_tsv()
    out_rows = []
    for utt_id, text in rows:
        reasons = [name for name, rx in REASONS if rx.search(text)]
        # "latin" is implied by letter_tag; keep the list short and specific.
        if "letter_tag" in reasons and "latin" in reasons and not re.search(r"[A-Za-z]", re.sub(r"_letter(?:-en)?", "", text)):
            reasons.remove("latin")
        if reasons:
            out_rows.append((utt_id, speaker_id_from_utt_id(utt_id), "+".join(reasons), text))

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tspeaker\treason\ttext\n")
        for r in out_rows:
            f.write("\t".join(r) + "\n")

    from collections import Counter

    c = Counter()
    for _, _, reason, _ in out_rows:
        for part in reason.split("+"):
            c[part] += 1
    print(f"{len(out_rows)} special transcripts written to {OUT}")
    print("by reason:", dict(c))


if __name__ == "__main__":
    main()
