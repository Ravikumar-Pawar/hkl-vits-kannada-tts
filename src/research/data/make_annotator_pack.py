"""Build the transcript-fix pack for the native annotator: dataset/annotator_pack.zip

Contents:
  audio/<id>.wav            the ORIGINAL 48 kHz recording (untrimmed, best for listening)
  transcript_fixes.tsv      the worksheet (UTF-8, tab-separated); `audio_file` column points into audio/
  transcript_fixes.csv      the same rows as UTF-8-with-BOM CSV, for people who open it in Excel
  README.txt                where the instructions are

Usage:
    python src/research/data/make_annotator_pack.py
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import RAW_ZIP, REPO_ROOT, verify_raw_files  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXES = HERE / "transcript_fixes.tsv"
OUT = REPO_ROOT / "dataset" / "annotator_pack.zip"
COLUMNS = ["id", "speaker", "reason", "audio_file", "original", "cleaned", "status", "note"]

README = """Kannada transcript check (74 recordings)

1. Open transcript_fixes.tsv in Google Sheets (File > Import > Upload, separator: Tab)
   or LibreOffice Calc (character set UTF-8, separated by Tab).
   Excel users: open transcript_fixes.csv instead.
2. For each row, play audio/<id>.wav, then correct the 'cleaned' column so it says
   exactly what the speaker said, in Kannada words. Set 'status' to VERIFIED or REJECTED.
3. Send the file back in the same format (TSV or CSV). Do not rename or delete columns.

Full instructions: the "Fixing the Kannada Transcripts: Annotator Guide" document.
"""


def main() -> None:
    verify_raw_files()
    with open(FIXES, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["audio_file"] = f"audio/{r['id']}.wav"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP) as src, zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as dst:
        members = {Path(n).stem: n for n in src.namelist() if n.endswith(".wav")}
        for r in rows:
            dst.writestr(f"annotator_pack/audio/{r['id']}.wav", src.read(members[r["id"]]))
        tsv = io.StringIO()
        w = csv.DictWriter(tsv, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
        dst.writestr("annotator_pack/transcript_fixes.tsv", tsv.getvalue().encode("utf-8"))
        csvb = io.StringIO()
        w = csv.DictWriter(csvb, fieldnames=COLUMNS, lineterminator="\r\n", extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
        dst.writestr("annotator_pack/transcript_fixes.csv", ("﻿" + csvb.getvalue()).encode("utf-8"))
        dst.writestr("annotator_pack/README.txt", README.encode("utf-8"))
    print(f"{len(rows)} recordings -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
