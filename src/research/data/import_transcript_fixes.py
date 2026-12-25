"""Check and import the annotator's returned transcript-fix sheet into src/research/data/transcript_fixes.tsv.

Accepts the TSV or the CSV (with or without BOM) from the annotator pack. Refuses the file if:
  * ids differ from the current worksheet (missing, extra or duplicated rows),
  * a status is not VERIFIED / REJECTED / UNVERIFIED,
  * a VERIFIED row has an empty `cleaned`.
Warns (does not refuse) when a VERIFIED `cleaned` still contains digits, Latin letters, `_`, `/`, or
differs a lot in length from the machine draft, so a human can double-check those rows.

After a successful import, run:
    python src/research/data/make_split.py        # applies VERIFIED text, drops REJECTED (train only; val/test unchanged)
    python src/research/data/verify_data.py
    python src/research/data/dataset_stats.py
    python src/research/data/export_hf.py

Usage:
    python src/research/data/import_transcript_fixes.py path/to/returned_file.tsv
"""
from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "transcript_fixes.tsv"
HEADER = ["id", "speaker", "reason", "wav_path", "original", "cleaned", "status", "note"]
STATUSES = {"VERIFIED", "REJECTED", "UNVERIFIED"}
SUSPICIOUS = re.compile(r"[0-9A-Za-z_/೦-೯]")


def read_any(path: Path) -> list[dict]:
    raw = path.read_bytes().decode("utf-8-sig")
    delim = "\t" if path.suffix.lower() == ".tsv" or raw.split("\n", 1)[0].count("\t") >= 3 else ","
    return list(csv.DictReader(raw.splitlines(), delimiter=delim))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    incoming = read_any(Path(sys.argv[1]))
    current = {r["id"]: r for r in read_any(TARGET)}
    errors, warnings = [], []
    ids = [r.get("id", "").strip() for r in incoming]
    if len(ids) != len(set(ids)):
        errors.append("duplicate ids in the returned file")
    if set(ids) != set(current):
        errors.append(f"ids differ: missing {sorted(set(current) - set(ids))[:5]}, extra {sorted(set(ids) - set(current))[:5]}")
    out = []
    for r in incoming:
        rid = r.get("id", "").strip()
        status = (r.get("status") or "").strip().upper()
        cleaned = unicodedata.normalize("NFC", re.sub(r"\s+", " ", (r.get("cleaned") or "")).strip())
        if status not in STATUSES:
            errors.append(f"{rid}: status {status!r} is not one of {sorted(STATUSES)}")
        if status == "VERIFIED" and not cleaned:
            errors.append(f"{rid}: VERIFIED but 'cleaned' is empty")
        if status == "VERIFIED" and SUSPICIOUS.search(cleaned):
            warnings.append(f"{rid}: 'cleaned' still contains digits/Latin/_/ : {cleaned}")
        base = current.get(rid, {})
        if status == "VERIFIED" and base.get("cleaned") and abs(len(cleaned) - len(base["cleaned"])) > 0.3 * len(base["cleaned"]):
            warnings.append(f"{rid}: length changed a lot vs the draft (check): {cleaned}")
        if status == "REJECTED" and not (r.get("note") or "").strip():
            warnings.append(f"{rid}: REJECTED without a note (why?)")
        out.append({**base, "cleaned": cleaned, "status": status, "note": (r.get("note") or "").strip()})
    for w in warnings:
        print("WARNING", w)
    if errors:
        for e in errors:
            print("ERROR", e)
        raise SystemExit("not imported")
    with open(TARGET, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    from collections import Counter

    print("imported:", dict(Counter(r["status"] for r in out)), "->", TARGET)


if __name__ == "__main__":
    main()
