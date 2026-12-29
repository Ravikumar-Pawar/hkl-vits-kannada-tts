"""P1.2b: fixed train/val/test split, stratified by speaker and grouped by sentence text.

Rules (PLAN.md §P1.2b), applied in this order:
  1. Every utterance whose text occurs more than once in the corpus (134 sentences,
     325 utterances) -> train.  No sentence may appear in two splits.
  2. Every "special" transcript (digits / Latin / acronym tags) -> train.  These labels
     are being corrected by hand (transcript_fixes.tsv) and must not be eval items.
  3. Speakers with fewer than MIN_UTTS_FOR_EVAL utterances -> train.
  4. For every other speaker, sample round(TEST_FRAC * n_speaker) test and
     round(VAL_FRAC * n_speaker) val items from that speaker's remaining unique-text
     utterances, with a RNG seeded by SPLIT_SEED (one RNG, speakers in sorted order).
  5. Leave out every train utterance whose words match a val/test sentence once spacing and
     punctuation are ignored. val and test stay exactly as they are.

Inputs:  dataset/openslr79_16k/metadata.csv  (from prepare_openslr79.py)
         src/research/data/transcript_fixes.tsv   (optional; applies cleaned text to train rows)
Outputs: manifests/{train,val,test}.csv, manifests/speakers.json, manifests/split_report.json,
         manifests/SHA256SUMS

Usage:
    python src/research/data/make_split.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import KannadaNormalizer  # noqa: E402
from research.data.common import (  # noqa: E402
    MANIFEST_DIR,
    PREPARED_DIR,
    RAW_TSV_SHA256,
    RAW_ZIP_SHA256,
    SPLIT_SEED,
    is_special_transcript,
    read_csv,
    require_openslr79,
    sentence_key,
    sha256_of,
    write_csv,
)

TEST_FRAC = 0.10
VAL_FRAC = 0.05
MIN_UTTS_FOR_EVAL = 10
FIXES_PATH = Path(__file__).resolve().parent / "transcript_fixes.tsv"

MANIFEST_FIELDS = [
    "id", "speaker", "speaker_idx", "wav_path", "text_raw", "text_clean",
    "duration_s", "special", "text_repeated",
]


def load_fixes(path: Path = FIXES_PATH) -> tuple[dict[str, str], set[str]]:
    """(id -> cleaned text for VERIFIED rows, ids of REJECTED rows). UNVERIFIED rows are ignored."""
    if not path.is_file():
        return {}, set()
    fixes: dict[str, str] = {}
    rejected: set[str] = set()
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            status = row.get("status", "").strip().upper()
            if status == "VERIFIED" and row.get("cleaned"):
                fixes[row["id"]] = row["cleaned"]
            elif status == "REJECTED":
                rejected.add(row["id"])
    return fixes, rejected


def main() -> None:
    require_openslr79("make_split.py")
    meta = read_csv(PREPARED_DIR / "metadata.csv")
    if not meta:
        raise SystemExit("metadata.csv is empty; run prepare_openslr79.py first")

    by_id = {r["id"]: r for r in meta}
    text_counts = Counter(r["text"] for r in meta)
    speaker_counts = Counter(r["speaker"] for r in meta)
    speakers = sorted(speaker_counts)
    speaker_idx = {s: i for i, s in enumerate(speakers)}
    fixes, rejected = load_fixes()

    assign: dict[str, str] = {}
    forced_reason: Counter = Counter()
    for r in meta:
        if text_counts[r["text"]] > 1:
            assign[r["id"]] = "train"; forced_reason["repeated_text"] += 1
        elif is_special_transcript(r["text"]):
            assign[r["id"]] = "train"; forced_reason["special_transcript"] += 1
        elif speaker_counts[r["speaker"]] < MIN_UTTS_FOR_EVAL:
            assign[r["id"]] = "train"; forced_reason["small_speaker"] += 1

    rng = random.Random(SPLIT_SEED)
    pools: dict[str, list[str]] = defaultdict(list)
    for r in meta:
        if r["id"] not in assign:
            pools[r["speaker"]].append(r["id"])

    for spk in speakers:  # sorted order => deterministic
        pool = sorted(pools.get(spk, []))
        if not pool:
            continue
        n_total = speaker_counts[spk]
        n_test = max(1, round(TEST_FRAC * n_total))
        n_val = max(1, round(VAL_FRAC * n_total))
        if n_test + n_val > len(pool):
            n_test = min(n_test, len(pool))
            n_val = max(0, min(n_val, len(pool) - n_test))
        rng.shuffle(pool)
        for u in pool[:n_test]:
            assign[u] = "test"
        for u in pool[n_test:n_test + n_val]:
            assign[u] = "val"
        for u in pool[n_test + n_val:]:
            assign[u] = "train"

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in meta:
        split = assign[r["id"]]
        if r["id"] in rejected:
            if split != "train":
                raise RuntimeError(f"{r['id']} is REJECTED but sits in {split}; rejections are train-only")
            continue  # annotator: audio unusable / does not match the text
        text_clean = fixes.get(r["id"], r["text"])
        if split != "train" and r["id"] in fixes:
            raise RuntimeError(f"transcript fix for {r['id']} but it is in {split}; fixes are train-only")
        splits[split].append({
            "id": r["id"],
            "speaker": r["speaker"],
            "speaker_idx": speaker_idx[r["speaker"]],
            "wav_path": r["wav_path"],
            "text_raw": r["text"],
            "text_clean": text_clean,
            "duration_s": r["duration_s"],
            "special": int(is_special_transcript(r["text"])),
            "text_repeated": int(text_counts[r["text"]] > 1),
        })

    normalizer = KannadaNormalizer()

    def keys(r: dict) -> set[str]:
        return {sentence_key(normalizer.normalize(r[c])) for c in ("text_raw", "text_clean")}

    eval_keys = set().union(*(keys(r) for name in ("val", "test") for r in splits[name]))
    same_words = sorted(r["id"] for r in splits["train"] if keys(r) & eval_keys)
    splits["train"] = [r for r in splits["train"] if r["id"] not in set(same_words)]

    # Integrity checks before writing anything.
    train_texts = {r["text_raw"] for r in splits["train"]}
    for name in ("val", "test"):
        leak = [r["id"] for r in splits[name] if r["text_raw"] in train_texts]
        if leak:
            raise RuntimeError(f"{len(leak)} {name} sentences also occur in train: {leak[:5]}")
        dup = [t for t, n in Counter(r["text_raw"] for r in splits[name]).items() if n > 1]
        if dup:
            raise RuntimeError(f"duplicate sentence inside {name}: {dup[:3]}")
    val_texts = {r["text_raw"] for r in splits["val"]}
    assert not val_texts & {r["text_raw"] for r in splits["test"]}, "val/test share a sentence"
    assert sum(len(v) for v in splits.values()) == len(meta) - len(rejected) - len(same_words)

    # The evaluation sets are frozen: transcript fixes may change train only.
    for name in ("val", "test"):
        old = MANIFEST_DIR / f"{name}.csv"
        if old.exists() and "--allow-resplit" not in sys.argv:
            old_ids = [r["id"] for r in read_csv(old)]
            new_ids = sorted(r["id"] for r in splits[name])
            if sorted(old_ids) != new_ids:
                raise RuntimeError(f"{name} split would change ({len(old_ids)} -> {len(new_ids)} ids); refusing. "
                                   "Pass --allow-resplit only if this is intended and recorded in CLAUDE.md.")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rows.sort(key=lambda r: r["id"])
        write_csv(MANIFEST_DIR / f"{name}.csv", rows, MANIFEST_FIELDS)
    (MANIFEST_DIR / "speakers.json").write_text(
        json.dumps({"speaker_to_idx": speaker_idx, "n_speakers": len(speakers)}, indent=2), encoding="utf-8"
    )

    def hours(rows):
        return round(sum(float(r["duration_s"]) for r in rows) / 3600, 4)

    report = {
        "seed": SPLIT_SEED,
        "test_frac": TEST_FRAC,
        "val_frac": VAL_FRAC,
        "min_utts_for_eval": MIN_UTTS_FOR_EVAL,
        "n_utterances": len(meta),
        "n_speakers": len(speakers),
        "forced_to_train": dict(forced_reason),
        "n_transcript_fixes_applied": len(fixes),
        "n_rejected_dropped": len(rejected),
        "rejected_ids": sorted(rejected),
        "n_same_words_as_eval_dropped": len(same_words),
        "same_words_as_eval_ids": same_words,
        "counts": {k: len(v) for k, v in splits.items()},
        "hours": {k: hours(v) for k, v in splits.items()},
        "speakers_in_split": {k: len({r["speaker"] for r in v}) for k, v in splits.items()},
        "per_speaker": {
            s: {k: sum(1 for r in v if r["speaker"] == s) for k, v in splits.items()} for s in speakers
        },
    }
    (MANIFEST_DIR / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    sums = [(RAW_ZIP_SHA256, "dataset/raw/kn_in_male.zip"), (RAW_TSV_SHA256, "dataset/raw/line_index_male.tsv")]
    for name in ("train.csv", "val.csv", "test.csv", "speakers.json"):
        sums.append((sha256_of(MANIFEST_DIR / name), f"manifests/{name}"))
    (MANIFEST_DIR / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for h, p in sums), encoding="utf-8")

    print(json.dumps({k: report[k] for k in ("forced_to_train", "counts", "hours", "speakers_in_split")}, indent=2))
    print("manifests written to", MANIFEST_DIR)


if __name__ == "__main__":
    main()
