"""Turn ANY corpus into a ready-to-train dataset, from one simple table.

Input: a CSV/TSV/pipe-separated UTF-8 file with a header and one row per recording:

    speaker,wav_path,text
    ravi,clips/0001.wav,ನಮಸ್ಕಾರ. ಹೇಗಿದ್ದೀರಿ?

    speaker   (or author, speaker_id, spk)        any name; not needed if --speaker is given
    wav_path  (or wave_path, audio, path, file)   absolute, or relative to the table; wav/flac/ogg/mp3, any rate
    text      (or transcript, sentence)           what is said, in Kannada
    id        optional, unique clip name          (default: made from the audio file name)
    split     optional, train / val / test        (default: chosen automatically)

Corpora in other layouts are first converted to this table with convert_corpus.py.

One command then does everything:
  1. checks every row; bad rows go to dataset/<name>_16k/skipped.csv with a reason, and the
     build stops if more than --max_skip_frac of the corpus is bad;
  2. converts audio to 16 kHz mono, trims silence, levels loudness (same code as OpenSLR-79);
  3. splits into train/val/test: seeded, per speaker, and never the same sentence in two sets;
  4. writes manifests/<name>/ (commit this) and dataset/hf_<name>/ (the training input);
  5. verifies the result.

Split rules: about --test_frac / --val_frac of each speaker's clips, at most --max_test / --max_val
clips in total. Speakers with fewer than 10 clips and transcripts with digits or Latin letters stay in
train. A `split` column is respected: if the table names test (or val) rows, no other rows are added to
that set, and other rows with the same sentence are left out of the dataset. val/test are frozen once built.

Usage:
    python src/research/data/build_dataset.py --input my_corpus/metadata.csv --name my_corpus [--workers 8]
    python src/research/data/build_dataset.py --input ... --name ... --check_only     # step 1, text checks only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import FRONTEND_VERSION, KannadaNormalizer  # noqa: E402
from research.data.common import (  # noqa: E402
    DEFAULT_DATASET,
    REPO_ROOT,
    SPLIT_SEED,
    TARGET_SR,
    DatasetPaths,
    dataset_paths,
    is_special_transcript,
    nfc,
    read_csv,
    sha256_of,
    write_csv,
)
from research.data.make_split import MANIFEST_FIELDS, MIN_UTTS_FOR_EVAL, TEST_FRAC, VAL_FRAC  # noqa: E402
from research.data.prepare_openslr79 import condition_audio  # noqa: E402

COLUMN_ALIASES = {
    "speaker": ("speaker", "author", "speaker_id", "speaker_name", "spk"),
    "wav_path": ("wav_path", "wave_path", "wav", "wave", "audio", "audio_path", "audio_file", "path", "file", "filename"),
    "text": ("text", "transcript", "transcription", "sentence"),
    "id": ("id", "utt_id"),
    "split": ("split", "set", "subset"),
}
SPLIT_ALIASES = {"": "", "train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
                 "dev": "val", "test": "test"}
# must match the defaults of train_hkl.py, which would silently drop such clips
MIN_DURATION_S, MAX_DURATION_S, MAX_TOKENS = 0.5, 20.0, 500
MAX_TEST, MAX_VAL = 500, 200
SILENCE_PEAK = 1e-3
SPLITS = ("train", "val", "test")
_KANNADA_LETTER = re.compile(r"[ಅ-ಹೞೠೡ]")
_NOT_KANNADA = re.compile(r"[^ಀ-೿]")
_LATIN = re.compile(r"[A-Za-z]")


# ------------------------------------------------------------------------------ input table
def read_input_table(path: Path) -> tuple[list[dict], set[str]]:
    """-> (rows with canonical column names plus ``line``, the set of canonical columns present)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        delim = max("\t|,;", key=header.count)
        quoting = csv.QUOTE_NONE if delim in "\t|" else csv.QUOTE_MINIMAL
        reader = csv.DictReader(f, delimiter=delim, quoting=quoting)
        names = {(c or "").strip().lower().lstrip("\ufeff"): c for c in reader.fieldnames or []}
        columns = {}
        for canon, aliases in COLUMN_ALIASES.items():
            hit = next((names[a] for a in aliases if a in names), None)
            if hit is not None:
                columns[canon] = hit
        missing = {"wav_path", "text"} - set(columns)
        if missing:
            raise SystemExit(f"{path}: no column for {sorted(missing)}. The first line must be a header such as "
                             f"'speaker,wav_path,text'; found {list(names)}")
        rows = []
        for r in reader:
            row = {canon: (r.get(col) or "").strip() for canon, col in columns.items()}
            row["line"] = reader.line_num
            row["extra_columns"] = None in r
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows, set(columns)


def make_ids(rows: list[dict]) -> None:
    """Give every row a unique, file-name-safe id that does not depend on the row order."""
    def safe(s: str) -> str:
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._")[:100]
        return s if re.search(r"[A-Za-z0-9]", s) else ""

    def digest(r: dict) -> str:
        return hashlib.sha256(f"{r['speaker']}|{r['wav_path']}|{r.get('id', '')}".encode("utf-8")).hexdigest()[:10]

    # Each round only touches ids that still collide. Compared in lower case: Windows file names ignore case.
    for r in rows:
        r["utt_id"] = safe(r.get("id") or Path(r["wav_path"].replace("\\", "/")).stem) or digest(r)
    for rename in (lambda r: f"{safe(r['speaker']) or 'spk'}_{r['utt_id']}", lambda r: f"{r['utt_id']}_{digest(r)}"):
        counts = Counter(r["utt_id"].lower() for r in rows)
        for r in rows:
            if counts[r["utt_id"].lower()] > 1:
                r["utt_id"] = rename(r)
    dup = [i for i, n in Counter(r["utt_id"].lower() for r in rows).items() if n > 1]
    if dup:
        raise SystemExit(f"could not make unique ids for {dup[:5]}; add an 'id' column")


def check_rows(rows: list[dict], base: Path, default_speaker: str | None) -> tuple[list[dict], list[dict]]:
    """Everything that can be checked without decoding audio -> (good rows, skipped rows)."""
    normalizer = KannadaNormalizer()
    good, skipped, seen_audio = [], [], set()
    for r in rows:
        r["speaker"] = nfc(r.get("speaker") or default_speaker or "")
        r["text"] = re.sub(r"\s+", " ", nfc(r["text"])).strip()
        reason = None
        if r["extra_columns"]:
            reason = "too many columns (put text that contains the separator in double quotes)"
        elif not r["speaker"]:
            reason = "no speaker"
        elif not r["wav_path"]:
            reason = "no audio path"
        elif not r["text"]:
            reason = "no text"
        elif r.get("split", "").lower() not in SPLIT_ALIASES:
            raise SystemExit(f"line {r['line']}: split must be train, val, test or empty, not {r['split']!r}")
        else:
            r["split"] = SPLIT_ALIASES[r.get("split", "").lower()]
            src = Path(r["wav_path"].replace("\\", "/"))
            r["source"] = src if src.is_absolute() else base / src
            normalized = normalizer.normalize(r["text"])
            r["key"] = _NOT_KANNADA.sub("", normalized)  # same words, whatever the spacing or punctuation
            if not _KANNADA_LETTER.search(r["key"]):
                reason = "no Kannada text"
            elif _LATIN.search(normalized):
                reason = "Latin word the front-end cannot read"
            elif 2 * len(re.sub(r"[.,?]", "", normalized)) + 1 >= MAX_TOKENS:
                reason = f"text too long (about {MAX_TOKENS // 2} characters is the limit)"
            elif not r["source"].is_file():
                reason = "audio file not found"
            else:
                audio = str(r["source"].resolve()).lower()
                if audio in seen_audio:
                    reason = "audio file listed twice"
                seen_audio.add(audio)
        if reason:
            skipped.append({**r, "reason": reason})
        else:
            good.append(r)
    return good, skipped


# ------------------------------------------------------------------------------ audio
def _process_clip(job: tuple[str, str]) -> dict:
    """Worker: (source, destination) -> audio metadata, or {"reason": ...} if the clip is unusable."""
    import numpy as np
    import soundfile as sf

    source, dest = job
    try:
        audio, info = condition_audio(source)
    except Exception as e:  # any broken file must be reported, not stop a 40-hour build
        return {"reason": "unreadable audio", "detail": f"{type(e).__name__}: {e}"[:200]}
    if not len(audio) or not np.isfinite(audio).all():
        return {"reason": "empty or corrupt audio"}
    # undo the loudness gain: was there any signal in the recording?
    if info["peak_out"] / 10 ** (info["gain_db"] / 20) < SILENCE_PEAK:
        return {"reason": "silent audio"}
    seconds = len(audio) / TARGET_SR
    if not MIN_DURATION_S < seconds < MAX_DURATION_S:
        return {"reason": f"shorter than {MIN_DURATION_S} s" if seconds <= MIN_DURATION_S else f"longer than {MAX_DURATION_S:g} s",
                "detail": f"{seconds:.2f} s"}
    sf.write(dest, audio, TARGET_SR, subtype="PCM_16")
    return info


# ------------------------------------------------------------------------------ split
def assign_splits(rows: list[dict], test_frac: float = TEST_FRAC, val_frac: float = VAL_FRAC, max_test: int = MAX_TEST,
                  max_val: int = MAX_VAL, seed: int = SPLIT_SEED) -> tuple[dict[str, str], list[str], dict]:
    """rows need utt_id, speaker, key, text, split -> ({utt_id: split}, ids left out, notes).

    Whole sentence groups (rows with the same ``key``) move together, so a sentence is never in two sets.
    """
    rows = sorted(rows, key=lambda r: r["utt_id"])  # independent of the input order
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["key"]].append(r)
    n_speaker = Counter(r["speaker"] for r in rows)
    given = {s: any(r["split"] == s for r in rows) for s in SPLITS}

    assign: dict[str, str] = {}
    left_out: list[str] = []
    free: list[str] = []        # groups the automatic split may use
    for key, group in groups.items():
        wanted = {r["split"] for r in group}
        held = "test" if "test" in wanted else "val" if "val" in wanted else None
        if held:  # the named rows stay; the same sentence must not appear anywhere else
            for r in group:
                if r["split"] == held:
                    assign[r["utt_id"]] = held
                else:
                    left_out.append(r["utt_id"])
        else:
            for r in group:
                assign[r["utt_id"]] = "train"
            if "train" not in wanted and not any(is_special_transcript(r["text"]) for r in group) \
                    and all(n_speaker[r["speaker"]] >= MIN_UTTS_FOR_EVAL for r in group):
                free.append(key)

    rng = random.Random(seed)
    eligible = sorted(s for s, n in n_speaker.items() if n >= MIN_UTTS_FOR_EVAL)
    n_eligible = sum(n_speaker[s] for s in eligible)
    for split, frac, cap in (("test", test_frac, max_test), ("val", val_frac, max_val)):
        if given[split]:
            continue
        scale = min(1.0, cap / max(1.0, frac * n_eligible))
        rng.shuffle(free)
        free.sort(key=lambda k: len(groups[k]))  # stable: sentences read once are used first
        by_speaker: dict[str, list[str]] = defaultdict(list)
        for k in free:
            for s in sorted({r["speaker"] for r in groups[k]}):
                by_speaker[s].append(k)
        order = list(eligible)
        rng.shuffle(order)
        taken: set[str] = set()
        count: Counter = Counter()
        for s in order:
            target = max(1, round(frac * scale * n_speaker[s]))
            for k in by_speaker[s]:
                if count[s] >= target or sum(count.values()) >= cap:
                    break
                if k in taken:
                    continue
                taken.add(k)
                for r in groups[k]:
                    assign[r["utt_id"]] = split
                    count[r["speaker"]] += 1
        free = [k for k in free if k not in taken]
    return assign, left_out, {"given_by_table": [s for s in ("val", "test") if given[s]]}


# ------------------------------------------------------------------------------ build
def _stop_if_too_many(skipped: list[dict], total: int, max_frac: float, log: Path) -> None:
    fields = ["line", "id", "speaker", "wav_path", "reason", "detail", "text"]
    write_csv(log, skipped, fields)
    if not skipped:
        return
    print(f"  skipped {len(skipped)} of {total} rows (details: {log})")
    for reason, n in Counter(r["reason"] for r in skipped).most_common():
        print(f"    {n:6d}  {reason}")
    if len(skipped) > max_frac * total:
        raise SystemExit(f"More than {max_frac:.0%} of the rows are unusable, so something is probably wrong with the "
                         "table or the paths. Fix it, or pass a larger --max_skip_frac if this is expected.")


def build(input_table: Path, name: str, root: Path = REPO_ROOT, speaker: str | None = None, workers: int = 4,
          max_skip_frac: float = 0.05, test_frac: float = TEST_FRAC, val_frac: float = VAL_FRAC, max_test: int = MAX_TEST,
          max_val: int = MAX_VAL, allow_resplit: bool = False, check_only: bool = False, export: bool = True) -> DatasetPaths:
    if name == DEFAULT_DATASET:
        raise SystemExit(f"{name!r} is the committed OpenSLR-79 dataset and its split is fixed; choose another name")
    paths = dataset_paths(name, root)
    input_table = Path(input_table).resolve()
    if not input_table.is_file():
        raise SystemExit(f"{input_table} not found")
    t0 = time.time()

    report_path = paths.manifests / "split_report.json"
    input_sha = sha256_of(input_table)
    if report_path.exists() and not allow_resplit and not check_only:
        old = json.loads(report_path.read_text(encoding="utf-8")).get("input_sha256")
        if old != input_sha:
            raise SystemExit(f"Dataset {name!r} was already built from a different table. Use a new --name, or "
                             "--allow_resplit to replace it (results from the old split are then no longer comparable).")

    print(f"1/5 checking {input_table}")
    rows, columns = read_input_table(input_table)
    if "speaker" not in columns and not speaker:
        raise SystemExit("The table has no speaker column. Add one, or pass --speaker NAME if there is one speaker.")
    total = len(rows)
    skip_log = paths.prepared / "skipped.csv"
    good, skipped = check_rows(rows, input_table.parent, speaker)
    _stop_if_too_many(skipped, total, max_skip_frac, skip_log)
    print(f"  {len(good)} usable rows, {len({r['speaker'] for r in good})} speaker(s)")
    if check_only:
        return paths
    make_ids(good)

    wav_dir = paths.prepared / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    print(f"2/5 converting audio -> {wav_dir}")
    jobs = [(str(r["source"]), str(wav_dir / f"{r['utt_id']}.wav")) for r in good]
    kept = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (r, info) in enumerate(zip(good, ex.map(_process_clip, jobs, chunksize=16)), 1):
            if "reason" in info:
                skipped.append({**r, **info})
            else:
                kept.append({**r, **info})
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
    _stop_if_too_many(skipped, total, max_skip_frac, skip_log)

    print("3/5 splitting")
    assign, left_out, notes = assign_splits(kept, test_frac, val_frac, max_test, max_val)
    if left_out:
        print(f"  left out {len(left_out)} clips whose sentence is in the val/test set named by the table")
    speakers = sorted({r["speaker"] for r in kept if r["utt_id"] in assign})
    speaker_idx = {s: i for i, s in enumerate(speakers)}
    key_counts = Counter(r["key"] for r in kept)
    splits: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for r in sorted(kept, key=lambda r: r["utt_id"]):
        if r["utt_id"] in assign:
            splits[assign[r["utt_id"]]].append({
                "id": r["utt_id"], "speaker": r["speaker"], "speaker_idx": speaker_idx[r["speaker"]],
                "wav_path": f"{paths.prepared.relative_to(root).as_posix()}/wavs/{r['utt_id']}.wav",
                "text_raw": r["text"], "text_clean": r["text"], "duration_s": r["duration_s"],
                "special": int(is_special_transcript(r["text"])), "text_repeated": int(key_counts[r["key"]] > 1),
            })
    empty = [s for s in SPLITS if not splits[s]]
    if empty:
        raise SystemExit(f"No clips for {', '.join(empty)}. The automatic split needs a speaker with at least "
                         f"{MIN_UTTS_FOR_EVAL} usable clips; otherwise set the 'split' column yourself.")
    unseen = {r["speaker"] for s in ("val", "test") for r in splits[s]} - {r["speaker"] for r in splits["train"]}
    if unseen:
        raise SystemExit(f"Speaker(s) {sorted(unseen)[:10]} have val/test clips but no training clips, so no model "
                         "could speak with their voice. Give them training clips or remove them.")
    if not allow_resplit:
        for s in ("val", "test"):
            old_csv = paths.manifests / f"{s}.csv"
            if old_csv.exists() and [(r["id"], r["text_raw"]) for r in read_csv(old_csv)] != [(r["id"], r["text_raw"]) for r in splits[s]]:
                raise SystemExit(f"The frozen {s} set would change (different options or audio?); refusing. "
                                 "Use a new --name, or --allow_resplit if this is intended.")

    print(f"4/5 writing {paths.manifests}")
    write_csv(paths.prepared / "metadata.csv", [{**r, "id": r["utt_id"], "source_path": r["wav_path"]} for r in kept],
              ["id", "speaker", "text", "source_path", "source_sr", "duration_raw_s", "duration_s", "trim_start_s",
               "trim_end_s", "trim_fallback", "gain_db", "peak_out"])

    def write_json(path: Path, obj: dict) -> None:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    def hours(rs: list[dict], field: str = "duration_s") -> float:
        return round(sum(float(r[field]) for r in rs) / 3600, 4)

    from research.data import prepare_openslr79 as prep
    write_json(paths.prepared / "prepare_log.json", {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "input": str(input_table), "n_utterances": len(kept),
        "n_speakers": len(speakers), "target_sr": TARGET_SR, "trim_top_db": prep.TRIM_TOP_DB,
        "trim_margin_s": prep.TRIM_MARGIN_S, "target_rms_dbfs": prep.TARGET_RMS_DBFS, "peak_limit": prep.PEAK_LIMIT,
        "hours_raw": hours(kept, "duration_raw_s"), "hours_after_trim": hours(kept)})
    for s in SPLITS:
        write_csv(paths.manifests / f"{s}.csv", splits[s], MANIFEST_FIELDS)
    write_json(paths.manifests / "speakers.json", {"speaker_to_idx": speaker_idx, "n_speakers": len(speakers)})
    write_json(report_path, {
        "dataset": name, "input_file": input_table.name, "input_sha256": input_sha, "seed": SPLIT_SEED,
        "test_frac": test_frac, "val_frac": val_frac, "max_test": max_test, "max_val": max_val,
        "min_utts_for_eval": MIN_UTTS_FOR_EVAL, "frontend_version": FRONTEND_VERSION, **notes,
        "n_input_rows": total, "skipped": dict(Counter(r["reason"] for r in skipped)),
        "n_left_out_same_sentence_as_eval": len(left_out), "n_speakers": len(speakers),
        "counts": {s: len(splits[s]) for s in SPLITS}, "hours": {s: hours(splits[s]) for s in SPLITS},
        "speakers_in_split": {s: len({r["speaker"] for r in splits[s]}) for s in SPLITS}})
    names = [f"{s}.csv" for s in SPLITS] + ["speakers.json"]
    rel = paths.manifests.relative_to(root).as_posix()
    (paths.manifests / "SHA256SUMS").write_text(
        "".join(f"{sha256_of(paths.manifests / n)}  {rel}/{n}\n" for n in names), encoding="utf-8", newline="\n")

    print("5/5 verifying and exporting")
    from research.data.verify_data import verify
    check = verify(paths)
    if not check["ok"]:
        raise SystemExit("verification failed:\n" + "\n".join(check["problems"][:20]))
    if export:
        from research.data.export_hf import export as export_hf
        export_hf(paths)
    for s in SPLITS:
        print(f"  {s:5s} {len(splits[s]):6d} clips  {hours(splits[s]):7.2f} h  {len({r['speaker'] for r in splits[s]})} speaker(s)")
    print(f"done in {time.time() - t0:.0f} s. Next: python src/research/configs/make_configs.py --dataset {name} --pilot")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="table with speaker, wav_path, text")
    ap.add_argument("--name", required=True, help="short name for the dataset, e.g. syspin_kn_m")
    ap.add_argument("--speaker", default=None, help="speaker name for rows without one (single-speaker corpora)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_skip_frac", type=float, default=0.05)
    ap.add_argument("--test_frac", type=float, default=TEST_FRAC)
    ap.add_argument("--val_frac", type=float, default=VAL_FRAC)
    ap.add_argument("--max_test", type=int, default=MAX_TEST)
    ap.add_argument("--max_val", type=int, default=MAX_VAL)
    ap.add_argument("--allow_resplit", action="store_true", help="replace an existing dataset, including its frozen val/test")
    ap.add_argument("--check_only", action="store_true", help="check the table and paths, then stop")
    a = ap.parse_args()
    build(a.input, a.name, speaker=a.speaker, workers=a.workers, max_skip_frac=a.max_skip_frac, test_frac=a.test_frac,
          val_frac=a.val_frac, max_test=a.max_test, max_val=a.max_val, allow_resplit=a.allow_resplit, check_only=a.check_only)


if __name__ == "__main__":
    main()
