"""Shared constants and helpers for the data pipeline.

Everything that more than one data script needs lives here so that the raw-file
hashes, the speaker-id parser and the "special transcript" rule are defined once.

The environment variable HKL_DATASET selects the dataset every script works on. Unset (or
``openslr79``) means the committed OpenSLR-79 corpus and the original paths; any other name
is a dataset made by build_dataset.py, with its own manifests, results and outputs.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # src/research/data/common.py -> repo root
RAW_DIR = REPO_ROOT / "dataset" / "raw"
RAW_ZIP = RAW_DIR / "kn_in_male.zip"
RAW_TSV = RAW_DIR / "line_index_male.tsv"
DEFAULT_DATASET = "openslr79"
_DATASET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class DatasetPaths:
    """Where one dataset lives. ``manifests`` is committed; ``prepared`` and ``hf`` are git-ignored."""

    name: str
    root: Path
    prepared: Path      # 16 kHz wavs + metadata.csv
    manifests: Path     # train/val/test.csv, speakers.json, SHA256SUMS
    hf: Path            # training input (datasets.load_from_disk)
    results: Path       # stats, eval, tables, figures, runs/
    outputs: Path       # synthesised audio
    configs: Path       # generated training configs


def dataset_paths(name: str | None = None, root: Path = REPO_ROOT) -> DatasetPaths:
    name = name or DEFAULT_DATASET
    if not _DATASET_NAME_RE.match(name):
        raise ValueError(f"Bad dataset name {name!r}: use lower-case letters, digits, '-' and '_' (e.g. syspin_kn_m)")
    base = root / "dataset"
    configs = root / "src" / "research" / "configs"
    if name == DEFAULT_DATASET:  # original layout, kept as is
        return DatasetPaths(name, root, base / "openslr79_16k", root / "manifests", base / "hf_openslr79",
                            root / "results", root / "outputs", configs)
    return DatasetPaths(name, root, base / f"{name}_16k", root / "manifests" / name, base / f"hf_{name}",
                        root / "results" / "datasets" / name, root / "outputs" / "datasets" / name, configs / name)


DATASET = os.environ.get("HKL_DATASET", "").strip() or DEFAULT_DATASET
PATHS = dataset_paths(DATASET)
PREPARED_DIR = PATHS.prepared
MANIFEST_DIR = PATHS.manifests
RESULTS_DIR = PATHS.results

# Measured 2026-11-12 (PLAN.md §0.3). The pipeline refuses to run on other files.
RAW_ZIP_SHA256 = "38e3c0c51f792a3655cc8f4747b339df8ec4b1031a0fff590c1a1af6a8bbbcdf"
RAW_TSV_SHA256 = "8608efbbe7432bfb9e5dee5d683891c59bf85b6e9fe9d53a4a0a667803d6813e"
EXPECTED_UTTERANCES = 2214
EXPECTED_SPEAKERS = 36

TARGET_SR = 16000
SPLIT_SEED = 1234

_SPEAKER_RE = re.compile(r"^(?:knm|kn_in_male)_(\d+)_\d+$")

# A transcript is "special" when a human must decide how it was read aloud:
# ASCII digits, Kannada digits, Latin letters (incl. the `_letter-en` acronym tags).
_SPECIAL_RE = re.compile(r"[0-9೦-೯A-Za-z_]")
_NOT_KANNADA_RE = re.compile(r"[^ಀ-೿]")


def require_openslr79(script: str) -> None:
    """Stop OpenSLR-79-only scripts from running while HKL_DATASET points at another dataset."""
    if DATASET != DEFAULT_DATASET:
        raise SystemExit(f"{script} is only for {DEFAULT_DATASET}, but HKL_DATASET={DATASET}. "
                         "Unset HKL_DATASET, or use build_dataset.py for other datasets.")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_raw_files(zip_path: Path = RAW_ZIP, tsv_path: Path = RAW_TSV) -> None:
    for path, expected in ((zip_path, RAW_ZIP_SHA256), (tsv_path, RAW_TSV_SHA256)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw dataset file: {path}")
        got = sha256_of(path)
        if got != expected:
            raise RuntimeError(f"SHA-256 mismatch for {path}\n expected {expected}\n got      {got}")


def speaker_id_from_utt_id(utt_id: str) -> str:
    m = _SPEAKER_RE.match(utt_id)
    if m is None:
        raise ValueError(f"Cannot derive speaker id from utterance id {utt_id!r}")
    return m.group(1)


def is_special_transcript(text: str) -> bool:
    return bool(_SPECIAL_RE.search(text))


def sentence_key(normalized_text: str) -> str:
    """Same words => same key, whatever the spacing or punctuation. Expects KannadaNormalizer output."""
    return _NOT_KANNADA_RE.sub("", normalized_text)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read_raw_tsv(tsv_path: Path = RAW_TSV) -> list[tuple[str, str]]:
    """Return [(utt_id, text)] in file order. Text is NFC-normalised and whitespace-collapsed."""
    rows: list[tuple[str, str]] = []
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"Expected 2 tab-separated fields, got {len(parts)}: {line[:80]!r}")
            utt_id, text = parts
            rows.append((utt_id.strip(), re.sub(r"\s+", " ", nfc(text)).strip()))
    if len(rows) != EXPECTED_UTTERANCES:
        raise RuntimeError(f"Expected {EXPECTED_UTTERANCES} rows in {tsv_path}, found {len(rows)}")
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
