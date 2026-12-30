"""Shared helpers for the evaluation scripts (paths, audio loading, text normalisation for scoring)."""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np

SRC = Path(__file__).resolve().parents[2]   # src/ (holds the research, kannada_frontend, app packages)
REPO = SRC.parent                           # repo root (dataset/, manifests/, results/, outputs/)
for p in (SRC, REPO / "third_party" / "finetune-hf-vits"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from research.data.common import DATASET, DEFAULT_DATASET, PATHS, RESULTS_DIR  # noqa: E402  (HKL_DATASET)

SR = 16000
EVAL_DIR = RESULTS_DIR / "eval"
RUNS_DIR = RESULTS_DIR / "runs"
OUTPUTS_DIR = PATHS.outputs
# other datasets: make_configs.py --dataset <name> writes the systems list next to the configs
SYSTEMS_FILE = Path(__file__).resolve().parent / "systems.json" if DATASET == DEFAULT_DATASET else PATHS.configs / "systems.json"
if os.environ.get("HKL_SYSTEMS"):  # train_model.sh: the same list with the real run names
    SYSTEMS_FILE = Path(os.environ["HKL_SYSTEMS"])
SETS = {
    "test": PATHS.manifests / "test.csv",
    "targeted": SRC / "research" / "gold" / "targeted_testset.tsv",
}


def load_wav(path: str | Path, sr: int = SR) -> np.ndarray:
    import soundfile as sf

    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        import soxr

        wav = soxr.resample(wav, file_sr, sr, quality="VHQ")
    return wav.astype(np.float32)


_SCORE_DROP = re.compile(r"[^ಀ-೿\s]")


def text_for_scoring(text: str) -> str:
    """NFC, drop joiners/punctuation/anything non-Kannada, collapse spaces (applied to ref AND hyp)."""
    t = unicodedata.normalize("NFC", text).replace("‌", "").replace("‍", "")
    t = _SCORE_DROP.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def read_table(path: str | Path) -> list[dict]:
    path = Path(path)
    delim = "\t" if path.suffix == ".tsv" else ","
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def write_table(path: str | Path, rows: list[dict], fields: Iterable[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(fields) if fields else (list(rows[0].keys()) if rows else [])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def load_systems() -> list[dict]:
    if not SYSTEMS_FILE.exists():
        raise SystemExit(f"{SYSTEMS_FILE} not found; run make_configs.py --dataset {DATASET} first")
    return json.loads(SYSTEMS_FILE.read_text(encoding="utf-8"))["systems"]


def reference_items(set_name: str, allow_unverified: bool = False) -> list[dict]:
    """[{id, speaker, raw_text, ref_text, wav_path?, category}] with ref_text = what the audio should say."""
    from kannada_frontend import KannadaNormalizer

    rows = read_table(SETS[set_name])
    norm = KannadaNormalizer()
    items = []
    if set_name == "targeted":
        for r in rows:
            verified = r.get("status", "").upper() == "VERIFIED" and r.get("expected_normalized_text", "").strip()
            if not verified and not allow_unverified:
                continue
            ref = r["expected_normalized_text"] if verified else r["proposed_normalized"]
            items.append({"id": r["id"], "speaker": None, "raw_text": r["raw_text"], "ref_text": ref,
                          "category": r["category"], "verified": bool(verified)})
    else:
        for r in rows:
            items.append({"id": r["id"], "speaker": r["speaker"], "raw_text": r["text_raw"],
                          "ref_text": norm.normalize(r["text_clean"]), "wav_path": str(REPO / r["wav_path"]),
                          "category": "openslr" if DATASET == DEFAULT_DATASET else DATASET, "verified": True})
    return items
