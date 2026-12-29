"""The committed split must not test on sentences the model was trained on, whatever their punctuation."""
from __future__ import annotations

import csv
from pathlib import Path

from kannada_frontend import KannadaNormalizer
from research.data.common import dataset_paths, sentence_key, sha256_of

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sentence_key_ignores_spacing_and_punctuation():
    assert sentence_key("ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?") == sentence_key("ನಮಸ್ಕಾರ ಹೇಗಿದ್ದೀರಿ") == sentence_key("ನಮಸ್ಕಾರಹೇಗಿದ್ದೀರಿ.")
    assert sentence_key("ನಮಸ್ಕಾರ") != sentence_key("ನಮಸ್ಕಾರಿ")


def test_committed_split_shares_no_sentence():
    manifests = REPO_ROOT / "manifests"
    normalizer = KannadaNormalizer()
    keys, speakers = {}, {}
    for split in ("train", "val", "test"):
        with open(manifests / f"{split}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        keys[split] = {sentence_key(normalizer.normalize(r[c])) for r in rows for c in ("text_raw", "text_clean")}
        speakers[split] = {r["speaker"] for r in rows}
    assert not keys["train"] & keys["val"]
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]
    assert speakers["val"] | speakers["test"] <= speakers["train"]


def test_export_is_remade_when_a_manifest_changes(tmp_path):
    import json

    from research.data.export_hf import is_current

    paths = dataset_paths("small", tmp_path)
    paths.manifests.mkdir(parents=True); paths.hf.mkdir(parents=True)
    for s in ("train", "val", "test"):
        (paths.manifests / f"{s}.csv").write_text(f"id\n{s}\n", encoding="utf-8")
    assert not is_current(paths)
    (paths.hf / "provenance.json").write_text(json.dumps(
        {"manifest_sha256": {s: sha256_of(paths.manifests / f"{s}.csv") for s in ("train", "val", "test")}}), encoding="utf-8")
    assert is_current(paths)
    (paths.manifests / "train.csv").write_text("id\n", encoding="utf-8")
    assert not is_current(paths)
