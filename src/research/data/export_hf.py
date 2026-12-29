"""P1.2d: export the manifests as a Hugging Face ``datasets`` DatasetDict on disk.

The training script loads it with ``datasets.load_from_disk``. Columns:
    id, speaker (original speaker name), speaker_id (int index from speakers.json),
    text_raw, text_clean, duration_s, audio (16 kHz, decoded lazily)

The audio is embedded in the exported folder, so it can be copied to the training machine on its
own, or re-created there (the export is deterministic). HKL_DATASET selects the dataset.

Usage:
    python src/research/data/export_hf.py [--out dataset/hf_openslr79] [--if-changed]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import PATHS, TARGET_SR, DatasetPaths, read_csv  # noqa: E402


def is_current(paths: DatasetPaths, out: Path | None = None) -> bool:
    """True if the exported folder was made from exactly these manifests."""
    provenance = (out or paths.hf) / "provenance.json"
    if not provenance.exists():
        return False
    return json.loads(provenance.read_text(encoding="utf-8"))["manifest_sha256"] == {
        s: hashlib.sha256((paths.manifests / f"{s}.csv").read_bytes()).hexdigest() for s in ("train", "val", "test")}


def export(paths: DatasetPaths, out: Path | None = None) -> Path:
    out = out or paths.hf
    from datasets import Audio, Dataset, DatasetDict, Features, Value

    features = Features({
        "id": Value("string"),
        "speaker": Value("string"),
        "speaker_id": Value("int32"),
        "text_raw": Value("string"),
        "text_clean": Value("string"),
        "duration_s": Value("float32"),
        "audio": Audio(sampling_rate=TARGET_SR),
    })
    dd = {}
    sums = {}
    for split in ("train", "val", "test"):
        rows = read_csv(paths.manifests / f"{split}.csv")
        wavs = [paths.root / r["wav_path"] for r in rows]
        for p in wavs:
            if not p.is_file():
                raise FileNotFoundError(p)
        ds = Dataset.from_dict({
            "id": [r["id"] for r in rows],
            "speaker": [r["speaker"] for r in rows],
            "speaker_id": [int(r["speaker_idx"]) for r in rows],
            "text_raw": [r["text_raw"] for r in rows],
            "text_clean": [r["text_clean"] for r in rows],
            "duration_s": [float(r["duration_s"]) for r in rows],
            "audio": [str(p) for p in wavs],
        }, features=features)
        dd[split] = ds
        sums[split] = hashlib.sha256((paths.manifests / f"{split}.csv").read_bytes()).hexdigest()
        print(split, len(ds))

    dsd = DatasetDict(dd)
    out.mkdir(parents=True, exist_ok=True)
    dsd.save_to_disk(str(out))
    (out / "provenance.json").write_text(json.dumps({
        "manifest_sha256": sums,
        "speakers": json.loads((paths.manifests / "speakers.json").read_text(encoding="utf-8")),
        "sampling_rate": TARGET_SR,
    }, indent=2), encoding="utf-8")
    # smoke: read one example back without torchcodec (the training script decodes with soundfile too)
    import io

    import soundfile as sf
    from datasets import load_from_disk

    back = load_from_disk(str(out))
    ex = back["train"].cast_column("audio", Audio(decode=False))[0]
    wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
    assert sr == TARGET_SR, sr
    print("saved to", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help=f"default: {PATHS.hf}")
    ap.add_argument("--if-changed", action="store_true", help="do nothing if the export already matches the manifests")
    args = ap.parse_args()
    if args.if_changed and is_current(PATHS, args.out):
        print("[ok] export matches the manifests")
        return
    export(PATHS, args.out)


if __name__ == "__main__":
    main()
