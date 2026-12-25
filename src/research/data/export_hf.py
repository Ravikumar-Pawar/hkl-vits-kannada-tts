"""P1.2d: export the manifests as a Hugging Face ``datasets`` DatasetDict on disk.

The training script loads it with ``datasets.load_from_disk``. Columns:
    id, speaker (OpenSLR id string), speaker_id (int index from manifests/speakers.json),
    text_raw, text_clean, duration_s, audio (16 kHz, decoded lazily)

Audio is referenced by path (relative paths are resolved against the repo root at export
time), so the exported folder is small; copy ``dataset/openslr79_16k/`` with it when moving
to the training machine, or re-run this script there (it is deterministic).

Usage:
    python src/research/data/export_hf.py [--out dataset/hf_openslr79]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import MANIFEST_DIR, REPO_ROOT, TARGET_SR, read_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "dataset" / "hf_openslr79")
    ap.add_argument("--absolute-paths", action="store_true",
                    help="store absolute wav paths (default: relative to the repo root, resolved at load time)")
    args = ap.parse_args()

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
        rows = read_csv(MANIFEST_DIR / f"{split}.csv")
        wav_paths = []
        for r in rows:
            p = REPO_ROOT / r["wav_path"]
            if not p.is_file():
                raise FileNotFoundError(p)
            wav_paths.append(str(p) if args.absolute_paths else r["wav_path"])
        ds = Dataset.from_dict({
            "id": [r["id"] for r in rows],
            "speaker": [r["speaker"] for r in rows],
            "speaker_id": [int(r["speaker_idx"]) for r in rows],
            "text_raw": [r["text_raw"] for r in rows],
            "text_clean": [r["text_clean"] for r in rows],
            "duration_s": [float(r["duration_s"]) for r in rows],
            "audio": [str(REPO_ROOT / p) if not args.absolute_paths else p for p in wav_paths],
        }, features=features)
        dd[split] = ds
        sums[split] = hashlib.sha256((MANIFEST_DIR / f"{split}.csv").read_bytes()).hexdigest()
        print(split, len(ds))

    dsd = DatasetDict(dd)
    args.out.mkdir(parents=True, exist_ok=True)
    dsd.save_to_disk(str(args.out))
    (args.out / "provenance.json").write_text(json.dumps({
        "manifest_sha256": sums,
        "speakers": json.loads((MANIFEST_DIR / "speakers.json").read_text(encoding="utf-8")),
        "sampling_rate": TARGET_SR,
    }, indent=2), encoding="utf-8")
    # smoke: read one example back without torchcodec (the training script decodes with soundfile too)
    import io

    import soundfile as sf
    from datasets import load_from_disk

    back = load_from_disk(str(args.out))
    ex = back["train"].cast_column("audio", Audio(decode=False))[0]
    wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
    assert sr == TARGET_SR, sr
    print("example:", ex["id"], ex["speaker_id"], sr, len(wav), ex["text_clean"][:40])
    print("saved to", args.out)


if __name__ == "__main__":
    main()
