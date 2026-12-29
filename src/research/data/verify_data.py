"""Check that the data on this machine is exactly the data the committed manifests describe.

* raw files and manifests match manifests/SHA256SUMS,
* every manifest wav exists and its duration matches the manifest (+-1 ms),
* no sentence or id is shared between train and val/test, also when spacing and punctuation differ (P2.1a),
* every wav is 16 kHz mono (P2.1b).

Writes results/data_check.json. Run after prepare_openslr79.py on any new machine; never re-run
make_split.py there (the split is fixed and committed).

Usage:
    python src/research/data/verify_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import KannadaNormalizer  # noqa: E402
from research.data.common import PATHS, DatasetPaths, read_csv, sentence_key, sha256_of  # noqa: E402


def verify(paths: DatasetPaths) -> dict:
    import soundfile as sf

    problems: list[str] = []
    for line in (paths.manifests / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, p = line.split(maxsplit=1)
        path = paths.root / p
        if not path.exists():
            problems.append(f"missing {p}")
        elif sha256_of(path) != h:
            problems.append(f"hash mismatch {p}")

    splits = {k: read_csv(paths.manifests / f"{k}.csv") for k in ("train", "val", "test")}
    n_checked = 0
    for name, rows in splits.items():
        for r in rows:
            p = paths.root / r["wav_path"]
            if not p.exists():
                problems.append(f"missing wav {r['wav_path']}"); continue
            info = sf.info(str(p))
            if info.samplerate != 16000 or info.channels != 1:
                problems.append(f"{r['id']}: {info.samplerate} Hz, {info.channels} ch")
            if abs(info.frames / info.samplerate - float(r["duration_s"])) > 0.001:
                problems.append(f"{r['id']}: duration {info.frames / info.samplerate:.4f} != manifest {r['duration_s']}")
            n_checked += 1
    train_ids = {r["id"] for r in splits["train"]}
    normalizer = KannadaNormalizer()

    def keys(r: dict) -> set[str]:
        return {sentence_key(normalizer.normalize(r[c])) for c in ("text_raw", "text_clean")}

    split_keys = {k: set().union(*map(keys, rows)) for k, rows in splits.items()}
    leaks = {k: [r["id"] for r in splits[k] if r["id"] in train_ids or keys(r) & split_keys["train"]] for k in ("val", "test")}
    vt = split_keys["val"] & split_keys["test"]
    for k, v in leaks.items():
        if v:
            problems.append(f"{len(v)} {k} items leak into train, e.g. {v[:3]}")
    if vt:
        problems.append(f"{len(vt)} sentences shared by val and test")

    report = {"n_wavs_checked": n_checked, "counts": {k: len(v) for k, v in splits.items()},
              "leakage": {k: len(v) for k, v in leaks.items()}, "val_test_shared_sentences": len(vt),
              "problems": problems[:50], "n_problems": len(problems), "ok": not problems}
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "data_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = verify(PATHS)
    print(json.dumps({k: report[k] for k in ("n_wavs_checked", "counts", "leakage", "n_problems", "ok")}, indent=2))
    if not report["ok"]:
        print("\n".join(report["problems"][:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
