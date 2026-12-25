"""P1.7c/d: reference-based metrics (MCD-DTW, log-F0 RMSE, V/UV error, speaking-rate ratio).

Only meaningful for systems trained on the dataset speakers and synthesised with the *same
speaker id* as the reference recording (S1, S2, ablations). Zero-shot MMS (S0/S0n) has a
different voice; it is excluded by default (PLAN §P1.7c).

Usage:
    python src/research/eval/ref_metrics.py --synth_dir outputs/S2_s1_20261124/test --out results/eval/S2_s1_20261124/test/ref_metrics.csv
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import load_wav, reference_items, write_table  # noqa: E402
from research.eval.features import compare  # noqa: E402

FIELDS = ["id", "speaker", "mcd_db", "f0_rmse_cents", "f0_corr", "vuv_error", "n_voiced_both", "n_frames",
          "dur_ref_s", "dur_syn_s", "speaking_rate_ratio"]


def _one(args):
    item, syn_path = args
    m = compare(load_wav(item["wav_path"]), load_wav(syn_path))
    return {"id": item["id"], "speaker": item["speaker"], **m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref_dir", type=Path, default=None, help="compare against these wavs instead of the manifest's references (self-tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    items = reference_items("test")
    if args.ref_dir:
        for it in items:
            it["wav_path"] = str(args.ref_dir / f"{it['id']}.wav")
    jobs = [(it, args.synth_dir / f"{it['id']}.wav") for it in items if (args.synth_dir / f"{it['id']}.wav").exists()]
    missing = len(items) - len(jobs)
    if args.limit:
        jobs = jobs[: args.limit]
    if missing and not args.limit:
        print(f"WARNING: {missing} test utterances have no synthesis in {args.synth_dir}")
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=4))
    write_table(args.out, rows, FIELDS)
    import numpy as np

    for k in ("mcd_db", "f0_rmse_cents", "vuv_error", "speaking_rate_ratio"):
        v = np.array([r[k] for r in rows], dtype=float)
        print(f"{k:22s} mean {np.nanmean(v):8.3f}  median {np.nanmedian(v):8.3f}  (n={np.isfinite(v).sum()})")
    print("written", args.out)


if __name__ == "__main__":
    main()
