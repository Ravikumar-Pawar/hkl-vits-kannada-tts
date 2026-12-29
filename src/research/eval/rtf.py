"""P1.7e: real-time factor (synthesis time / audio duration) of one system on one device.

Warm-up utterances are discarded; the median over N test utterances is reported with the
device name, so "real-time" claims are tied to a measured number (PLAN §1 non-claims).

Usage:
    python src/research/eval/rtf.py --ckpt results/runs/S2_s1_20261124/best --device cuda --n 50
    python src/research/eval/rtf.py --mms facebook/mms-tts-kan --device cpu --n 50
Appends to results/rtf.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import RESULTS_DIR, reference_items  # noqa: E402
from research.hkl.synthesize import Synthesizer, utterance_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt")
    src.add_argument("--mms")
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (CPU runs)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    synth = Synthesizer.from_checkpoint(args.ckpt, args.device) if args.ckpt else Synthesizer.from_mms(args.mms, device=args.device)
    items = reference_items("test")[: args.warmup + args.n]
    rtfs, lat = [], []
    for k, it in enumerate(items):
        res = synth.synthesize(it["raw_text"], it["speaker"], seed=utterance_seed(it["id"]))
        if k >= args.warmup:
            rtfs.append(res.latency_s / res.seconds)
            lat.append(res.latency_s)
    dev = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else f"{platform.processor() or platform.machine()} ({torch.get_num_threads()} threads)"
    rec = {"name": args.name or (args.ckpt or args.mms), "device": args.device, "device_name": dev, "n": len(rtfs),
           "rtf_median": float(np.median(rtfs)), "rtf_p90": float(np.percentile(rtfs, 90)),
           "latency_median_s": float(np.median(lat)), "torch": torch.__version__,
           "measured": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = RESULTS_DIR / "rtf.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"measurements": []}
    data["measurements"].append(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
