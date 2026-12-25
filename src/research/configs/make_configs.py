"""P1.5a: generate one training config per system x seed from base.json (no hand-edited copies).

Systems (PLAN §P1.5):
    S1  plain MMS fine-tune                      hkl_enabled=False
    S2  HKL-VITS full                            phoneme branch + cross-attention (+ prosody aux if --prosody)
    A1  no phoneme branch                        hkl_use_phoneme_branch=False
    A2  S2 without prosody aux                   (only meaningful when S2 uses it; generated with --prosody)
    A3  concat fusion                            hkl_fusion=concat
    A4  capacity control                         hkl_input=hidden, 3 grapheme layers (~S2 param count, no new info)
    A6  frozen backbone, embedding injection     the 20261111-notebook design trained with VITS losses
    S0 / S0n / A5 need no training (inference-time settings in src/research/eval/synth_all.py).

Usage:
    python src/research/configs/make_configs.py [--date 20261124] [--prosody] [--pilot]
Writes src/research/configs/<run_id>.json with output_dir results/runs/<run_id>.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

SYSTEMS = {
    "S1": dict(hkl_enabled=False),
    "S2": dict(hkl_enabled=True),
    "A1": dict(hkl_enabled=True, hkl_use_phoneme_branch=False),
    "A2": dict(hkl_enabled=True, hkl_prosody_aux=False),
    "A3": dict(hkl_enabled=True, hkl_fusion="concat"),
    "A4": dict(hkl_enabled=True, hkl_input="hidden", hkl_grapheme_layers=3),
    "A6": dict(hkl_enabled=True, hkl_inject="embedding", hkl_freeze_backbone=True),
}
SEEDS = {"S1": [1, 2, 3], "S2": [1, 2, 3], "A1": [1], "A2": [1], "A3": [1], "A4": [1], "A6": [1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=time.strftime("%Y%m%d"))
    ap.add_argument("--prosody", action="store_true", help="S2 (and A1/A3/A4) use the prosody auxiliary loss; A2 = without it")
    ap.add_argument("--pilot", action="store_true", help="also write short pilot configs (P1.9a/b)")
    ap.add_argument("--max_steps", type=int, default=None)
    args = ap.parse_args()

    base = json.loads((HERE / "base.json").read_text(encoding="utf-8"))
    base = {k: v for k, v in base.items() if not k.startswith("_")}
    if args.max_steps:
        base["max_steps"] = args.max_steps
    written = []
    for system, overrides in SYSTEMS.items():
        if system == "A2" and not args.prosody:
            continue  # A2 only exists when S2 trains with the prosody head
        for seed in SEEDS[system]:
            run_id = f"{system}_s{seed}_{args.date}"
            cfg = copy.deepcopy(base)
            cfg.update(overrides)
            if args.prosody and system in ("S2", "A1", "A3", "A4"):
                cfg["hkl_prosody_aux"] = True
            cfg["seed"] = seed
            cfg["run_id"] = run_id
            cfg["output_dir"] = f"results/runs/{run_id}"
            cfg["project_name"] = "hkl_vits"
            path = HERE / f"{run_id}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            written.append(path.name)

    if args.pilot:
        for system in ("S1", "S2"):
            run_id = f"pilot_{system}_{args.date}"
            cfg = copy.deepcopy(base)
            cfg.update(SYSTEMS[system])
            cfg.update(dict(seed=1, run_id=run_id, output_dir=f"results/runs/{run_id}", max_steps=800,
                            eval_steps=100, save_steps=400, logging_steps=5))
            if args.prosody and system == "S2":
                cfg["hkl_prosody_aux"] = True
            path = HERE / f"{run_id}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            written.append(path.name)

    manifest = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "base": "base.json", "prosody": args.prosody,
                "systems": SYSTEMS, "seeds": SEEDS, "files": written}
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n".join(written))


if __name__ == "__main__":
    main()
