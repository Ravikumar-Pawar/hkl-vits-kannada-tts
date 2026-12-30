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
    python src/research/configs/make_configs.py --trial          # 4 short runs that compare training settings
    python src/research/configs/make_configs.py --protect audio  # full runs with the setting chosen by the trial
    python src/research/configs/make_configs.py --dataset syspin_kn_m --pilot --max_steps 40000
Writes src/research/configs/<run_id>.json with output_dir results/runs/<run_id>.
With --dataset (or HKL_DATASET) the configs go to src/research/configs/<dataset>/, train on
dataset/hf_<dataset>, write to results/datasets/<dataset>/runs/, and come with a systems.json for run_eval.py.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1]))
from research.data.common import DATASET, DEFAULT_DATASET, dataset_paths  # noqa: E402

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
# Short runs that compare how much of MMS to protect (system switches, training settings).
# audio: text encoder and posterior encoder frozen; voice: all of MMS frozen, only the new layers train.
_PROTECT = dict(text_encoder_lr_multiplier=0.0, freeze_posterior_encoder=True, speaker_lr_multiplier=10.0)
PROTECT = {"audio": _PROTECT, "voice": {**_PROTECT, "hkl_freeze_backbone": True}}
TRIALS = {f"{system}_{name}": (system, settings) for name, settings in PROTECT.items() for system in ("S1", "S2")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=time.strftime("%Y%m%d"))
    ap.add_argument("--prosody", action="store_true", help="S2 (and A1/A3/A4) use the prosody auxiliary loss; A2 = without it")
    ap.add_argument("--pilot", action="store_true", help="also write short pilot configs (P1.9a/b)")
    ap.add_argument("--trial", action="store_true", help="write only the short trial_* configs that compare training settings")
    ap.add_argument("--protect", choices=sorted(PROTECT), help="keep parts of MMS unchanged and select checkpoints with the validation "
                                                               "CER; the setting is added to the run names")
    ap.add_argument("--out_dir", type=Path, default=None, help="write the configs here instead of next to this script")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--dataset", default=DATASET, help="dataset made by build_dataset.py (default: HKL_DATASET or openslr79)")
    args = ap.parse_args()

    paths = dataset_paths(args.dataset)
    is_default = args.dataset == DEFAULT_DATASET
    out_dir, runs = paths.configs, f"{paths.results.relative_to(REPO).as_posix()}/runs"
    base = json.loads((HERE / "base.json").read_text(encoding="utf-8"))
    base = {k: v for k, v in base.items() if not k.startswith("_")}
    out_dir = args.out_dir or out_dir
    if args.protect:
        args.date += f"_{args.protect}"
        base.update(PROTECT[args.protect], val_cer=True)
    if args.max_steps:
        base["max_steps"] = args.max_steps
    if not is_default:
        if not (paths.manifests / "train.csv").exists():
            raise SystemExit(f"{paths.manifests} not found; run build_dataset.py --name {args.dataset} first")
        base["dataset_dir"] = paths.hf.relative_to(REPO).as_posix()
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(paths.manifests / "train.csv", encoding="utf-8", newline="") as f:
            n_train = sum(1 for _ in csv.DictReader(f))
        per_epoch = n_train / (base["per_device_train_batch_size"] * base["gradient_accumulation_steps"])
        print(f"{n_train} training clips = {per_epoch:.0f} steps per epoch; max_steps {base['max_steps']} = "
              f"{base['max_steps'] / per_epoch:.1f} epochs (change with --max_steps)")
    if args.trial:
        for name, (system, settings) in TRIALS.items():
            run_id = f"trial_{name}"
            cfg = {**base, **SYSTEMS[system], **settings, "val_cer": True, "seed": 1, "max_steps": args.max_steps or 600,
                   "eval_steps": 200, "save_steps": 300, "save_total_limit": 1, "run_id": run_id, "output_dir": f"{runs}/{run_id}", "project_name": "hkl_vits"}
            (out_dir / f"{run_id}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{run_id}.json")
        return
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
            cfg["output_dir"] = f"{runs}/{run_id}"
            cfg["project_name"] = "hkl_vits"
            path = out_dir / f"{run_id}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            written.append(path.name)

    if args.pilot:
        for system in ("S1", "S2"):
            run_id = f"pilot_{system}_{args.date}"
            cfg = copy.deepcopy(base)
            cfg.update(SYSTEMS[system])
            cfg.update(dict(seed=1, run_id=run_id, output_dir=f"{runs}/{run_id}", max_steps=800,
                            eval_steps=100, save_steps=400, logging_steps=5))
            if args.prosody and system == "S2":
                cfg["hkl_prosody_aux"] = True
            path = out_dir / f"{run_id}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            written.append(path.name)

    manifest = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "base": "base.json", "prosody": args.prosody,
                "systems": SYSTEMS, "seeds": SEEDS, "files": written}
    if not is_default:
        manifest["dataset"] = args.dataset
        # evaluation list for this dataset: the standard one, pointing at the runs generated above
        systems = json.loads((HERE.parent / "eval" / "systems.json").read_text(encoding="utf-8"))
        for e in systems["systems"]:
            if "run" in e:
                e["run"] = e["run"].replace("DATE", args.date)
        systems["_comment"] = f"Generated by make_configs.py --dataset {args.dataset}; used when HKL_DATASET={args.dataset}."
        (out_dir / "systems.json").write_text(json.dumps(systems, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.protect:
        (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n".join(written))


if __name__ == "__main__":
    main()
