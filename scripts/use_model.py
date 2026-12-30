"""Make a trained model the one that the web app speaks with. It replaces the model that is there now.

    python scripts/use_model.py "$HOME/Downloads/train_results_main.zip"    # the zip file from Kaggle
    python scripts/use_model.py results/runs/S2_s1_20261230_audio                     # or one run folder

Of several models, the HKL model that finished training last is used; --run NAME chooses another one.
Result: model/model.safetensors (the weights) and model/config/ (settings, letters, sounds and speaker names).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
NEEDED = ("vocab.json", "tokenizer_config.json", "phoneme_tokenizer.json", "speaker_map.json", "run_info.json")
OPTIONAL = ("special_tokens_map.json", "added_tokens.json")


def runs_in(folder: Path) -> list[Path]:
    return sorted(p.parent.parent for p in folder.rglob("best/model.safetensors"))


def rank(run: Path) -> tuple:
    hkl = json.loads((run / "best" / "config.json").read_text(encoding="utf-8")).get("hkl_enabled", False)
    return bool(hkl), json.loads((run / "run_info.json").read_text(encoding="utf-8")).get("finished") or "", run.name


def install(run: Path, model_dir: Path = MODEL_DIR) -> None:
    """Copy the model of ``run`` into ``model_dir``. The old model is removed only when the new one is complete."""
    from safetensors.torch import load_file, save_file

    missing = [f for f in NEEDED if not (run / f).exists()] + [f for f in ["best/config.json"] if not (run / f).exists()]
    if missing:
        raise SystemExit(f"{run} is not a complete run folder, missing: {', '.join(missing)}")
    model_dir.mkdir(parents=True, exist_ok=True)
    new = model_dir / ".new"
    shutil.rmtree(new, ignore_errors=True)
    (new / "config").mkdir(parents=True)
    # the discriminator is only needed for training
    weights = {k: v for k, v in load_file(run / "best" / "model.safetensors").items() if not k.startswith("discriminator.")}
    save_file(weights, new / "model.safetensors", metadata={"format": "pt"})
    del weights
    shutil.copy(run / "best" / "config.json", new / "config")
    for f in NEEDED + OPTIONAL:
        if (run / f).exists():
            shutil.copy(run / f, new / "config")
    shutil.rmtree(model_dir / "config", ignore_errors=True)
    os.replace(new / "model.safetensors", model_dir / "model.safetensors")
    os.replace(new / "config", model_dir / "config")
    new.rmdir()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="train_results_*.zip, or a run folder with best/ in it")
    ap.add_argument("--run", default=None, help="name of the run to use, e.g. S1_s1_20261230_audio")
    args = ap.parse_args()
    if not args.source.exists():
        raise SystemExit(f"{args.source} not found")
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.source
        if folder.is_file():
            with zipfile.ZipFile(folder) as z:
                z.extractall(tmp, [n for n in z.namelist() if n.startswith("model/")])
            folder = Path(tmp)
        runs = runs_in(folder)
        if args.run:
            runs = [r for r in runs if r.name == args.run]
        if not runs:
            raise SystemExit(f"no trained model{' called ' + args.run if args.run else ''} in {args.source}")
        run = max(runs, key=rank)
        install(run)
        print(f"model/ now holds {run.resolve().name}. Start the app with: python run.py")


if __name__ == "__main__":
    main()
