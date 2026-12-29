"""One command for the whole Phase-2 objective evaluation (PLAN §P2.2):

    synth  -> asr (every system x set, + ground truth) -> ref (trained systems, test set)
    -> frontend -> stats -> tables -> figures

Each stage skips work whose output already exists (use --force to redo). Run on the GPU
machine for synth/asr; ref/frontend/stats/tables/figures also run on a laptop CPU.

Usage:
    python src/research/eval/run_eval.py                        # everything
    python src/research/eval/run_eval.py --stages stats,tables,figures
    python src/research/eval/run_eval.py --only S2_s1,S1_s1 --stages synth,asr,ref
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import EVAL_DIR, OUTPUTS_DIR, REPO, load_systems  # noqa: E402

PY = sys.executable
HERE = Path(__file__).resolve().parent
STAGES = ["synth", "asr", "ref", "frontend", "stats", "tables", "figures"]


def run(cmd: list[str]) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO)


def is_current(out: Path, synth_dir: Path | None) -> bool:
    """True if ``out`` was computed after the audio in ``synth_dir`` (None: the real recordings) was made."""
    return out.exists() and (synth_dir is None or out.stat().st_mtime >= (synth_dir / "synth_settings.json").stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--asr2", default=None, help="HF id of a second ASR (whisper) for robustness, e.g. the guide's model")
    ap.add_argument("--allow-unverified", dest="allow_unverified", action="store_true",
                    help="DEBUG ONLY: include unverified targeted rows (numbers must not be reported)")
    args = ap.parse_args()
    stages = args.stages.split(",")
    only = set(args.only.split(",")) if args.only else None
    unv = ["--allow-unverified"] if args.allow_unverified else []
    systems = [e for e in load_systems() if not only or e["name"] in only]

    if "synth" in stages:
        cmd = [PY, HERE / "synth_all.py"] + (["--only", args.only] if args.only else []) + (["--force"] if args.force else []) + unv
        run(cmd)

    if "asr" in stages:
        jobs = [("GT", "test", None)]
        for e in systems:
            for s in e.get("sets", ["test", "targeted"]):
                d = OUTPUTS_DIR / e["name"] / s
                if (d / "synth_settings.json").exists():
                    jobs.append((e["name"], s, d))
        for name, s, d in jobs:
            for tag, extra in [("asr_mms.csv", ["--asr", "mms"])] + ([("asr_2.csv", ["--asr", "whisper", "--asr_model", args.asr2])] if args.asr2 else []):
                out = EVAL_DIR / name / s / tag
                if is_current(out, d) and not args.force:
                    continue
                src = ["--ground_truth"] if d is None else ["--wav_dir", d]
                run([PY, HERE / "asr_cer.py", "--set", s, *src, "--out", out, *extra, *unv])

    if "ref" in stages:
        for e in systems:
            d = OUTPUTS_DIR / e["name"] / "test"
            out = EVAL_DIR / e["name"] / "test" / "ref_metrics.csv"
            if e.get("reference_metrics") and (d / "synth_settings.json").exists() and (args.force or not is_current(out, d)):
                run([PY, HERE / "ref_metrics.py", "--synth_dir", d, "--out", out])

    for st, script in (("frontend", "frontend_eval.py"), ("stats", "stats.py"), ("tables", "make_tables.py"), ("figures", "make_figures.py")):
        if st in stages:
            run([PY, HERE / script] + (unv if st == "frontend" else []))


if __name__ == "__main__":
    main()
