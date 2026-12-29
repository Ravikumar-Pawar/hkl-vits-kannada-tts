"""P1.7a: synthesise every evaluation set for every system listed in src/research/eval/systems.json.

Output: outputs/<name>/<set>/<id>.wav + synth_log.csv + synth_settings.json. Completed
(system, set) pairs are skipped unless --force, so the script can be resumed.

Usage:
    python src/research/eval/synth_all.py [--only S2_s1,S1_s1] [--sets test,targeted] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import OUTPUTS_DIR, RUNS_DIR, load_systems, reference_items, write_table  # noqa: E402
from research.data.common import sha256_of  # noqa: E402
from research.hkl.synthesize import Synthesizer, utterance_seed  # noqa: E402


def checkpoint_for(entry: dict) -> Path | None:
    if "run" not in entry:
        return None
    return RUNS_DIR / entry["run"] / entry.get("checkpoint", "best")


def checkpoint_sha(ckpt: Path | None) -> str | None:
    return sha256_of(ckpt / "model.safetensors") if ckpt else None


def is_current(settings: Path, sha: str | None) -> bool:
    """True if this set was synthesised with exactly this checkpoint (None: a published model)."""
    return settings.exists() and json.loads(settings.read_text(encoding="utf-8")).get("checkpoint_sha256") == sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated system names")
    ap.add_argument("--sets", default="test,targeted")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-unverified", dest="allow_unverified", action="store_true",
                    help="also synthesise unverified targeted rows (debugging only)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    import soundfile as sf

    only = set(args.only.split(",")) if args.only else None
    want_sets = args.sets.split(",")
    for entry in load_systems():
        name = entry["name"]
        if only and name not in only:
            continue
        sets = [s for s in want_sets if s in entry.get("sets", want_sets)]
        ckpt = checkpoint_for(entry)
        if ckpt is not None and not ckpt.is_dir():
            print(f"[skip] {name}: checkpoint {ckpt} not found")
            continue
        sha = checkpoint_sha(ckpt)
        todo = [s for s in sets if args.force or not is_current(OUTPUTS_DIR / name / s / "synth_settings.json", sha)]
        if not todo:
            print(f"[done] {name}")
            continue
        synth = Synthesizer.from_checkpoint(ckpt) if ckpt else Synthesizer.from_mms(entry["mms"])
        for set_name in todo:
            items = reference_items(set_name, allow_unverified=args.allow_unverified)
            if not items:
                print(f"[skip] {name}/{set_name}: no (verified) items")
                continue
            out = OUTPUTS_DIR / name / set_name
            out.mkdir(parents=True, exist_ok=True)
            log = []
            for it in items:
                seed = utterance_seed(it["id"], args.seed)
                res = synth.synthesize(it["raw_text"], it.get("speaker"), normalize=entry.get("normalize", True),
                                       seed=seed, alpha_zero=entry.get("alpha_zero", False))
                sf.write(out / f"{it['id']}.wav", res.waveform, res.sampling_rate, subtype="PCM_16")
                log.append({"id": it["id"], "speaker": it.get("speaker") or "", "category": it["category"], "seed": seed,
                            "normalized_text": res.normalized_text, "audio_s": round(res.seconds, 4),
                            "latency_s": round(res.latency_s, 5)})
            write_table(out / "synth_log.csv", log)
            settings = synth.settings() | {"entry": entry, "set": set_name, "n": len(log), "base_seed": args.seed,
                                           "checkpoint_sha256": sha}
            (out / "synth_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[ok] {name}/{set_name}: {len(log)} wavs")
        del synth


if __name__ == "__main__":
    main()
