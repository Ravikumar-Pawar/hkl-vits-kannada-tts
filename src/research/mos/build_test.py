"""P1.8: build the blind MOS/CMOS listening test as a static website (see PROTOCOL.md).

Reads synthesised audio from outputs/<name>/test/<id>.wav (made by src/research/eval/synth_all.py)
and ground truth from the prepared dataset. Writes:

  src/research/mos/site/           static site to host anywhere (index.html, app.js, stimuli.json, audio/)
  src/research/mos/private/key.json   blind id -> (system, sentence)  ** never upload this **

Usage (after Phase-2 synthesis exists):
    python src/research/mos/build_test.py --mos GT,S0,S1_s2,S2_s1 --labels GT,S0,S1,S2 --cmos S2_s1,S1_s2
The --mos names are entries of src/research/eval/systems.json (or GT); --labels are the names used in analysis.
"""
from __future__ import annotations

import argparse
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))
from research.eval.common import OUTPUTS_DIR, load_wav, read_table  # noqa: E402

SEED = 1234
TARGET_RMS_DB = -23.0


def level(wav: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(wav**2)) + 1e-9
    out = wav * (10 ** (TARGET_RMS_DB / 20) / rms)
    peak = np.max(np.abs(out))
    return out * (0.99 / peak) if peak > 0.99 else out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mos", required=True, help="comma list of system entry names, 'GT' for recordings")
    ap.add_argument("--labels", required=True, help="comma list of analysis labels, same order")
    ap.add_argument("--cmos", default=None, help="'S2name,S1name' for the CMOS part")
    ap.add_argument("--n_mos", type=int, default=40)
    ap.add_argument("--n_cmos", type=int, default=15)
    ap.add_argument("--response_url", default="", help="optional POST endpoint (e.g. Google Apps Script); else download only")
    args = ap.parse_args()

    import soundfile as sf

    names, labels = args.mos.split(","), args.labels.split(",")
    assert len(names) == len(labels)
    rows = read_table(REPO / "manifests" / "test.csv")
    rows = [r for r in rows if 3.0 <= float(r["duration_s"]) <= 10.0]
    rng = random.Random(SEED)

    def has_all(r, systems):
        return all(n == "GT" or (OUTPUTS_DIR / n / "test" / f"{r['id']}.wav").exists() for n in systems)

    need = names + (args.cmos.split(",") if args.cmos else [])
    rows = [r for r in rows if has_all(r, need)]
    # speaker-diverse sampling: round-robin over shuffled speakers
    by_spk: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        by_spk.setdefault(r["speaker"], []).append(r)
    for v in by_spk.values():
        rng.shuffle(v)
    order = sorted(by_spk); rng.shuffle(order)
    picked = []
    while len(picked) < args.n_mos + args.n_cmos + 2 and any(by_spk.values()):
        for s in order:
            if by_spk[s]:
                picked.append(by_spk[s].pop())
    if len(picked) < args.n_mos + args.n_cmos + 2:
        raise SystemExit(f"only {len(picked)} usable sentences with audio for every system")
    mos_rows, cmos_rows = picked[: args.n_mos], picked[args.n_mos: args.n_mos + args.n_cmos]
    anchor_rows = picked[args.n_mos + args.n_cmos: args.n_mos + args.n_cmos + 2]

    site, private = HERE / "site", HERE / "private"
    if (site / "audio").exists():
        shutil.rmtree(site / "audio")
    (site / "audio").mkdir(parents=True, exist_ok=True)
    private.mkdir(exist_ok=True)
    key, stimuli = {}, {"groups": [], "anchors": [], "cmos": [], "response_url": args.response_url}

    def emit(wav: np.ndarray, meta: dict) -> str:
        bid = secrets.token_hex(6)
        sf.write(site / "audio" / f"{bid}.wav", level(wav).astype(np.float32), 16000, subtype="PCM_16")
        key[bid] = meta
        return bid

    def audio_of(name, r):
        return load_wav(REPO / r["wav_path"]) if name == "GT" else load_wav(OUTPUTS_DIR / name / "test" / f"{r['id']}.wav")

    K = len(names)
    for g in range(K):  # Latin square: group g gives sentence i system (i + g) % K
        items = []
        for i, r in enumerate(mos_rows):
            k = (i + g) % K
            items.append(emit(audio_of(names[k], r), {"part": "mos", "system": labels[k], "entry": names[k], "sentence": r["id"], "group": g}))
        stimuli["groups"].append(items)
    low = load_wav(REPO / anchor_rows[0]["wav_path"])
    noise = np.random.default_rng(SEED).normal(0, 1, low.shape).astype(np.float32)
    noise *= np.sqrt(np.mean(low**2)) / (np.sqrt(np.mean(noise**2)) + 1e-9)        # 0 dB SNR
    stimuli["anchors"] = [emit(low + noise, {"part": "anchor", "system": "ANCHOR_LOW", "sentence": anchor_rows[0]["id"]}),
                          emit(load_wav(REPO / anchor_rows[1]["wav_path"]), {"part": "anchor", "system": "ANCHOR_HIGH", "sentence": anchor_rows[1]["id"]})]
    if args.cmos:
        a_name, b_name = args.cmos.split(",")
        for r in cmos_rows:
            sa = emit(audio_of(a_name, r), {"part": "cmos", "system": "S2", "entry": a_name, "sentence": r["id"]})
            sb = emit(audio_of(b_name, r), {"part": "cmos", "system": "S1", "entry": b_name, "sentence": r["id"]})
            stimuli["cmos"].append({"s2": sa, "s1": sb})  # the page randomises which one is played as A
    # the site must not reveal which file in a CMOS pair is S2: store as an unordered pair
    stimuli["cmos"] = [sorted([p["s2"], p["s1"]]) for p in stimuli["cmos"]]
    (site / "stimuli.json").write_text(json.dumps(stimuli, indent=1), encoding="utf-8")
    (private / "key.json").write_text(json.dumps({"seed": SEED, "systems": dict(zip(labels, names)), "key": key}, indent=1), encoding="utf-8")
    print(f"MOS: {len(mos_rows)} sentences x {K} groups; CMOS pairs: {len(stimuli['cmos'])}; files: {len(key)}")
    print("site ->", site, "| KEEP PRIVATE ->", private / "key.json")


if __name__ == "__main__":
    main()
