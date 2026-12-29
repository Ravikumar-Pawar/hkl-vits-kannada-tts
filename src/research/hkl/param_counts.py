"""P2.1f: parameter counts of every system, measured from the constructed models -> results/param_counts.json.

Usage:
    python src/research/hkl/param_counts.py [--ckpt checkpoints/mms-tts-kan-train] [--num_speakers 36]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
REPO = SRC.parent
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(REPO / "third_party" / "finetune-hf-vits"))

from kannada_frontend import FRONTEND_VERSION, PhonemeTokenizer  # noqa: E402
from research.data.common import RESULTS_DIR  # noqa: E402
from research.hkl.modeling_hkl import count_parameters, load_hkl_model  # noqa: E402

SYSTEMS = {
    "S1": dict(hkl_enabled=False),
    "S2": dict(),
    "S2+prosody": dict(hkl_prosody_aux=True),
    "A1": dict(hkl_use_phoneme_branch=False),
    "A3": dict(hkl_fusion="concat"),
    "A4": dict(hkl_input="hidden", hkl_grapheme_layers=3),  # must match src/research/configs/make_configs.py
    "A6": dict(hkl_inject="embedding", hkl_freeze_backbone=True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(REPO / "checkpoints" / "mms-tts-kan-train"))
    ap.add_argument("--num_speakers", type=int, default=36)
    args = ap.parse_args()

    out = {"base_checkpoint": args.ckpt, "num_speakers": args.num_speakers, "frontend_version": FRONTEND_VERSION,
           "phoneme_vocab_size": PhonemeTokenizer().vocab_size, "systems": {}}
    for name, ov in SYSTEMS.items():
        cfg = dict(hkl_phoneme_vocab_size=out["phoneme_vocab_size"], frontend_version=FRONTEND_VERSION)
        cfg.update(ov)
        m = load_hkl_model(args.ckpt, cfg)
        if args.num_speakers > 1:
            m.resize_speaker_embeddings(args.num_speakers, 256)
        if ov.get("hkl_freeze_backbone"):
            m.freeze_backbone()
        out["systems"][name] = count_parameters(m)
        print(name, out["systems"][name])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "param_counts.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
