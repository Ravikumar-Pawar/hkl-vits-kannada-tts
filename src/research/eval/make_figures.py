"""P1.7h: paper figures, generated from result files -> results/figures/*.{png,pdf}.

  * targeted_cer_by_category  grouped bars, CER % per category per system (targeted set)
  * objective_bars            per-system CER / MCD with error bars (seed sd or bootstrap CI)
  * training_curves           val mel loss and HKL alpha over steps for all runs found in results/runs/
  * spectrogram_example       GT vs S1 vs S2 mel spectrograms for one test utterance (if audio exists)

Usage:
    python src/research/eval/make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import EVAL_DIR, OUTPUTS_DIR, REPO, load_wav, read_table  # noqa: E402

FIG = REPO / "results" / "figures"
ORDER = ["GT", "S0", "S0n", "S1", "S2", "S2-alpha0", "A1", "A2", "A3", "A4", "A5", "A6"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    print("figure", FIG / f"{name}.png")


def targeted_by_category(summary):
    S = summary["sets"].get("targeted")
    if not S or not S["per_category"]:
        return
    plt = _plt()
    systems = sorted({S["per_run"][n]["system"] for n in S["per_category"]}, key=lambda s: ORDER.index(s) if s in ORDER else 99)
    cats = sorted({c for d in S["per_category"].values() for c in d.get("mms", {})})
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    w = 0.8 / len(systems)
    for i, s in enumerate(systems):
        vals = []
        for c in cats:
            v = [S["per_category"][n]["mms"][c]["corpus_cer"] for n in S["per_category"]
                 if S["per_run"][n]["system"] == s and c in S["per_category"][n]["mms"]]
            vals.append(100 * np.mean(v) if v else np.nan)
        ax.bar(np.arange(len(cats)) + i * w - 0.4 + w / 2, vals, w, label=s)
    ax.set_xticks(np.arange(len(cats))); ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_ylabel("CER % (MMS-ASR)"); ax.legend(ncol=len(systems), fontsize=7, frameon=False)
    save(fig, "targeted_cer_by_category")


def objective_bars(summary):
    S = summary["sets"].get("test")
    if not S:
        return
    plt = _plt()
    metrics = [m for m in ("corpus_cer_mms", "mcd_db") if any(m in d for d in S["per_system"].values())]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 2.6))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        systems = [s for s in sorted(S["per_system"], key=lambda s: ORDER.index(s) if s in ORDER else 99) if m in S["per_system"][s]]
        means, errs = [], []
        for s in systems:
            d = S["per_system"][s][m]
            scale = 100 if m.startswith("corpus") else 1
            means.append(scale * d["mean"])
            if d["n_seeds"] > 1:
                errs.append(scale * d["sd"])
            else:
                lo, hi = S["per_run"][S["per_system"][s]["runs"][0]][m]["ci95"]
                errs.append(scale * (hi - lo) / 2)
        ax.bar(systems, means, yerr=errs, capsize=3, color="#4c78a8")
        ax.set_ylabel({"corpus_cer_mms": "CER % (MMS-ASR)", "mcd_db": "MCD (dB)"}[m])
        ax.tick_params(axis="x", rotation=30)
    save(fig, "objective_bars")


def training_curves():
    runs = sorted((REPO / "results" / "runs").glob("*/val_log.csv")) if (REPO / "results" / "runs").exists() else []
    runs = [r for r in runs if not r.parent.name.startswith(("smoke", "pilot"))]
    if not runs:
        return
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for p in runs:
        rows = read_table(p)
        steps = [int(r["step"]) for r in rows]
        a1.plot(steps, [float(r["val_loss_mel_full"]) for r in rows], label=p.parent.name, lw=1)
        if rows and "hkl/alpha" in rows[0]:
            a2.plot(steps, [float(r["hkl/alpha"] or 0) for r in rows], label=p.parent.name, lw=1)
    a1.set_xlabel("step"); a1.set_ylabel("val mel L1 (full utt.)")
    a2.set_xlabel("step"); a2.set_ylabel("HKL α")
    a1.legend(fontsize=6, frameon=False)
    save(fig, "training_curves")


def spectrogram_example(utt_id: str | None = None):
    import librosa

    cands = {"GT": None, "S1": OUTPUTS_DIR / "S1_s1" / "test", "S2": OUTPUTS_DIR / "S2_s1" / "test"}
    rows = read_table(REPO / "manifests" / "test.csv")
    row = next((r for r in rows if r["id"] == utt_id), rows[0])
    paths = {"GT": REPO / row["wav_path"]}
    for k in ("S1", "S2"):
        p = cands[k] / f"{row['id']}.wav"
        if p.exists():
            paths[k] = p
    if len(paths) < 2:
        return
    plt = _plt()
    fig, axes = plt.subplots(len(paths), 1, figsize=(7.2, 1.6 * len(paths)), sharex=True)
    for ax, (k, p) in zip(np.atleast_1d(axes), paths.items()):
        y = load_wav(p)
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000, n_fft=1024, hop_length=256, n_mels=80), ref=np.max)
        ax.imshow(m, origin="lower", aspect="auto", cmap="magma", extent=[0, len(y) / 16000, 0, 80])
        ax.set_ylabel(k)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    save(fig, "spectrogram_example")


def main() -> None:
    summary = json.loads((EVAL_DIR / "summary.json").read_text(encoding="utf-8")) if (EVAL_DIR / "summary.json").exists() else None
    if summary:
        targeted_by_category(summary)
        objective_bars(summary)
    training_curves()
    spectrogram_example()


if __name__ == "__main__":
    main()
