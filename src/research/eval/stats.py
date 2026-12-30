"""P1.7g: aggregate per-utterance metrics into results/eval/summary.json.

For every (set, metric):
  * per run (system x seed): mean with bootstrap 95% CI (10,000 resamples over utterances, seed 1234);
    CER/WER additionally as corpus-level ratios (sum edits / sum reference units) with bootstrap CI;
  * per system: mean +- sd of the per-seed means (and the pooled per-utterance mean);
  * paired comparisons listed in systems.json["comparisons"]: only the training seeds that both systems
    have are used (systems without training have none, then all runs count); per-utterance values are
    averaged over those seeds, paired on common utterance ids, tested with the two-sided Wilcoxon
    signed-rank test; p-values Holm-corrected within each (set, metric) family;
  * targeted set: corpus CER per category.

All metrics are "lower is better" except speaking_rate_ratio, which is converted to
rate_error = |log(ratio)| for testing (1.0 = same speaking rate as the reference).

Usage:
    python src/research/eval/stats.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import EVAL_DIR, SYSTEMS_FILE, load_systems, read_table  # noqa: E402

N_BOOT = 10_000
RNG_SEED = 1234
ASR_FILES = {"asr_mms.csv": "mms", "asr_2.csv": "asr2"}
REF_METRICS = ["mcd_db", "f0_rmse_cents", "vuv_error", "rate_error"]


def bootstrap_mean(x: np.ndarray, rng) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float]:
    if len(num) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(num), size=(N_BOOT, len(num)))
    r = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i]) if not math.isnan(pvals[i]) else float("nan")
        running = max(running, val) if not math.isnan(val) else running
        adj[i] = running if not math.isnan(val) else float("nan")
    return adj


def matched_runs(a: list[tuple[str, int]], b: list[tuple[str, int]]) -> tuple[list[str], list[str]]:
    """Runs [(name, seed)] of two systems to compare: those with the same seeds if there are any, else all."""
    seeds = {s for _, s in a} & {s for _, s in b}
    return tuple([n for n, s in runs if not seeds or s in seeds] for runs in (a, b))


def load_run_metrics(name: str, set_name: str) -> dict[str, dict[str, dict]]:
    """metric -> {utt_id: value} plus raw edit counts for corpus CER/WER."""
    d = EVAL_DIR / name / set_name
    out: dict[str, dict] = {}
    for fname, tag in ASR_FILES.items():
        p = d / fname
        if not p.exists():
            continue
        rows = read_table(p)
        out[f"cer_{tag}"] = {r["id"]: float(r["cer"]) for r in rows if r["cer"] not in ("", "nan")}
        out[f"wer_{tag}"] = {r["id"]: float(r["wer"]) for r in rows if r["wer"] not in ("", "nan")}
        out[f"_counts_{tag}"] = {r["id"]: (int(r["char_edits"]), int(r["ref_chars"]), int(r["word_edits"]),
                                           int(r["ref_words"]), r["category"]) for r in rows}
    p = d / "ref_metrics.csv"
    if p.exists():
        rows = read_table(p)
        for k in ("mcd_db", "f0_rmse_cents", "vuv_error"):
            out[k] = {r["id"]: float(r[k]) for r in rows if r[k] not in ("", "nan")}
        out["rate_error"] = {r["id"]: abs(math.log(float(r["speaking_rate_ratio"]))) for r in rows
                             if r["speaking_rate_ratio"] not in ("", "nan") and float(r["speaking_rate_ratio"]) > 0}
    return out


def main() -> None:
    cfg = json.loads(SYSTEMS_FILE.read_text(encoding="utf-8"))
    entries = load_systems() + [{"name": "GT", "system": "GT", "seed": 0}]
    rng = np.random.default_rng(RNG_SEED)
    summary: dict = {"n_boot": N_BOOT, "sets": {}}

    for set_name in ("test", "targeted"):
        runs = {e["name"]: (e, load_run_metrics(e["name"], set_name)) for e in entries}
        runs = {k: v for k, v in runs.items() if any(not m.startswith("_") for m in v[1])}
        if not runs:
            continue
        S: dict = {"per_run": {}, "per_system": {}, "comparisons": {}, "per_category": {}}
        metrics = sorted({m for _, (_, ms) in runs.items() for m in ms if not m.startswith("_")})

        for name, (e, ms) in runs.items():
            S["per_run"][name] = {"system": e["system"], "seed": e.get("seed", 0)}
            for m in metrics:
                if m not in ms or not ms[m]:
                    continue
                x = np.array(list(ms[m].values()), dtype=float)
                lo, hi = bootstrap_mean(x, rng)
                S["per_run"][name][m] = {"n": len(x), "mean": float(x.mean()), "ci95": [lo, hi]}
            for tag in ASR_FILES.values():
                c = ms.get(f"_counts_{tag}")
                if not c:
                    continue
                arr = np.array([v[:4] for v in c.values()], dtype=float)
                for k, (ni, di) in {"corpus_cer": (0, 1), "corpus_wer": (2, 3)}.items():
                    lo, hi = bootstrap_ratio(arr[:, ni], arr[:, di], rng)
                    S["per_run"][name][f"{k}_{tag}"] = {"n": len(arr), "value": float(arr[:, ni].sum() / max(1, arr[:, di].sum())),
                                                         "ci95": [lo, hi]}
                if set_name == "targeted":
                    by = defaultdict(lambda: [0, 0, 0])
                    for v in c.values():
                        by[v[4]][0] += v[0]; by[v[4]][1] += v[1]; by[v[4]][2] += 1
                    S["per_category"].setdefault(name, {})[tag] = {cat: {"n": n, "corpus_cer": e_ / max(1, ch)}
                                                                  for cat, (e_, ch, n) in sorted(by.items())}

        # per system (across seeds)
        by_system = defaultdict(list)
        for name, (e, _) in runs.items():
            by_system[e["system"]].append(name)
        for system, names in by_system.items():
            S["per_system"][system] = {"runs": names}
            for m in metrics + [f"corpus_cer_{t}" for t in ASR_FILES.values()]:
                vals = [S["per_run"][n][m].get("mean", S["per_run"][n][m].get("value")) for n in names if m in S["per_run"][n]]
                if vals:
                    S["per_system"][system][m] = {"n_seeds": len(vals), "mean": float(np.mean(vals)),
                                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

        # paired comparisons at system level (utterance values averaged over seeds)
        from scipy.stats import wilcoxon

        def runs_with(system: str, metric: str) -> list[tuple[str, int]]:
            return [(n, runs[n][0].get("seed", 0)) for n in by_system.get(system, []) if runs[n][1].get(metric)]

        def utt_means(names: list[str], metric: str) -> dict[str, float]:
            acc = defaultdict(list)
            for n in names:
                for u, v in runs[n][1].get(metric, {}).items():
                    acc[u].append(v)
            return {u: float(np.mean(v)) for u, v in acc.items()}

        for m in metrics:
            fam = []
            for a, b in cfg.get("comparisons", []):
                names_a, names_b = matched_runs(runs_with(a, m), runs_with(b, m))
                ua, ub = utt_means(names_a, m), utt_means(names_b, m)
                common = sorted(set(ua) & set(ub))
                if len(common) < 10:
                    continue
                xa = np.array([ua[u] for u in common]); xb = np.array([ub[u] for u in common])
                diff = np.round(xa - xb, 10)  # seed-averaging leaves ~1e-17 float noise; that is not a difference
                lo, hi = bootstrap_mean(diff, rng)
                try:
                    p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0
                except ValueError:
                    p = float("nan")
                fam.append({"a": a, "b": b, "n_seeds": [len(names_a), len(names_b)], "n_pairs": len(common), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
                            "mean_diff_a_minus_b": float(diff.mean()), "ci95": [lo, hi], "p_wilcoxon": p,
                            "a_better": bool(diff.mean() < 0)})
            for row, padj in zip(fam, holm([r["p_wilcoxon"] for r in fam])):
                row["p_holm"] = padj
                row["significant_0.05"] = bool(padj < 0.05) if not math.isnan(padj) else False
            if fam:
                S["comparisons"][m] = fam
        summary["sets"][set_name] = S

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for s, S in summary["sets"].items():
        print(f"[{s}] runs: {', '.join(S['per_run'])}")
        for m, fam in S["comparisons"].items():
            for r in fam:
                print(f"   {m:16s} {r['a']:>9s} vs {r['b']:<9s} diff {r['mean_diff_a_minus_b']:+.4f}  p_holm {r['p_holm']:.3g}")
    print("written", EVAL_DIR / "summary.json")


if __name__ == "__main__":
    main()
