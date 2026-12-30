"""P2.3: analyse listening-test responses with the pre-registered rule (PROTOCOL.md).

Usage:
    python src/research/mos/analyze_mos.py --responses src/research/mos/responses   # folder of mos_*.json
Writes results/mos/summary.json and results/mos/responses_anonymised.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))
from research.data.common import RESULTS_DIR  # noqa: E402
from research.eval.stats import holm  # noqa: E402

N_BOOT = 10_000


def clustered_bootstrap(ratings: list[tuple[str, str, float]], rng) -> tuple[float, float]:
    """Two-way (listener x sentence) clustered bootstrap of the mean."""
    listeners = sorted({r[0] for r in ratings}); sentences = sorted({r[1] for r in ratings})
    by = defaultdict(list)
    for l, s, v in ratings:
        by[(l, s)].append(v)
    means = []
    for _ in range(N_BOOT):
        L = rng.choice(listeners, len(listeners)); Sx = rng.choice(sentences, len(sentences))
        cl = defaultdict(int); cs = defaultdict(int)
        for l in L: cl[l] += 1
        for s in Sx: cs[s] += 1
        num = den = 0.0
        for (l, s), vs in by.items():
            w = cl.get(l, 0) * cs.get(s, 0)
            if w:
                num += w * sum(vs); den += w * len(vs)
        if den:
            means.append(num / den)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", type=Path, default=HERE / "responses")
    ap.add_argument("--key", type=Path, default=HERE / "private" / "key.json")
    args = ap.parse_args()
    from scipy.stats import wilcoxon

    key = json.loads(args.key.read_text(encoding="utf-8"))["key"]
    files = sorted(args.responses.glob("*.json"))
    rng = np.random.default_rng(1234)
    kept, removed, anon = [], [], []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        n_mos_expected = sum(1 for v in key.values() if v["part"] == "mos" and v.get("group") == r.get("group")) + 2
        scores = {x["id"]: x["score"] for x in r.get("mos", []) if x.get("score") is not None}
        low = next((scores[i] for i, v in key.items() if v["system"] == "ANCHOR_LOW" and i in scores), None)
        high = next((scores[i] for i, v in key.items() if v["system"] == "ANCHOR_HIGH" and i in scores), None)
        reasons = []
        if low is None or low >= 3:
            reasons.append(f"low anchor rated {low}")
        if high is None or high <= 2:
            reasons.append(f"high anchor rated {high}")
        if r.get("about", {}).get("native") != "yes":
            reasons.append("not a native Kannada speaker")
        if len(scores) < 0.9 * n_mos_expected:
            reasons.append(f"answered {len(scores)}/{n_mos_expected}")
        rec = {"listener": r["listener"], "group": r.get("group"), "about": r.get("about", {}), "mos": r.get("mos", []),
               "cmos": r.get("cmos", []), "excluded": bool(reasons), "reasons": reasons}
        anon.append(rec)
        (removed if reasons else kept).append(rec)

    mos = defaultdict(list)          # system -> [(listener, sentence, score)]
    for rec in kept:
        for x in rec["mos"]:
            meta = key.get(x["id"])
            if meta and meta["part"] == "mos" and x["score"] is not None:
                mos[meta["system"]].append((rec["listener"], meta["sentence"], float(x["score"])))
    summary = {"n_listeners_total": len(anon), "n_listeners_kept": len(kept), "n_listeners_removed": len(removed),
               "removed_reasons": [r["reasons"] for r in removed], "mos": {}, "mos_comparisons": [], "cmos": None}
    for system, ratings in sorted(mos.items()):
        v = np.array([x[2] for x in ratings])
        lo, hi = clustered_bootstrap(ratings, rng) if len(ratings) > 1 else (float("nan"), float("nan"))
        summary["mos"][system] = {"n_ratings": len(v), "mean": float(v.mean()), "ci95": [lo, hi],
                                  "ci95_halfwidth": float((hi - lo) / 2), "se_ci_halfwidth": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}

    def per_sentence(system):
        d = defaultdict(list)
        for _, s, v in mos.get(system, []):
            d[s].append(v)
        return {s: np.mean(v) for s, v in d.items()}

    fam = []
    for a, b in (("S2", "S1"), ("S1", "S0"), ("S2", "GT")):
        pa, pb = per_sentence(a), per_sentence(b)
        common = sorted(set(pa) & set(pb))
        if len(common) >= 5:
            d = np.array([pa[s] - pb[s] for s in common])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append({"a": a, "b": b, "n_sentences": len(common), "mean_diff": float(d.mean()), "p": p})
    for row, padj in zip(fam, holm([r["p"] for r in fam])):
        row["p_holm"] = padj
    summary["mos_comparisons"] = fam

    cm = []
    for rec in kept:
        for x in rec["cmos"]:
            if x["score"] is None:
                continue
            b_sys = key[x["b"]]["system"]
            score = x["score"] if b_sys == "S2" else -x["score"]  # positive = S2 better
            cm.append((rec["listener"], key[x["b"]]["sentence"], float(score)))
    if cm:
        v = np.array([x[2] for x in cm])
        lo, hi = clustered_bootstrap(cm, rng)      # ratings of one listener or one sentence are not independent
        by_sentence = defaultdict(list)
        for _, s, score in cm:
            by_sentence[s].append(score)
        means = np.array([np.mean(x) for x in by_sentence.values()])
        summary["cmos"] = {"pair": "S2 vs S1 (positive = S2 better)", "n": len(v), "mean": float(v.mean()),
                           "n_sentences": len(means), "ci95": [lo, hi],
                           "p": float(wilcoxon(means).pvalue) if np.any(means != 0) else 1.0}
    out = RESULTS_DIR / "mos"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "responses_anonymised.json").write_text(json.dumps(anon, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_listeners_kept", "n_listeners_removed", "mos", "cmos")}, indent=2))


if __name__ == "__main__":
    main()
