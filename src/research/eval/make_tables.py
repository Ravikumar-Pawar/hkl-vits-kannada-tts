"""P1.7h: every paper table, generated from result files (never typed by hand).

Inputs: results/eval/summary.json, results/eval/frontend/summary.json, results/dataset_stats.json,
results/param_counts.json, results/rtf.json, results/mos/summary.json (whichever exist).
Outputs: results/tables/<name>.{csv,md,tex} and results/tables/RESULTS.md.
With --final, the tables, figures and summaries are copied to results/final/ (P2.7 freeze).

Usage:
    python src/research/eval/make_tables.py [--final]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.eval.common import DATASET, DEFAULT_DATASET, EVAL_DIR, RESULTS_DIR  # noqa: E402

TABLES = RESULTS_DIR / "tables"
SYSTEM_ORDER = ["GT", "S0", "S0n", "S1", "S2", "S2-alpha0", "A1", "A2", "A3", "A4", "A5", "A6"]
METRIC_LABELS = {
    "corpus_cer_mms": "CER % (MMS-ASR)", "corpus_wer_mms": "WER % (MMS-ASR)", "corpus_cer_asr2": "CER % (ASR-2)",
    "mcd_db": "MCD (dB)", "f0_rmse_cents": "log-F0 RMSE (cents)", "vuv_error": "V/UV error", "rate_error": "|log rate ratio|",
}
PERCENT = {"corpus_cer_mms", "corpus_wer_mms", "corpus_cer_asr2"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fmt(v, pct=False, nd=2):
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    return f"{100 * v:.{nd}f}" if pct else f"{v:.{nd}f}"


def write(name: str, header: list[str], rows: list[list[str]], caption: str) -> str:
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: s.replace("%", "\\%").replace("±", "$\\pm$").replace("_", "\\_")  # noqa: E731
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{esc(caption)}}}", f"\\label{{tab:{name}}}",
           "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule", " & ".join(esc(h) for h in header) + " \\\\",
           "\\midrule"] + [" & ".join(esc(c) for c in r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return "\n".join(md)


def objective_table(summary: dict, set_name: str) -> str | None:
    S = summary["sets"].get(set_name)
    if not S:
        return None
    metrics = [m for m in METRIC_LABELS if any(m in d for d in S["per_system"].values())]
    header = ["System", "Seeds"] + [METRIC_LABELS[m] for m in metrics]
    rows = []
    for system in sorted(S["per_system"], key=lambda s: SYSTEM_ORDER.index(s) if s in SYSTEM_ORDER else 99):
        d = S["per_system"][system]
        row = [system, str(len(d["runs"]))]
        for m in metrics:
            if m not in d:
                row.append("–"); continue
            if d[m]["n_seeds"] > 1:
                row.append(f"{fmt(d[m]['mean'], m in PERCENT)} ± {fmt(d[m]['sd'], m in PERCENT)}")
            else:
                run = S["per_run"][d["runs"][0]][m]
                lo, hi = run["ci95"]
                row.append(f"{fmt(d[m]['mean'], m in PERCENT)} [{fmt(lo, m in PERCENT)}, {fmt(hi, m in PERCENT)}]")
        rows.append(row)
    cap = (f"Objective results on the {'OpenSLR-79 test split' if set_name == 'test' else 'targeted test set'}. "
           "Multi-seed systems: mean ± sd over seeds; single runs: value [bootstrap 95% CI].")
    return write(f"objective_{set_name}", header, rows, cap)


def comparison_table(summary: dict, set_name: str) -> str | None:
    S = summary["sets"].get(set_name)
    if not S or not S["comparisons"]:
        return None
    rows = []
    for m, fam in S["comparisons"].items():
        for r in fam:
            pct = m.startswith("cer") or m.startswith("wer")
            rows.append([METRIC_LABELS.get(m, m), f"{r['a']} vs {r['b']}", str(r["n_pairs"]),
                         f"{fmt(r['mean_diff_a_minus_b'], pct, 3)} [{fmt(r['ci95'][0], pct, 3)}, {fmt(r['ci95'][1], pct, 3)}]",
                         f"{r['p_holm']:.3g}", "yes" if r["significant_0.05"] else "no",
                         " / ".join(map(str, r["n_seeds"]))])
    return write(f"comparisons_{set_name}", ["Metric", "Pair (a vs b)", "n", "mean(a−b) [95% CI]", "p (Holm)", "sig.", "seeds a / b"], rows,
                 f"Paired comparisons on the {set_name} set (Wilcoxon signed-rank, Holm-corrected; negative = a better). "
                 "The test covers different sentences, not different training runs: with 1 seed, a significant "
                 "difference can come from the training run alone.")


def category_table(summary: dict) -> str | None:
    S = summary["sets"].get("targeted")
    if not S or not S["per_category"]:
        return None
    systems = sorted({S["per_run"][n]["system"] for n in S["per_category"]},
                     key=lambda s: SYSTEM_ORDER.index(s) if s in SYSTEM_ORDER else 99)
    cats = sorted({c for d in S["per_category"].values() for c in d.get("mms", {})})
    rows = []
    for c in cats:
        row = [c]
        for s in systems:
            vals = [S["per_category"][n]["mms"][c]["corpus_cer"] for n in S["per_category"]
                    if S["per_run"][n]["system"] == s and c in S["per_category"][n].get("mms", {})]
            row.append(fmt(sum(vals) / len(vals), True, 1) if vals else "–")
        rows.append(row)
    return write("targeted_by_category", ["Category"] + systems, rows,
                 "Targeted test set: CER % (MMS-ASR) per category (mean over seeds).")


def frontend_table(fe: dict) -> str | None:
    if not fe or not (fe.get("normalizer") or fe.get("g2p")):
        return None
    rows = []
    for part, label in (("normalizer", "Normalizer (char. error rate)"), ("g2p", "G2P (phone error rate)")):
        for cat, d in sorted((fe.get(part) or {}).items(), key=lambda kv: (kv[0] != "ALL", kv[0])):
            rows.append([label, cat, str(d["n"]), fmt(d["old_error_rate"], True, 1), fmt(d["new_error_rate"], True, 1),
                         fmt(d["old_exact_rate"], True, 1), fmt(d["new_exact_rate"], True, 1)])
    return write("frontend", ["Component", "Category", "n", "Old err %", "New err %", "Old exact %", "New exact %"], rows,
                 "Front-end accuracy on the native-speaker gold sets: old (prototype) vs new front-end.")


def dataset_table(ds: dict) -> str | None:
    if not ds:
        return None
    rows = [[k, str(v["n_utterances"]), str(v["n_speakers"]), fmt(v["duration"]["hours"], False, 2),
             fmt(v["duration"]["mean_s"], False, 2)] for k, v in ds["splits"].items()]
    rows.append(["total (untrimmed)", str(ds["raw"]["n_utterances"]), str(ds["raw"]["n_speakers"]),
                 fmt(ds["raw"]["hours_untrimmed"], False, 2), fmt(ds["raw"]["duration_untrimmed"]["mean_s"], False, 2)])
    return write("dataset", ["Split", "Utterances", "Speakers", "Hours", "Mean dur. (s)"], rows,
                 f"{'OpenSLR-79 Kannada male' if DATASET == DEFAULT_DATASET else DATASET} data after preparation (16 kHz, silence-trimmed), speaker-stratified and text-grouped split.")


def params_table(pc: dict) -> str | None:
    if not pc:
        return None
    rows = [[s, f"{d['generator_total'] / 1e6:.2f}", f"{d['hkl_branch'] / 1e6:.2f}", f"{d['prosody_head'] / 1e6:.3f}",
             f"{d['trainable'] / 1e6:.2f}"] for s, d in pc["systems"].items()]
    return write("params", ["System", "Generator (M)", "Kannada linguistic encoder (M)", "Prosody head (M)", "Trainable incl. disc. (M)"], rows,
                 f"Parameter counts measured from the constructed models ({pc.get('num_speakers', 36)} speaker(s)).")


def rtf_table(rtf: dict) -> str | None:
    if not rtf or not rtf.get("measurements"):
        return None
    rows = [[m["name"], m["device_name"], str(m["n"]), f"{m['rtf_median']:.3f}", f"{m['latency_median_s']:.3f}"]
            for m in rtf["measurements"]]
    return write("rtf", ["System", "Device", "n", "RTF (median)", "Latency s (median)"], rows,
                 "Real-time factor (synthesis time / audio duration), measured.")


def mos_table(mos: dict) -> str | None:
    if not mos:
        return None
    rows = [[s, str(d["n_ratings"]), f"{d['mean']:.2f} ± {d['ci95_halfwidth']:.2f}"] for s, d in mos.get("mos", {}).items()]
    out = write("mos", ["System", "Ratings", "MOS ± 95% CI"], rows,
                f"Naturalness MOS ({mos.get('n_listeners_kept', '?')} listeners kept, {mos.get('n_listeners_removed', '?')} removed by the pre-registered rule).")
    if mos.get("cmos"):
        c = mos["cmos"]
        write("cmos", ["Pair", "Ratings", "CMOS [95% CI]", "p"],
              [[c["pair"], str(c["n"]), f"{c['mean']:.2f} [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]", f"{c['p']:.3g}"]], "CMOS.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="freeze into results/final/ (P2.7)")
    args = ap.parse_args()
    parts = []
    summary = load(EVAL_DIR / "summary.json")
    if summary:
        for s in ("test", "targeted"):
            parts += [objective_table(summary, s), comparison_table(summary, s)]
        parts.append(category_table(summary))
    parts += [frontend_table(load(EVAL_DIR / "frontend" / "summary.json")), dataset_table(load(RESULTS_DIR / "dataset_stats.json")),
              params_table(load(RESULTS_DIR / "param_counts.json")), rtf_table(load(RESULTS_DIR / "rtf.json")),
              mos_table(load(RESULTS_DIR / "mos" / "summary.json"))]
    parts = [p for p in parts if p]
    head = ["# RESULTS (generated, do not edit)", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by src/research/eval/make_tables.py.",
            "Every number in the paper must come from this file (CLAUDE.md §4).", ""]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "RESULTS.md").write_text("\n".join(head) + "\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"{len(parts)} tables -> {TABLES}")
    if args.final:
        final = RESULTS_DIR / "final"
        if final.exists():
            raise SystemExit(f"{final} already exists; remove it deliberately before re-freezing")
        shutil.copytree(TABLES, final / "tables")
        if (RESULTS_DIR / "figures").exists():
            shutil.copytree(RESULTS_DIR / "figures", final / "figures")
        shutil.copytree(EVAL_DIR, final / "eval", ignore=shutil.ignore_patterns("_selftest"))
        for f in ("dataset_stats.json", "param_counts.json", "rtf.json"):
            if (RESULTS_DIR / f).exists():
                shutil.copy(RESULTS_DIR / f, final / f)
        shutil.copy(TABLES / "RESULTS.md", final / "RESULTS.md")
        print("frozen into", final)


if __name__ == "__main__":
    main()
