"""P1.7f: front-end accuracy, old (20261111 notebook) vs new (kannada_frontend), on the gold sets.

Normalizer: exact-match rate and character error rate of the normalised text against the
annotator's ``expected`` (both passed through text_for_scoring so punctuation conventions do
not count), overall and per category.
G2P: phone error rate (edit distance over phone tokens / reference phones) against ``expected``;
the old G2P's syllable units are mapped onto the same phone set first.

Only VERIFIED rows are scored unless --allow-unverified (then the draft ``proposed`` column is
NOT used as reference; unverified rows have no reference and are skipped anyway, so the flag
only matters once at least one row is verified).

Usage:
    python src/research/eval/frontend_eval.py
Writes results/eval/frontend/{normalizer.csv,g2p.csv,summary.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kannada_frontend import FRONTEND_VERSION, KannadaG2P, KannadaNormalizer  # noqa: E402
from research.eval.common import EVAL_DIR, REPO, read_table, text_for_scoring, write_table  # noqa: E402
from research.eval.legacy_frontend import LegacyG2P, LegacyNormalizer, legacy_units_to_phones  # noqa: E402

GOLD = Path(__file__).resolve().parents[1] / "gold"


def lev(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unverified", dest="allow_unverified", action="store_true")
    args = ap.parse_args()

    def usable(r, ref_col):
        return r.get(ref_col, "").strip() and (r.get("status", "").upper() == "VERIFIED" or args.allow_unverified)

    new_n, old_n = KannadaNormalizer(), LegacyNormalizer()
    rows_n = []
    for r in read_table(GOLD / "normalizer_gold.tsv"):
        if not usable(r, "expected"):
            continue
        ref = text_for_scoring(r["expected"])
        out = {"id": r["id"], "category": r["category"], "raw": r["raw"], "expected": ref}
        for tag, n in (("new", new_n), ("old", old_n)):
            hyp = text_for_scoring(n.normalize(r["raw"]))
            out[f"{tag}_output"] = hyp
            out[f"{tag}_exact"] = int(hyp == ref)
            out[f"{tag}_char_edits"] = lev(list(ref), list(hyp))
        out["ref_chars"] = len(ref)
        rows_n.append(out)

    new_g, old_g = KannadaG2P(), LegacyG2P()
    rows_g = []
    for r in read_table(GOLD / "g2p_gold.tsv"):
        if not usable(r, "expected"):
            continue
        ref = r["expected"].split()
        new = new_g.word_to_phones(r["word"])
        old = legacy_units_to_phones(old_g.convert_word(r["word"]))
        rows_g.append({"id": r["id"], "category": r["category"], "word": r["word"], "expected": " ".join(ref),
                       "new_output": " ".join(new), "old_output": " ".join(old), "ref_phones": len(ref),
                       "new_edits": lev(ref, new), "old_edits": lev(ref, old),
                       "new_exact": int(new == ref), "old_exact": int(old == ref)})

    out_dir = EVAL_DIR / "frontend"
    if rows_n:
        write_table(out_dir / "normalizer.csv", rows_n)
    if rows_g:
        write_table(out_dir / "g2p.csv", rows_g)

    def summarise(rows, edits_key, len_key, exact_key):
        by = defaultdict(list)
        for r in rows:
            by["ALL"].append(r); by[r["category"]].append(r)
        res = {}
        for cat, rs in by.items():
            res[cat] = {"n": len(rs)}
            for tag in ("new", "old"):
                res[cat][f"{tag}_exact_rate"] = sum(r[f"{tag}_{exact_key}"] for r in rs) / len(rs)
                res[cat][f"{tag}_error_rate"] = sum(r[f"{tag}_{edits_key}"] for r in rs) / max(1, sum(r[len_key] for r in rs))
        return res

    summary = {
        "frontend_version": FRONTEND_VERSION,
        "n_normalizer_scored": len(rows_n),
        "n_g2p_scored": len(rows_g),
        "normalizer": summarise(rows_n, "char_edits", "ref_chars", "exact") if rows_n else {},
        "g2p": summarise(rows_g, "edits", "ref_phones", "exact") if rows_g else {},
        "unverified_included": args.allow_unverified,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not rows_n and not rows_g:
        print("No VERIFIED gold rows yet: nothing scored. (Annotator: see src/research/gold/)")
    for part in ("normalizer", "g2p"):
        if summary[part]:
            a = summary[part]["ALL"]
            print(f"{part:10s} n={a['n']:4d}  exact new {a['new_exact_rate']:.3f} old {a['old_exact_rate']:.3f}  "
                  f"error-rate new {a['new_error_rate']:.3f} old {a['old_error_rate']:.3f}")
    print("written", out_dir / "summary.json")


if __name__ == "__main__":
    main()
