"""P1.3y / P1.6a: generate DRAFT gold sets for the native-speaker annotator.

Writes (all rows status=UNVERIFIED; nothing here counts as a result until a native speaker
sets status=VERIFIED and fills/corrects ``expected``):

  normalizer_gold.tsv     ~150 raw strings -> spoken form. ``proposed`` = current normalizer output,
                          ``expected`` is EMPTY: the annotator writes the correct spoken form
                          (copying ``proposed`` only if it is right). Scoring uses ``expected`` only,
                          so the gold set is not circular.
  g2p_gold.tsv            300 words sampled from the corpus (stratified: rare letters, conjuncts,
                          geminates, anusvara contexts, long vowels, visarga) -> ``proposed`` phones,
                          ``expected`` empty for the annotator.
  targeted_testset.tsv    ~170 sentences NOT in OpenSLR-79, by category, with ``proposed_normalized``
                          and empty ``expected_normalized_text``. Used for targeted-set CER (P2.2).

Re-running never overwrites rows whose status is VERIFIED (merge by id).

Usage:
    python src/research/gold/make_drafts.py
"""
from __future__ import annotations

import csv
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))
from kannada_frontend import KannadaG2P, KannadaNormalizer  # noqa: E402
from research.data.common import read_raw_tsv  # noqa: E402

SEED = 1234
norm = KannadaNormalizer()
g2p = KannadaG2P()


# ----------------------------------------------------------------------------- io
def read_tsv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_merged(path: Path, rows: list[dict], fields: list[str]) -> tuple[int, int]:
    """Keep existing VERIFIED rows (by id); replace/append the rest."""
    old = {r["id"]: r for r in read_tsv(path)}
    out, kept = [], 0
    for r in rows:
        o = old.get(r["id"])
        if o and o.get("status", "").upper() == "VERIFIED":
            out.append(o); kept += 1
        else:
            out.append(r)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    return len(out), kept


# ----------------------------------------------------------------------------- normalizer gold
NORMALIZER_RAW = {
    "cardinal": ["7", "13", "19", "40", "68", "99", "100", "105", "250", "999", "1000", "1001", "1500", "2026",
                 "10000", "45678", "100000", "250000", "1234567", "10000000"],
    "grouped": ["1,000", "10,000", "1,00,000", "12,50,000", "1,000,000", "3,45,678"],
    "year_suffix": ["1947ರಲ್ಲಿ", "2001ರ", "1999ರಿಂದ", "2020ರವರೆಗೆ", "1857 ರಲ್ಲಿ", "2015 ರ ವರೆಗೆ"],
    "ordinal": ["1ನೇ", "2ನೇ", "3ನೆಯ", "10ನೇ", "21ನೇ", "100ನೇ"],
    "case_suffix": ["5ಕ್ಕೆ", "12ಕ್ಕಿಂತ", "3ರಷ್ಟು", "8ನ್ನು", "40 ಕ್ಕೆ", "11 ಅನ್ನು"],
    "currency": ["₹5", "₹50", "₹250", "₹1,500", "₹2.50", "₹99.99", "₹1,00,000", "500 ರೂ.", "ರೂ. 20", "$100", "€30"],
    "decimal": ["3.5", "0.25", "12.75", "98.6", "೪೨.೭", "100.01"],
    "percent": ["5%", "25%", "72.5%", "100%", "ಶೇ. 40", "ಶೇ 15"],
    "fraction": ["1/2", "3/4", "1/4", "2 1/2", "3 1/2", "5/8"],
    "range": ["10-20", "5 - 7", "1990-2000", "12 ರಿಂದ 15"],
    "date": ["05/11/2026", "15-08-1947", "26.01.1950", "1/1/2000", "31/12/99"],
    "time": ["10:30", "4:15", "7:00", "9 AM", "6:45 PM", "10:30ಕ್ಕೆ", "12:00 ಗೆ"],
    "phone_code": ["9880012345", "080 2345 6789", "ಓಟಿಪಿ 482913", "ಪಿನ್‌ಕೋಡ್ 560054", "ಫೋನ್ 1800", "0801"],
    "kannada_digits": ["೧೯೪೭", "೨೫", "೧೨೩೪೫", "೧೦೦ ರೂ."],
    "negative_temp": ["-5 ಡಿಗ್ರಿ", "-12.5", "40°C", "100°F"],
    "acronym": ["GPS", "ATM", "ISRO", "BMTC", "KSRTC", "UPI", "T20", "ಜಿ_letter-en ಪಿ_letter-en ಎಸ್_letter-en", "U-ತಿರುವು"],
    "english_word": ["laptop", "mobile", "Bank account", "online class", "hello", "software engineer", "sorry"],
    "abbreviation": ["ಡಾ. ರಾಜ್", "ಪ್ರೊ. ರಾವ್", "10 ಕಿ.ಮೀ.", "5 ಕೆ.ಜಿ.", "ಕ್ರಿ.ಪೂ. 300", "ಉದಾ. ಹೀಗೆ"],
    "units": ["5 km", "2 kg", "500 ml", "30 cm", "1.5 ಲಕ್ಷ", "2.5 ಕೋಟಿ"],
    "punctuation": ["ಹೌದು; ಇಲ್ಲ: ಸರಿ!", "‘ಸ್ಥಳ ಪರೀಕ್ಷೆ’", "(ಐ ಎಸ್ ಪಿ)", "ಏನು ... ಹೇಳಿದಿರಿ ?", "ಟಿಸಿಪಿ/ಐಪಿ", "ಅವನು—ಅವಳು"],
    "sentence": [
        "ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250 ಆಗಿದೆ ಮತ್ತು ಇದು 2026ರಲ್ಲಿ ಪ್ರಕಟಿಸಲಾಯಿತು.",
        "ರೈಲು 6:45 PMಗೆ 3ನೇ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್‌ನಿಂದ ಹೊರಡುತ್ತದೆ.",
        "ಮತದಾನ ಪ್ರಮಾಣ 72.5% ಆಗಿತ್ತು.",
        "ಪರೀಕ್ಷೆ 05/11/2026 ರಂದು ಬೆಳಿಗ್ಗೆ 10:30ಕ್ಕೆ ಆರಂಭವಾಗುತ್ತದೆ.",
        "ನನ್ನ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ 9880012345.",
        "ಕರ್ನಾಟಕದ ಜನಸಂಖ್ಯೆ ಸುಮಾರು 6,11,30,704.",
        "ಡಾ. ರಾವ್ ಅವರು 15 ಕಿ.ಮೀ. ನಡೆದರು.",
        "ಅವನು GPS ಬಳಸಿ ದಾರಿ ಕಂಡುಕೊಂಡನು.",
        "ತಾಪಮಾನ -5 ಡಿಗ್ರಿಗೆ ಇಳಿಯಿತು.",
        "ಬಡ್ಡಿ ದರ ಶೇ. 7.25 ಆಗಿದೆ.",
    ],
}


def build_normalizer_gold() -> list[dict]:
    rows = []
    for cat, items in NORMALIZER_RAW.items():
        for i, raw in enumerate(items, 1):
            rows.append({"id": f"norm_{cat}_{i:02d}", "category": cat, "raw": raw, "proposed": norm.normalize(raw),
                         "expected": "", "status": "UNVERIFIED", "note": ""})
    return rows


# ----------------------------------------------------------------------------- g2p gold
G2P_STRATA = [
    ("rare_letter", re.compile(r"[ಋಝಛಢಞಙಔಓಐಠಥಘಖಫ]"), 40),
    ("visarga", re.compile(r"ಃ"), 10),
    ("anusvara", re.compile(r"ಂ."), 45),
    ("geminate", re.compile(r"(.)್\1"), 50),
    ("conjunct", re.compile(r"(.)್(?!\1)[ಕ-ಹ]"), 70),
    ("long_vowel", re.compile(r"[ಆಈಊಏಓಾೀೂೇೋ]"), 45),
    ("other", re.compile(r"."), 40),
]


def build_g2p_gold() -> list[dict]:
    words = sorted({w.strip(".,?!'\"‘’()") for _, t in read_raw_tsv() for w in t.split()})
    words = [w for w in words if w and re.fullmatch(r"[ಀ-೿‌‍]+", w)]
    rng = random.Random(SEED)
    used: set[str] = set()
    rows = []
    for name, rx, n in G2P_STRATA:
        pool = [w for w in words if rx.search(w) and w not in used]
        rng.shuffle(pool)
        for w in pool[:n]:
            used.add(w)
            rows.append({"id": f"g2p_{len(rows) + 1:03d}", "category": name, "word": w,
                         "proposed": " ".join(g2p.word_to_phones(w)), "expected": "", "status": "UNVERIFIED", "note": ""})
    return rows


# ----------------------------------------------------------------------------- targeted test set
CARRIER = "ಈ ಪದವನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಓದಿ: {w}."
TARGETED = {
    "number": [
        "ಈ ಹಳ್ಳಿಯಲ್ಲಿ {n} ಮನೆಗಳಿವೆ.", "ತರಗತಿಯಲ್ಲಿ {n} ವಿದ್ಯಾರ್ಥಿಗಳು ಇದ್ದಾರೆ.", "ಸಭೆಗೆ {n} ಜನರು ಬಂದಿದ್ದರು.",
        "ಗ್ರಂಥಾಲಯದಲ್ಲಿ {n} ಪುಸ್ತಕಗಳಿವೆ.", "ಈ ಊರಿನ ಜನಸಂಖ್ಯೆ {n}.",
    ],
    "year": ["ಅವರು {y}ರಲ್ಲಿ ಜನಿಸಿದರು.", "ಈ ಕಟ್ಟಡವನ್ನು {y}ರಲ್ಲಿ ಕಟ್ಟಲಾಯಿತು.", "{y}ರ ಚುನಾವಣೆಯಲ್ಲಿ ಅವರು ಗೆದ್ದರು."],
    "currency": ["ಈ ಪೆನ್ನಿನ ಬೆಲೆ ₹{n}.", "ಬಸ್ ಟಿಕೆಟ್ ದರ ₹{n} ಆಗಿದೆ.", "ಅಮ್ಮ ಅಂಗಡಿಯಲ್ಲಿ ₹{n} ಖರ್ಚು ಮಾಡಿದರು.",
                 "ಅವನಿಗೆ ತಿಂಗಳಿಗೆ ₹{n} ಸಂಬಳ ಸಿಗುತ್ತದೆ."],
    "date": ["ಪರೀಕ್ಷೆ {d} ರಂದು ನಡೆಯಲಿದೆ.", "ಅವರ ಮದುವೆ {d} ರಂದು ಆಯಿತು.", "ಶಾಲೆ {d} ರಿಂದ ಪುನರಾರಂಭವಾಗುತ್ತದೆ."],
    "time": ["ರೈಲು {t}ಕ್ಕೆ ಹೊರಡುತ್ತದೆ.", "ಸಭೆಯ ಸಮಯ {t} ಆಗಿದೆ.", "ನಾನು ಪ್ರತಿದಿನ {t}ಕ್ಕೆ ಏಳುತ್ತೇನೆ."],
    "phone": ["ನನ್ನ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ {p}.", "ಸಹಾಯವಾಣಿ ಸಂಖ್ಯೆ {p} ಗೆ ಕರೆ ಮಾಡಿ.", "ಓಟಿಪಿ {o} ಅನ್ನು ಯಾರಿಗೂ ಹೇಳಬೇಡಿ."],
    "percent_decimal": ["ಈ ವರ್ಷ ಮಳೆ {pc}% ಹೆಚ್ಚಾಗಿದೆ.", "ಅವನ ಜ್ವರ {dec} ಡಿಗ್ರಿ ಇದೆ.", "ಬಡ್ಡಿ ದರ ಶೇ. {pc} ಆಗಿದೆ.",
                        "ಅವಳು {f} ಕೆ.ಜಿ. ಅಕ್ಕಿ ತಂದಳು."],
    "acronym_english": ["ನಾನು GPS ಬಳಸಿ ದಾರಿ ಕಂಡುಹಿಡಿದೆ.", "ಅವರು ATM ನಿಂದ ಹಣ ತೆಗೆದರು.", "ISRO ಹೊಸ ಉಪಗ್ರಹ ಉಡಾಯಿಸಿತು.",
                        "KSRTC ಬಸ್ ತಡವಾಗಿ ಬಂತು.", "ನನ್ನ laptop ಕೆಟ್ಟು ಹೋಗಿದೆ.", "ಇಂದು online class ಇದೆ.",
                        "ನಾನು UPI ಮೂಲಕ ಹಣ ಕಳುಹಿಸಿದೆ.", "ಅವನು software engineer ಆಗಿ ಕೆಲಸ ಮಾಡುತ್ತಾನೆ.",
                        "ನಿನ್ನೆ T20 ಪಂದ್ಯ ನೋಡಿದೆ.", "ದಯವಿಟ್ಟು ನಿಮ್ಮ password ಬದಲಿಸಿ.", "BMTC ಬಸ್ ಪಾಸ್ ಸಿಕ್ಕಿತು.",
                        "ನಮ್ಮ college ನಲ್ಲಿ ಸಮಾರಂಭ ಇದೆ.", "ಅವರು ಬ್ಯಾಂಕ್ account ತೆರೆದರು.", "ನನಗೆ ಒಂದು message ಬಂತು.",
                        "ಡಾ. ರಾವ್ ಇಂದು ರಜೆಯಲ್ಲಿದ್ದಾರೆ."],
    "conjunct": ["ಸ್ತ್ರೀ", "ಕ್ಷೇತ್ರ", "ವಿಜ್ಞಾನ", "ಪ್ರಶ್ನೆ", "ಸ್ವಾತಂತ್ರ್ಯ", "ರಾಷ್ಟ್ರೀಯ", "ಉತ್ಸಾಹ", "ಸಂಸ್ಕೃತಿ", "ಅಧ್ಯಕ್ಷ",
                 "ಪ್ರಾರ್ಥನೆ", "ವ್ಯಕ್ತಿತ್ವ", "ಸ್ಪರ್ಧೆ", "ದ್ವೀಪ", "ಶ್ರದ್ಧೆ", "ಆಶ್ಚರ್ಯ"],
    "geminate": ["ಅಕ್ಕ", "ಅಪ್ಪ", "ಅಮ್ಮ", "ಹಳ್ಳಿ", "ಬೆಕ್ಕು", "ಕಲ್ಲು", "ಹಣ್ಣು", "ಎತ್ತು", "ಮುತ್ತು", "ಹಗ್ಗ", "ಬೆಟ್ಟ",
                 "ಕಟ್ಟಡ", "ದೊಡ್ಡ", "ಮಕ್ಕಳು", "ಗುಡ್ಡ"],
    "long_vowel": ["ಕಾಲು ಮತ್ತು ಕಲೆ", "ಮಾಲೆ ಮತ್ತು ಮಲೆ", "ದೀಪ ಮತ್ತು ದಿನ", "ಸೂರ್ಯ ಮತ್ತು ಸುರ", "ಓದು ಮತ್ತು ಒಡೆ",
                   "ಏಳು ಮತ್ತು ಎಲೆ", "ಊರು ಮತ್ತು ಉರಿ", "ಈಗ ಮತ್ತು ಇದು", "ಕೇಳು ಮತ್ತು ಕೆಲಸ", "ಬೇಡ ಮತ್ತು ಬೆಳಕು"],
    "anusvara": ["ಸಂಗೀತ", "ಪಂಚಾಯಿತಿ", "ಕಂಠ", "ಅಂತ್ಯ", "ಕಂಬ", "ಸಂಸಾರ", "ಸಂಯಮ", "ಸಂವಾದ", "ಶಂಖ", "ಗಂಗಾ"],
    "rare_letter": ["ಋತು", "ಋಷಿ", "ಝರಿ", "ಛತ್ರಿ", "ಔಷಧ", "ಢಮರು", "ಘಟನೆ", "ಫಲ", "ಠಾಣೆ", "ದುಃಖ"],
}
VALUES = {
    "n": ["7", "18", "45", "112", "360", "1250", "4,500", "12,000", "1,25,000", "3,40,567"],
    "y": ["1947", "1956", "1999", "2008", "2024"],
    "d": ["15/08/2025", "26-01-2026", "02/10/2024", "31/12/2025"],
    "t": ["6:30", "9:15", "10:00", "5:45"],
    "p": ["9845012345", "080 2222 3333", "1800 425 1234"],
    "o": ["482913", "905117"],
    "pc": ["12.5", "40", "7.25"],
    "dec": ["98.6", "101.2"],
    "f": ["2 1/2", "1/2"],
}


def build_targeted(corpus_texts: set[str]) -> list[dict]:
    rng = random.Random(SEED)
    rows = []

    def add(cat, text):
        if text in corpus_texts:
            return
        rows.append({"id": f"tgt_{cat}_{sum(r['category'] == cat for r in rows) + 1:02d}", "category": cat,
                     "raw_text": text, "proposed_normalized": norm.normalize(text), "expected_normalized_text": "",
                     "status": "UNVERIFIED", "note": ""})

    for cat, items in TARGETED.items():
        if cat in ("conjunct", "geminate", "long_vowel", "anusvara", "rare_letter"):
            for w in items:
                add(cat, CARRIER.format(w=w))
            continue
        if cat == "acronym_english":
            for s in items:
                add(cat, s)
            continue
        key = {"number": "n", "year": "y", "currency": "n", "date": "d", "time": "t"}.get(cat)
        for tpl in items:
            if cat == "phone":
                vals = VALUES["o"] if "{o}" in tpl else VALUES["p"]
                for v in vals:
                    add(cat, tpl.replace("{o}", v).replace("{p}", v))
                continue
            if cat == "percent_decimal":
                k = re.search(r"\{(\w+)\}", tpl).group(1)
                for v in VALUES[k]:
                    add(cat, tpl.replace("{" + k + "}", v))
                continue
            vals = list(VALUES[key])
            rng.shuffle(vals)
            for v in vals[: 4 if cat in ("number", "currency") else 3]:
                add(cat, tpl.replace("{" + key + "}", v))
    return rows


def main() -> None:
    corpus = {t for _, t in read_raw_tsv()}
    n1, k1 = write_merged(HERE / "normalizer_gold.tsv", build_normalizer_gold(),
                          ["id", "category", "raw", "proposed", "expected", "status", "note"])
    n2, k2 = write_merged(HERE / "g2p_gold.tsv", build_g2p_gold(),
                          ["id", "category", "word", "proposed", "expected", "status", "note"])
    rows = build_targeted(corpus)
    n3, k3 = write_merged(HERE / "targeted_testset.tsv", rows,
                          ["id", "category", "raw_text", "proposed_normalized", "expected_normalized_text", "status", "note"])
    from collections import Counter

    print(f"normalizer_gold.tsv  {n1} rows ({k1} verified kept)")
    print(f"g2p_gold.tsv         {n2} rows ({k2} verified kept)")
    print(f"targeted_testset.tsv {n3} rows ({k3} verified kept) by category: {dict(Counter(r['category'] for r in rows))}")
    print("unhandled Latin seen by the normalizer:", dict(norm.unhandled_latin))


if __name__ == "__main__":
    main()
