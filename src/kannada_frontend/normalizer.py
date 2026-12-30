"""Kannada text normalizer: raw text -> the spoken-form text that is fed to the TTS model.

Order of operations (each stage is visible through :meth:`KannadaNormalizer.normalize_verbose`):

 1. Unicode NFC; unify quotes/dashes/ellipsis; Kannada digits -> ASCII; strip ZWJ/ZWNJ.
 2. Remove OpenSLR ``_letter``/``_letter-en`` acronym tags; split letter<->digit runs
    (``ಟಿ20`` -> ``ಟಿ 20``) but keep ``1906ರಲ್ಲಿ`` together for the suffix rule.
 3. Abbreviations (ಡಾ. -> ಡಾಕ್ಟರ್, ಕಿ.ಮೀ. -> ಕಿಲೋಮೀಟರ್, ...).
 4. **All numeric patterns in one pass, before any punctuation handling**, so the ``.`` in
    ``3.5`` or ``05.11.2026`` can never be mistaken for a full stop:
    currency, dates, times, percentages, mixed fractions, fractions, ranges, negatives,
    ``X.5 ಲಕ್ಷ``, decimals, number+Kannada-suffix, plain numbers (cardinal, or digit by
    digit for phone-like strings).
 5. Latin letters: all-caps or <=3-letter tokens are spelled with Kannada letter names
    (``GPS`` -> ``ಜಿ ಪಿ ಎಸ್``); longer lowercase words are left as they are and counted in
    ``unhandled_latin`` (policy documented in PLAN §P1.3).
 6. Symbols (+ = & @ # ...), then punctuation: keep ``. , ? !``, map ``; :`` to ``,``,
    drop the rest; collapse whitespace.

Everything is deterministic; no network, no torch.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from . import numbers as N

# ----------------------------------------------------------------------------- tables
KANNADA_DIGITS = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")

UNICODE_PUNCT = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "−": "-", "…": ".",
    "।": ".", "॥": ".",  # danda, double danda
    " ": " ",
}

CURRENCY = {"₹": "ರೂಪಾಯಿ", "$": "ಡಾಲರ್", "€": "ಯೂರೋ", "£": "ಪೌಂಡ್", "ರೂ": "ರೂಪಾಯಿ"}
CURRENCY_MINOR = {"₹": "ಪೈಸೆ", "ರೂ": "ಪೈಸೆ", "$": "ಸೆಂಟ್", "€": "ಸೆಂಟ್", "£": "ಪೆನ್ಸ್"}

SYMBOLS = {"+": " ಪ್ಲಸ್ ", "=": " ಸಮ ", "&": " ಮತ್ತು ", "@": " ಅಟ್ ", "#": " ಹ್ಯಾಶ್ ",
           "°": " ಡಿಗ್ರಿ ", "%": " ಶೇಕಡಾ ", "₹": " ರೂಪಾಯಿ ", "$": " ಡಾಲರ್ ", "€": " ಯೂರೋ ", "£": " ಪೌಂಡ್ "}

MONTHS = ["ಜನವರಿ", "ಫೆಬ್ರವರಿ", "ಮಾರ್ಚ್", "ಏಪ್ರಿಲ್", "ಮೇ", "ಜೂನ್", "ಜುಲೈ", "ಆಗಸ್ಟ್",
          "ಸೆಪ್ಟೆಂಬರ್", "ಅಕ್ಟೋಬರ್", "ನವೆಂಬರ್", "ಡಿಸೆಂಬರ್"]

# Abbreviation -> expansion. Keys are matched as whole tokens (the trailing dots included).
ABBREVIATIONS = {
    "ಡಾ.": "ಡಾಕ್ಟರ್", "ಡಾ": "ಡಾಕ್ಟರ್", "ಪ್ರೊ.": "ಪ್ರೊಫೆಸರ್", "ಶ್ರೀ.": "ಶ್ರೀ", "ಶ್ರೀಮತಿ.": "ಶ್ರೀಮತಿ",
    "ಕು.": "ಕುಮಾರಿ", "ಕಿ.ಮೀ.": "ಕಿಲೋಮೀಟರ್", "ಕಿ.ಮೀ": "ಕಿಲೋಮೀಟರ್", "ಮೀ.": "ಮೀಟರ್",
    "ಸೆಂ.ಮೀ.": "ಸೆಂಟಿಮೀಟರ್", "ಸೆಂ.ಮೀ": "ಸೆಂಟಿಮೀಟರ್", "ಮಿ.ಮೀ.": "ಮಿಲಿಮೀಟರ್", "ಕೆ.ಜಿ.": "ಕೆಜಿ", "ಕೆ.ಜಿ": "ಕೆಜಿ",
    "ಶೇ.": "ಶೇಕಡಾ", "ಶೇ": "ಶೇಕಡಾ", "ಕ್ರಿ.ಶ.": "ಕ್ರಿಸ್ತ ಶಕ", "ಕ್ರಿ.ಪೂ.": "ಕ್ರಿಸ್ತ ಪೂರ್ವ",
    "ಸಂ.": "ಸಂಪುಟ", "ಪು.": "ಪುಟ", "ಉದಾ.": "ಉದಾಹರಣೆಗೆ", "ಇ.": "ಇಸವಿ",
    "Dr.": "ಡಾಕ್ಟರ್", "Dr": "ಡಾಕ್ಟರ್", "Mr.": "ಮಿಸ್ಟರ್", "Mrs.": "ಮಿಸೆಸ್", "Ms.": "ಮಿಸ್", "Prof.": "ಪ್ರೊಫೆಸರ್",
    "etc.": "ಇತ್ಯಾದಿ", "e.g.": "ಉದಾಹರಣೆಗೆ", "i.e.": "ಅಂದರೆ", "vs.": "ವರ್ಸಸ್", "vs": "ವರ್ಸಸ್",
}
# Units that follow a number (``5 km`` -> ``ಐದು ಕಿಲೋಮೀಟರ್``).
UNITS_AFTER_NUMBER = {
    "km": "ಕಿಲೋಮೀಟರ್", "kg": "ಕಿಲೋಗ್ರಾಂ", "cm": "ಸೆಂಟಿಮೀಟರ್", "mm": "ಮಿಲಿಮೀಟರ್", "ml": "ಮಿಲಿಲೀಟರ್",
    "gm": "ಗ್ರಾಂ", "mg": "ಮಿಲಿಗ್ರಾಂ", "hz": "ಹರ್ಟ್ಜ್", "khz": "ಕಿಲೋಹರ್ಟ್ಜ್", "mb": "ಎಂಬಿ", "gb": "ಜಿಬಿ",
    "°c": "ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್", "°f": "ಡಿಗ್ರಿ ಫ್ಯಾರನ್‌ಹೀಟ್", "°": "ಡಿಗ್ರಿ",
}

LATIN_LETTER_NAMES = {
    "A": "ಎ", "B": "ಬಿ", "C": "ಸಿ", "D": "ಡಿ", "E": "ಇ", "F": "ಎಫ್", "G": "ಜಿ", "H": "ಎಚ್", "I": "ಐ",
    "J": "ಜೆ", "K": "ಕೆ", "L": "ಎಲ್", "M": "ಎಂ", "N": "ಎನ್", "O": "ಒ", "P": "ಪಿ", "Q": "ಕ್ಯೂ", "R": "ಆರ್",
    "S": "ಎಸ್", "T": "ಟಿ", "U": "ಯು", "V": "ವಿ", "W": "ಡಬ್ಲ್ಯೂ", "X": "ಎಕ್ಸ್", "Y": "ವೈ", "Z": "ಝೆಡ್",
}

# Words after which a digit string is read digit by digit.
DIGIT_CONTEXT_WORDS = {"ಫೋನ್", "ಮೊಬೈಲ್", "ದೂರವಾಣಿ", "ನಂಬರ್", "ಓಟಿಪಿ", "OTP", "ಪಿನ್", "PIN", "ಕೋಡ್",
                       "ಖಾತೆ", "ಪಿನ್‌ಕೋಡ್", "ಹೆಲ್ಪ್‌ಲೈನ್", "ಸಂಪರ್ಕಿಸಿ", "ಕರೆ", "ಡಯಲ್"}
DIGIT_CONTEXT_WORDS = {w.replace("‌", "").replace("‍", "") for w in DIGIT_CONTEXT_WORDS}  # stage 1 strips joiners
PHONE_MIN_DIGITS = 7

# Small lexicon of frequent English loanwords in Kannada text -> Kannada spelling (PLAN §P1.3 Latin policy).
# Matched case-insensitively as whole words; anything else that is lowercase and > 3 letters is left
# as-is and counted in ``unhandled_latin`` (the MMS tokenizer would drop it, so it is reported).
ENGLISH_LEXICON = {
    "laptop": "ಲ್ಯಾಪ್ಟಾಪ್", "computer": "ಕಂಪ್ಯೂಟರ್", "mobile": "ಮೊಬೈಲ್", "phone": "ಫೋನ್", "internet": "ಇಂಟರ್ನೆಟ್",
    "email": "ಇಮೇಲ್", "online": "ಆನ್ಲೈನ್", "offline": "ಆಫ್ಲೈನ್", "video": "ವಿಡಿಯೋ", "app": "ಆ್ಯಪ್",
    "password": "ಪಾಸ್ವರ್ಡ್", "bank": "ಬ್ಯಾಂಕ್", "account": "ಅಕೌಂಟ್", "ticket": "ಟಿಕೆಟ್", "bus": "ಬಸ್",
    "train": "ಟ್ರೈನ್", "office": "ಆಫೀಸ್", "college": "ಕಾಲೇಜ್", "school": "ಸ್ಕೂಲ್", "doctor": "ಡಾಕ್ಟರ್",
    "hospital": "ಹಾಸ್ಪಿಟಲ್", "police": "ಪೊಲೀಸ್", "cricket": "ಕ್ರಿಕೆಟ್", "team": "ಟೀಮ್", "match": "ಮ್ಯಾಚ್",
    "hello": "ಹಲೋ", "okay": "ಓಕೆ", "ok": "ಓಕೆ", "sorry": "ಸಾರಿ", "thanks": "ಥ್ಯಾಂಕ್ಸ್", "please": "ಪ್ಲೀಸ್",
    "file": "ಫೈಲ್", "download": "ಡೌನ್ಲೋಡ್", "upload": "ಅಪ್ಲೋಡ್", "meeting": "ಮೀಟಿಂಗ್", "message": "ಮೆಸೇಜ್",
    "number": "ನಂಬರ್", "sir": "ಸರ್", "madam": "ಮೇಡಂ", "shop": "ಶಾಪ್", "hotel": "ಹೋಟೆಲ್", "coffee": "ಕಾಫಿ",
    "tea": "ಟೀ", "radio": "ರೇಡಿಯೋ", "television": "ಟೆಲಿವಿಷನ್", "tv": "ಟಿವಿ", "software": "ಸಾಫ್ಟ್ವೇರ್",
    "engineer": "ಎಂಜಿನಿಯರ್", "exam": "ಎಕ್ಸಾಮ್", "result": "ರಿಸಲ್ಟ್", "class": "ಕ್ಲಾಸ್", "signal": "ಸಿಗ್ನಲ್",
}

_KN = "ಀ-೿"
_NUM = r"\d{1,3}(?:,\d{2,3})+|\d+"          # grouped (Indian or Western) or plain
_CUR_SYM = r"(?:₹|\$|€|£|ರೂ\.?)"
# Case/ordinal suffixes that writers often separate from the number with a space
# ("1622 ಕ್ಕೆ", "2015 ರ ವರೆಗೆ", "12 ರಿಂದ 15") but that are spoken attached.
_MAGNITUDES = "ಸಾವಿರ|ಲಕ್ಷ|ಕೋಟಿ"
_SEP_SUFFIXES = "|".join(["ರಂದು", "ರಲ್ಲಿ", "ರಲ್ಲೂ", "ರಿಂದ", "ರವರೆಗೆ", "ರಷ್ಟು", "ರನ್ನು", "ಕ್ಕಿಂತ", "ಕ್ಕೂ", "ಕ್ಕೆ",
                           "ನೆಯ", "ನೇ", "ನೆ", "ಅನ್ನು", "ನ್ನು", "ರ"])
_MONEY_SUFFIXES = f"{_SEP_SUFFIXES}|ರಂತೆ|ಗಳ|ಗೆ"
_PERCENT_ABBR_RE = re.compile(rf"(?<![{_KN}])ಶೇ\.?\s*(?=\d)")   # ಶೇ.50, ಶೇ 50

NUMERIC_RE = re.compile(
    rf"""
    (?P<currency>(?P<cur_sym>{_CUR_SYM})\s*(?P<cur_num>{_NUM})(?:\.(?P<cur_frac>\d{{1,2}}))?
        (?:\s*(?P<cur_mag>{_MAGNITUDES})(?=ಕ್ಕೆ|ದಷ್ಟು|[^{_KN}]|$))?
        (?:(?P<cur_suf>{_MONEY_SUFFIXES}|ದಷ್ಟು)(?![{_KN}]))?)
  | (?P<cur_after>(?P<ca_num>{_NUM})(?:\.(?P<ca_frac>\d{{1,2}}))?\s*(?P<ca_sym>₹|ರೂ\.|ರೂ(?![{_KN}])))
  | (?P<phone>(?<![\d,.])(?P<ph>0\d{{1,4}}[\s-]\d{{6,8}}|(?:\+91[\s-]?)?(?:0\d{{1,4}}|1800|[6-9]\d{{1,4}})(?:[\s-]\d{{2,5}}){{1,3}})(?![\d,.]\d)(?:\s(?P<ph_suf>ಗೆ|ಕ್ಕೆ|ಅನ್ನು|ನ್ನು)(?![\u0c80-\u0cff]))?)
  | (?P<date>(?<!\d)(?P<d_day>\d{{1,2}})[/\-.](?P<d_mon>\d{{1,2}})[/\-.](?P<d_year>\d{{4}}|\d{{2}})(?!\d)(?:\s?(?P<d_suf>ರಂದು|{_SEP_SUFFIXES})(?![ಀ-೿]))?)
  | (?P<time>(?<!\d)(?P<t_h>\d{{1,2}}):(?P<t_m>\d{{2}})(?::\d{{2}})?(?:\s*(?P<t_ampm>[AaPp]\.?[Mm]\.?))?(?:\s?(?P<t_suf>ಕ್ಕೆ|ಗೆ))?(?![\wಀ-೿]))
  | (?P<time_ampm>(?<!\d)(?P<ta_h>\d{{1,2}})\s*(?P<ta_ampm>[AaPp]\.?[Mm]\.?)(?:\s?(?P<ta_suf>ಕ್ಕೆ|ಗೆ))?(?![\wಀ-೿]))
  | (?P<percent>(?P<p_num>{_NUM})(?:\.(?P<p_frac>\d+))?\s*%(?:(?P<p_suf>{_SEP_SUFFIXES})(?![{_KN}]))?)
  | (?P<mixed>(?<!\d)(?P<m_int>\d+)\s+(?P<m_num>\d)/(?P<m_den>\d{{1,2}})(?!\d))
  | (?P<fraction>(?<!\d)(?P<f_num>\d{{1,2}})/(?P<f_den>\d{{1,2}})(?!\d))
  | (?P<range>(?<![\d.])(?P<r_a>\d+)\s*-\s*(?P<r_b>\d+)(?!\d|\.\d)(?:\s?(?P<r_suf>{_SEP_SUFFIXES})(?![{_KN}]))?)
  | (?P<negative>(?<![\w\d.])-(?P<n_num>\d+(?:\.\d+)?))
  | (?P<halfmag>(?<!\d)(?P<h_int>\d+)\.5\s+(?P<h_unit>ಲಕ್ಷ|ಕೋಟಿ|ಸಾವಿರ))
  | (?P<decimal>(?<!\d)(?P<dc_int>{_NUM})\.(?P<dc_frac>\d+)(?!\d)(?:\s?(?P<dc_suf>{_SEP_SUFFIXES})(?![{_KN}]))?)
  | (?P<numsuffix>(?P<ns_num>{_NUM})(?:(?P<ns_suf>[{_KN}]+)|\s(?P<ns_suf_sep>{_SEP_SUFFIXES})(?![{_KN}])))
  | (?P<number>{_NUM})
    """,
    re.VERBOSE,
)

# Kannada digit zero (U+0CE6) between a letter/vowel sign and a consonant is a typo for anusvara (U+0C82).
_ZERO_AS_ANUSVARA_RE = re.compile("(?<=[ಅ-ಹಾ-ೌ])೦(?=[ಕ-ಹ])")
_LETTER_TAG_RE = re.compile(r"_letter(?:-en)?")
_KN_BEFORE_DIGIT_RE = re.compile(rf"([{_KN}])(\d)")
_DIGIT_BEFORE_UNIT_RE = re.compile(r"(\d)(?=(?:ಕಿ|ಸೆಂ|ಮಿ|ಮೀ|ಕೆ)\.)")
_LATIN_DIGIT_RE = re.compile(r"([A-Za-z])(\d)|(\d)([A-Za-z])")
_LATIN_THEN_KN_RE = re.compile(rf"([A-Za-z])([{_KN}])")
_KN_THEN_LATIN_RE = re.compile(rf"([{_KN}])([A-Za-z])")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]+")
_UNIT_RE = re.compile(r"(?<=[\dಀ-೿])\s*(" + "|".join(map(re.escape, sorted(UNITS_AFTER_NUMBER, key=len, reverse=True))) + r")(?![A-Za-z])", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!])")
_REPEAT_PUNCT_RE = re.compile(r"([.,?!])(?:\s*[.,?!])+")


class KannadaNormalizer:
    """See module docstring. ``keep_punctuation`` is the set of characters that survive stage 6."""

    def __init__(self, keep_punctuation: str = ".,?!", spell_latin: bool = True, strip_joiners: bool = True):
        self.keep_punctuation = set(keep_punctuation)
        self.spell_latin = spell_latin
        self.strip_joiners = strip_joiners
        self.unhandled_latin: Counter = Counter()

    # ------------------------------------------------------------------ public API
    def normalize(self, text: str) -> str:
        return self.normalize_verbose(text)[-1][1]

    def normalize_verbose(self, text: str) -> list[tuple[str, str]]:
        trace: list[tuple[str, str]] = [("input", text)]
        if not text or not text.strip():
            return trace + [("output", "")]
        t = self._stage_unicode(text); trace.append(("unicode", t))
        t = self._stage_tags_and_splits(t); trace.append(("tags_splits", t))
        t = self._stage_abbreviations(t); trace.append(("abbreviations", t))
        t = self._stage_numbers(t); trace.append(("numbers", t))
        t = self._stage_latin(t); trace.append(("latin", t))
        t = self._stage_symbols_punct(t); trace.append(("output", t))
        return trace

    # ------------------------------------------------------------------ stages
    def _stage_unicode(self, t: str) -> str:
        t = unicodedata.normalize("NFC", t)
        for k, v in UNICODE_PUNCT.items():
            t = t.replace(k, v)
        t = _ZERO_AS_ANUSVARA_RE.sub("ಂ", t)   # ಅ೦ಗ typed with the digit zero -> ಅಂಗ
        t = t.translate(KANNADA_DIGITS)
        if self.strip_joiners:
            t = t.replace("‌", "").replace("‍", "")
        return _WS_RE.sub(" ", t).strip()

    def _stage_tags_and_splits(self, t: str) -> str:
        t = _LETTER_TAG_RE.sub("", t)
        t = _KN_BEFORE_DIGIT_RE.sub(r"\1 \2", t)                  # ಟಿ20 -> ಟಿ 20
        t = _DIGIT_BEFORE_UNIT_RE.sub(r"\1 ", t)                 # 5ಕಿ.ಮೀ. -> 5 ಕಿ.ಮೀ.
        t = _LATIN_DIGIT_RE.sub(lambda m: " ".join(g for g in m.groups() if g), t)
        t = _LATIN_THEN_KN_RE.sub(r"\1 \2", t)                   # xನೂರು -> x ನೂರು
        t = _KN_THEN_LATIN_RE.sub(r"\1 \2", t)                   # ನಾಲ್ಕುx -> ನಾಲ್ಕು x
        return _WS_RE.sub(" ", t).strip()

    def _stage_abbreviations(self, t: str) -> str:
        t = _PERCENT_ABBR_RE.sub("ಶೇಕಡಾ ", t)
        out = []
        for tok in t.split(" "):
            core, trail = tok, ""
            while core and core[-1] in ",;:?!)\"'" :
                trail = core[-1] + trail; core = core[:-1]
            lead = ""
            while core and core[0] in "(\"'":
                lead += core[0]; core = core[1:]
            exp = ABBREVIATIONS.get(core)
            if exp is None and core.endswith(".") and core[:-1] in ABBREVIATIONS:
                exp = ABBREVIATIONS[core[:-1]]
            out.append(lead + (exp if exp is not None else core) + trail)
        t = " ".join(out)
        t = _UNIT_RE.sub(lambda m: " " + UNITS_AFTER_NUMBER[m.group(1).lower()], t)
        return t

    def _stage_numbers(self, t: str) -> str:
        return NUMERIC_RE.sub(self._numeric_repl, t)

    def _stage_latin(self, t: str) -> str:
        if not self.spell_latin:
            return t

        def repl(m: re.Match) -> str:
            tok = m.group(0)
            if tok.lower() in ENGLISH_LEXICON and not (tok.isupper() and len(tok) <= 3):
                return ENGLISH_LEXICON[tok.lower()]
            if tok.isupper() or len(tok) <= 3:
                return " ".join(LATIN_LETTER_NAMES[c.upper()] for c in tok)
            self.unhandled_latin[tok] += 1
            return tok

        return _LATIN_TOKEN_RE.sub(repl, t)

    def _stage_symbols_punct(self, t: str) -> str:
        for sym, word in SYMBOLS.items():
            t = t.replace(sym, word)
        out = []
        for ch in t:
            if ch in self.keep_punctuation:
                out.append(ch)
            elif ch in ";:":
                out.append("," if "," in self.keep_punctuation else " ")
            elif ch.isspace():
                out.append(" ")
            elif unicodedata.category(ch)[0] in "PS":   # other punctuation/symbols
                out.append(" ")
            else:
                out.append(ch)
        t = "".join(out)
        t = _WS_RE.sub(" ", t).strip()
        t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)
        t = _REPEAT_PUNCT_RE.sub(lambda m: "." if "." in m.group(0) or "?" in m.group(0) or "!" in m.group(0) else ",", t)
        t = t.strip(" ,")
        return t

    # ------------------------------------------------------------------ numeric dispatch
    def _numeric_repl(self, m: re.Match) -> str:
        kind = m.lastgroup
        g = m.groupdict()
        if kind == "currency":
            return self._currency(g["cur_sym"], g["cur_num"], g["cur_frac"], g["cur_mag"], g["cur_suf"])
        if kind == "cur_after":
            return self._currency(g["ca_sym"], g["ca_num"], g["ca_frac"])
        if kind == "phone":
            digits = re.sub(r"\D", "", g["ph"])
            if len(digits) >= (8 if g["ph"][0] in "01+" else 10):  # mobile numbers have 10 digits
                out = N.digits(digits)
                return " " + (N.with_suffix(out, g["ph_suf"]) if g["ph_suf"] else out) + " "
            parts = re.split(r"[\s-]+", g["ph"])
            if len(parts) == 2 and "-" in g["ph"]:  # 90-95, 8000-9000
                return self._range(*parts, g["ph_suf"])
            words = " ".join(self._cardinal(x) for x in parts if x.isdigit())
            return " " + N.with_suffix(words, g["ph_suf"] or "") + " "
        if kind == "date":
            out = self._date(g["d_day"], g["d_mon"], g["d_year"]).strip()
            if g["d_suf"]:
                out = N.with_suffix(out, g["d_suf"])
            return f" {out} "
        if kind == "time":
            return self._time(g["t_h"], g["t_m"], g["t_ampm"], g["t_suf"])
        if kind == "time_ampm":
            return self._time(g["ta_h"], "00", g["ta_ampm"], g["ta_suf"])
        if kind == "percent":
            num = self._int_or_decimal(g["p_num"], g["p_frac"])
            return f" ಶೇಕಡಾ {N.with_suffix(num, g['p_suf'] or '')} "
        if kind == "mixed":
            if g["m_num"] == "1" and g["m_den"] == "2":
                return " " + N.and_a_half(int(g["m_int"])) + " "
            return f" {N.cardinal(int(g['m_int']))} {N.fraction(int(g['m_num']), int(g['m_den']))} "
        if kind == "fraction":
            return " " + N.fraction(int(g["f_num"]), int(g["f_den"])) + " "
        if kind == "range":
            return self._range(g["r_a"], g["r_b"], g["r_suf"])
        if kind == "negative":
            val = g["n_num"]
            words = N.decimal(*val.split(".")) if "." in val else self._cardinal(val)
            return f" ಮೈನಸ್ {words} "
        if kind == "halfmag":
            return f" {N.and_a_half(int(g['h_int']))} {g['h_unit']} "
        if kind == "decimal":
            return " " + N.with_suffix(self._int_or_decimal(g["dc_int"], g["dc_frac"]), g["dc_suf"] or "") + " "
        if kind == "numsuffix":
            return " " + N.with_suffix(self._cardinal(g["ns_num"]), g["ns_suf"] or g["ns_suf_sep"]) + " "
        if kind == "number":
            return " " + self._number(m) + " "
        return m.group(0)

    @staticmethod
    def _digits_of(s: str) -> str:
        return s.replace(",", "")

    def _cardinal(self, s: str) -> str:
        d = self._digits_of(s)
        n = int(d)
        if n > N.MAX_CARDINAL:
            return N.digits(d)
        return N.cardinal(n)

    def _int_or_decimal(self, s: str, frac: str | None) -> str:
        return N.decimal(self._digits_of(s), frac) if frac else self._cardinal(s)

    def _range(self, a: str, b: str, suffix: str | None) -> str:
        """10-15 -> ಹತ್ತರಿಂದ ಹದಿನೈದು; 2020-21ರಲ್ಲಿ -> ... ಇಪ್ಪತ್ತೊಂದರಲ್ಲಿ."""
        return f" {N.with_suffix(self._cardinal(a), 'ರಿಂದ')} {N.with_suffix(self._cardinal(b), suffix or '')} "

    def _number(self, m: re.Match) -> str:
        raw = m.group("number")
        d = self._digits_of(raw)
        prev = m.string[: m.start()].rstrip().split(" ")[-1] if m.start() else ""
        prev = prev.strip(",.:;")
        if ("," not in raw and len(d) >= PHONE_MIN_DIGITS) or (len(d) > 1 and d[0] == "0") or prev in DIGIT_CONTEXT_WORDS:
            return N.digits(d)
        return self._cardinal(raw)

    def _currency(self, sym: str, num: str, frac: str | None, magnitude: str | None = None, suffix: str | None = None) -> str:
        key = "ರೂ" if sym.startswith("ರೂ") else sym
        major = CURRENCY[key]
        if magnitude:  # ₹5 ಲಕ್ಷ -> ಐದು ಲಕ್ಷ ರೂಪಾಯಿ, ₹2.5 ಕೋಟಿ -> ಎರಡೂವರೆ ಕೋಟಿ ರೂಪಾಯಿ
            whole = self._digits_of(num)
            count = N.and_a_half(int(whole)) if frac == "5" and int(whole) else self._int_or_decimal(num, frac)
            return f" {self._money_suffix(f'{count} {magnitude} {major}', suffix)} "
        words = f"{self._cardinal(num)} {major}"
        if suffix and not (frac and int(frac) > 0):
            return f" {self._money_suffix(words, suffix)} "
        if frac and int(frac) > 0:
            words += f" {N.cardinal(int(frac.ljust(2, '0')))} {CURRENCY_MINOR[key]}"
        return f" {words} "

    @staticmethod
    def _money_suffix(words: str, suffix: str | None) -> str:
        """ರೂಪಾಯಿ + ಕ್ಕೆ -> ರೂಪಾಯಿಗೆ, ರೂಪಾಯಿ + ರಲ್ಲಿ -> ರೂಪಾಯಿಯಲ್ಲಿ."""
        if not suffix:
            return words
        if words.endswith("ರೂಪಾಯಿ"):
            if suffix in ("ಕ್ಕೆ", "ಕ್ಕೂ", "ಕ್ಕಿಂತ"):
                suffix = {"ಕ್ಕೆ": "ಗೆ", "ಕ್ಕೂ": "ಗೂ", "ಕ್ಕಿಂತ": "ಗಿಂತ"}[suffix]
            elif suffix == "ಅನ್ನು":
                suffix = "ಯನ್ನು"
            elif suffix[0] in "ರದ" and suffix != "ರವರೆಗೆ":
                suffix = "ಯ" + suffix[1:]
            elif suffix == "ರವರೆಗೆ":
                suffix = "ವರೆಗೆ"
        return words + suffix

    def _date(self, day: str, mon: str, year: str) -> str:
        d, mo = int(day), int(mon)
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            # not a date after all: read the parts as plain numbers
            return f" {N.cardinal(d)} {N.cardinal(mo)} {N.cardinal(int(year))} "
        y = int(year) if len(year) == 4 else int(year) + (2000 if int(year) < 50 else 1900)  # 05.11.98 is 1998
        return f" {N.ordinal(d)} {MONTHS[mo - 1]} {N.cardinal(y)} "

    @staticmethod
    def _part_of_day(hour: int, am: bool) -> str:
        if am:
            return "ರಾತ್ರಿ" if hour < 4 else "ಬೆಳಿಗ್ಗೆ"
        return "ಮಧ್ಯಾಹ್ನ" if hour < 4 else "ಸಂಜೆ" if hour < 7 else "ರಾತ್ರಿ"

    def _time(self, h: str, mi: str, ampm: str | None, suffix: str | None = None) -> str:
        hh, mm = int(h), int(mi)
        if hh > 24 or mm > 59:
            return f" {N.cardinal(hh)} {N.cardinal(mm)} "
        words = f"{N.cardinal(hh)} ಗಂಟೆ"
        if mm == 30:
            words = f"{N.and_a_half(hh)} ಗಂಟೆ" if hh else words
        elif mm:
            words += f" {N.cardinal(mm)} ನಿಮಿಷ"
        if ampm:
            words = f"{self._part_of_day(hh % 12, ampm[0] in 'Aa')} {words}"
        if suffix:  # "10:30ಕ್ಕೆ" -> "... ಗಂಟೆಗೆ", "10:15ಕ್ಕೆ" -> "... ನಿಮಿಷಕ್ಕೆ"
            words = words + ("ಗೆ" if words.endswith("ಗಂಟೆ") else "ಕ್ಕೆ")
        return f" {words} "
