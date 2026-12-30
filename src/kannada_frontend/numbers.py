"""Kannada number verbalisation: cardinals, ordinals, digit strings, decimals, halves and
case-suffix sandhi.

Everything is table-driven and unit-tested (tests/test_normalizer.py). The forms follow
standard spoken Kannada:

    250        ಇನ್ನೂರ ಐವತ್ತು
    1906       ಸಾವಿರದ ಒಂಬೈನೂರ ಆರು
    2026       ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರು
    1,00,000   ಒಂದು ಲಕ್ಷ
    4ನೇ        ನಾಲ್ಕನೇ          (ordinal: stem + ನೇ)
    1906ರಲ್ಲಿ   ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ   (case suffix attached with sandhi)
    3 1/2      ಮೂರೂವರೆ          (N and a half)
    3.14       ಮೂರು ದಶಮಾಂಶ ಒಂದು ನಾಲ್ಕು

The native-speaker gold set (src/research/gold/normalizer_gold.tsv) is where these forms get
confirmed or corrected; this module is the single place to fix them.
"""
from __future__ import annotations

ZERO = "ಸೊನ್ನೆ"
UNITS = ["", "ಒಂದು", "ಎರಡು", "ಮೂರು", "ನಾಲ್ಕು", "ಐದು", "ಆರು", "ಏಳು", "ಎಂಟು", "ಒಂಬತ್ತು"]
TEENS = {
    10: "ಹತ್ತು", 11: "ಹನ್ನೊಂದು", 12: "ಹನ್ನೆರಡು", 13: "ಹದಿಮೂರು", 14: "ಹದಿನಾಲ್ಕು",
    15: "ಹದಿನೈದು", 16: "ಹದಿನಾರು", 17: "ಹದಿನೇಳು", 18: "ಹದಿನೆಂಟು", 19: "ಹತ್ತೊಂಬತ್ತು",
}
TENS = {20: "ಇಪ್ಪತ್ತು", 30: "ಮೂವತ್ತು", 40: "ನಲವತ್ತು", 50: "ಐವತ್ತು", 60: "ಅರವತ್ತು",
        70: "ಎಪ್ಪತ್ತು", 80: "ಎಂಬತ್ತು", 90: "ತೊಂಬತ್ತು"}
# Hundreds have their own fused forms. Second column = form when something follows.
HUNDREDS = {
    1: ("ನೂರು", "ನೂರ"), 2: ("ಇನ್ನೂರು", "ಇನ್ನೂರ"), 3: ("ಮುನ್ನೂರು", "ಮುನ್ನೂರ"), 4: ("ನಾನೂರು", "ನಾನೂರ"),
    5: ("ಐನೂರು", "ಐನೂರ"), 6: ("ಆರುನೂರು", "ಆರುನೂರ"), 7: ("ಏಳುನೂರು", "ಏಳುನೂರ"),
    8: ("ಎಂಟುನೂರು", "ಎಂಟುನೂರ"), 9: ("ಒಂಬೈನೂರು", "ಒಂಬೈನೂರ"),
}
THOUSAND = ("ಸಾವಿರ", "ಸಾವಿರದ")
LAKH = ("ಲಕ್ಷ", "ಲಕ್ಷದ")
CRORE = ("ಕೋಟಿ", "ಕೋಟಿ")
MAX_CARDINAL = 99_99_99_999  # 99 crore 99 lakh 99 thousand 999

U_SIGN = "ು"   # ು
UU_SIGN = "ೂ"  # ೂ
# independent vowel -> dependent sign, for joining a vowel-initial unit onto a tens stem
_VOWEL_TO_SIGN = {"ಅ": "", "ಆ": "ಾ", "ಇ": "ಿ", "ಈ": "ೀ", "ಉ": "ು", "ಊ": "ೂ",
                  "ಎ": "ೆ", "ಏ": "ೇ", "ಐ": "ೈ", "ಒ": "ೊ", "ಓ": "ೋ", "ಔ": "ೌ"}


def _join_stem(stem: str, word: str) -> str:
    """Attach ``word`` to ``stem`` (which ends in a consonant with inherent 'a')."""
    if word and word[0] in _VOWEL_TO_SIGN:
        return stem + _VOWEL_TO_SIGN[word[0]] + word[1:]
    return stem + word


def strip_final_u(word: str) -> str:
    """ಹತ್ತು -> ಹತ್ತ (the stem used before suffixes). Words not ending in ು are unchanged."""
    return word[:-1] if word.endswith(U_SIGN) else word


def below_hundred(n: int) -> str:
    if n < 10:
        return UNITS[n]
    if n < 20:
        return TEENS[n]
    tens, unit = divmod(n, 10)
    if unit == 0:
        return TENS[tens * 10]
    return _join_stem(strip_final_u(TENS[tens * 10]), UNITS[unit])


def below_thousand(n: int) -> str:
    h, rest = divmod(n, 100)
    if h == 0:
        return below_hundred(rest)
    full, before_rest = HUNDREDS[h]
    if rest == 0:
        return full
    return f"{before_rest} {below_hundred(rest)}"


def _magnitude(count: int, unit: tuple[str, str], rest: int, drop_one: bool) -> str:
    word = unit[1] if rest else unit[0]
    if count == 1 and drop_one and rest:
        # "ಸಾವಿರದ ಒಂಬೈನೂರ ಆರು" (1906): the leading ಒಂದು is normally dropped in speech
        return word
    return f"{below_thousand(count)} {word}".strip()


def cardinal(n: int) -> str:
    """Cardinal number words for 0 <= n <= MAX_CARDINAL."""
    if n < 0:
        return f"ಮೈನಸ್ {cardinal(-n)}"
    if n > MAX_CARDINAL:
        raise ValueError(f"{n} is beyond the cardinal range; use digits()")
    if n == 0:
        return ZERO
    parts: list[str] = []
    crore, n = divmod(n, 1_00_00_000)
    lakh, n = divmod(n, 1_00_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(_magnitude(crore, CRORE, lakh + thousand + n, drop_one=False))
    if lakh:
        parts.append(_magnitude(lakh, LAKH, thousand + n, drop_one=False))
    if thousand:
        parts.append(_magnitude(thousand, THOUSAND, n, drop_one=not (crore or lakh)))
    if n:
        parts.append(below_thousand(n))
    return " ".join(parts)


def digits(s: str) -> str:
    """Digit-by-digit reading (phone numbers, OTPs, codes): '0801' -> 'ಸೊನ್ನೆ ಎಂಟು ಸೊನ್ನೆ ಒಂದು'."""
    return " ".join(ZERO if ch == "0" else UNITS[int(ch)] for ch in s if ch.isdigit())


def ordinal(n: int, suffix: str = "ನೇ") -> str:
    """ನಾಲ್ಕು -> ನಾಲ್ಕನೇ. ``suffix`` may be ನೇ, ನೆಯ or ನೆ."""
    return with_suffix(cardinal(n), suffix)


# How the case and ordinal endings that can follow a number begin.
CASE_SUFFIX_STARTS = ("ನೇ", "ನೆ", "ಅನ್ನ", "ನ್ನ", "ಕ್ಕ", "ಗೆ", "ಗೂ", "ಗಿಂತ", "ವರೆಗ", "ರಂದ", "ರಲ್ಲ", "ರಿಂದ", "ರವರೆಗ", "ರವರ", "ರಷ್ಟ",
                      "ರನ್ನ", "ರಂತೆ", "ರೊಳಗ", "ರೊಂದಿಗ", "ರಾಚೆ", "ರದ್ದ", "ದಷ್ಟ")


def _glide(suffix: str, genitive: str, glide: str, dative: str) -> str:
    """Case suffix after a number word that does not end in ು."""
    if suffix.startswith("ರ"):
        return genitive + suffix[1:]
    for accusative in ("ಅನ್ನ", "ನ್ನ"):
        if suffix.startswith(accusative):
            return glide + "ನ್ನ" + suffix[len(accusative):]
    if suffix.startswith("ಕ್ಕಿ") or suffix.startswith("ಗಿ"):
        return dative + "ಿ" + suffix[suffix.index("ಿ") + 1:]
    if suffix in ("ಕ್ಕೆ", "ಗೆ", "ಕ್ಕೂ", "ಗೂ"):
        return dative + suffix[-1]
    return suffix


def with_suffix(number_words: str, suffix: str) -> str:
    """Attach a Kannada case/ordinal suffix to the last word of ``number_words`` with sandhi.

    ಆರು + ರಲ್ಲಿ -> ಆರರಲ್ಲಿ ; ಹತ್ತು + ನೇ -> ಹತ್ತನೇ ; ಸಾವಿರ + ರಲ್ಲಿ -> ಸಾವಿರದಲ್ಲಿ ;
    ಲಕ್ಷ + ರ -> ಲಕ್ಷದ ; ಕೋಟಿ + ರಲ್ಲಿ -> ಕೋಟಿಯಲ್ಲಿ ; ಒಂದು + ಅನ್ನು -> ಒಂದನ್ನು
    """
    if not suffix:
        return number_words
    head, _, last = number_words.rpartition(" ")
    if suffix != "ರ" and not suffix.startswith(CASE_SUFFIX_STARTS):  # an ordinary word written without a space: 5ಜನ -> ಐದು ಜನ
        return f"{number_words} {suffix}"
    if suffix.startswith("ವರೆಗ"):                  # 5ವರೆಗೆ -> ಐದರವರೆಗೆ
        suffix = "ರ" + suffix
    if last.endswith(U_SIGN):
        stem = last[:-1]
        if suffix == "ಗೆ":  # dative after -u stems: ನಾಲ್ಕು + ಗೆ -> ನಾಲ್ಕಕ್ಕೆ
            suffix = "ಕ್ಕೆ"
        if suffix[0] == "ಅ":
            suffix = suffix[1:]
        elif suffix[0] in _VOWEL_TO_SIGN:
            suffix = _VOWEL_TO_SIGN[suffix[0]] + suffix[1:]
        joined = stem + suffix
    elif last in (THOUSAND[0], LAKH[0]):    # ಸಾವಿರವನ್ನು, ಸಾವಿರಕ್ಕೆ
        joined = last + _glide(suffix, genitive="ದ", glide="ವ", dative="ಕ್ಕ")
    elif last in (CRORE[0], ZERO):          # ಕೋಟಿಯನ್ನು, ಕೋಟಿಗೆ
        joined = last + _glide(suffix, genitive="ಯ", glide="ಯ", dative="ಗ")
    else:
        joined = last + suffix
    return f"{head} {joined}".strip()


def and_a_half(n: int) -> str:
    """3 -> ಮೂರೂವರೆ (three and a half). Falls back to 'N ಮತ್ತು ಅರ್ಧ' for magnitude words."""
    if n == 0:  # 0.5 ಲಕ್ಷ -> ಅರ್ಧ ಲಕ್ಷ
        return "ಅರ್ಧ"
    words = cardinal(n)
    head, _, last = words.rpartition(" ")
    if last.endswith(U_SIGN):
        return f"{head} {last[:-1]}{UU_SIGN}ವರೆ".strip()
    return f"{words} ಮತ್ತು ಅರ್ಧ"


def decimal(int_part: str, frac_part: str) -> str:
    """'3' , '14' -> 'ಮೂರು ದಶಮಾಂಶ ಒಂದು ನಾಲ್ಕು'."""
    return f"{cardinal(int(int_part))} ದಶಮಾಂಶ {digits(frac_part)}"


FRACTIONS = {(1, 2): "ಅರ್ಧ", (1, 4): "ಕಾಲು", (3, 4): "ಮುಕ್ಕಾಲು"}


def fraction(num: int, den: int) -> str:
    if (num, den) in FRACTIONS:
        return FRACTIONS[(num, den)]
    return f"{cardinal(num)} ಬೈ {cardinal(den)}"
