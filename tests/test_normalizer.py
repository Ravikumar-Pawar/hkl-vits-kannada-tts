"""P1.3x: normalizer + number-engine unit tests.

Forms marked ``# native-check`` are linguistically plausible but must be confirmed by the
native-speaker gold set (src/research/gold/normalizer_gold.tsv); if the annotator changes one,
update src/kannada_frontend/numbers.py or normalizer.py AND this expectation.
"""
import pytest

from kannada_frontend import KannadaNormalizer
from kannada_frontend import numbers as N

norm = KannadaNormalizer()


# ----------------------------------------------------------------------------- numbers
CARDINALS = [
    (0, "ಸೊನ್ನೆ"), (1, "ಒಂದು"), (7, "ಏಳು"), (10, "ಹತ್ತು"), (11, "ಹನ್ನೊಂದು"), (15, "ಹದಿನೈದು"),
    (19, "ಹತ್ತೊಂಬತ್ತು"), (20, "ಇಪ್ಪತ್ತು"), (21, "ಇಪ್ಪತ್ತೊಂದು"), (23, "ಇಪ್ಪತ್ತಮೂರು"), (24, "ಇಪ್ಪತ್ತನಾಲ್ಕು"),
    (25, "ಇಪ್ಪತ್ತೈದು"), (26, "ಇಪ್ಪತ್ತಾರು"), (28, "ಇಪ್ಪತ್ತೆಂಟು"), (42, "ನಲವತ್ತೆರಡು"), (83, "ಎಂಬತ್ತಮೂರು"),
    (99, "ತೊಂಬತ್ತೊಂಬತ್ತು"), (100, "ನೂರು"), (101, "ನೂರ ಒಂದು"), (110, "ನೂರ ಹತ್ತು"), (150, "ನೂರ ಐವತ್ತು"),
    (200, "ಇನ್ನೂರು"), (250, "ಇನ್ನೂರ ಐವತ್ತು"), (500, "ಐನೂರು"), (900, "ಒಂಬೈನೂರು"),
    (999, "ಒಂಬೈನೂರ ತೊಂಬತ್ತೊಂಬತ್ತು"), (1000, "ಒಂದು ಸಾವಿರ"), (1001, "ಸಾವಿರದ ಒಂದು"),
    (1906, "ಸಾವಿರದ ಒಂಬೈನೂರ ಆರು"), (2000, "ಎರಡು ಸಾವಿರ"), (2026, "ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರು"),
    (10000, "ಹತ್ತು ಸಾವಿರ"), (12345, "ಹನ್ನೆರಡು ಸಾವಿರದ ಮುನ್ನೂರ ನಲವತ್ತೈದು"), (100000, "ಒಂದು ಲಕ್ಷ"),
    (150000, "ಒಂದು ಲಕ್ಷದ ಐವತ್ತು ಸಾವಿರ"), (1000000, "ಹತ್ತು ಲಕ್ಷ"), (10000000, "ಒಂದು ಕೋಟಿ"),
]


@pytest.mark.parametrize("n,expected", CARDINALS)
def test_cardinal(n, expected):
    assert N.cardinal(n) == expected


def test_ordinal_and_suffix_sandhi():
    assert N.ordinal(4) == "ನಾಲ್ಕನೇ"
    assert N.ordinal(1) == "ಒಂದನೇ"
    assert N.ordinal(4, "ನೆಯ") == "ನಾಲ್ಕನೆಯ"
    assert N.with_suffix(N.cardinal(1906), "ರಲ್ಲಿ") == "ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ"
    assert N.with_suffix(N.cardinal(2015), "ರ") == "ಎರಡು ಸಾವಿರದ ಹದಿನೈದರ"
    assert N.with_suffix(N.cardinal(1622), "ಕ್ಕೆ") == "ಸಾವಿರದ ಆರುನೂರ ಇಪ್ಪತ್ತೆರಡಕ್ಕೆ"
    assert N.with_suffix(N.cardinal(2000), "ರಲ್ಲಿ") == "ಎರಡು ಸಾವಿರದಲ್ಲಿ"   # native-check
    assert N.with_suffix(N.cardinal(11), "ಅನ್ನು") == "ಹನ್ನೊಂದನ್ನು"


def test_halves_decimals_digits_fractions():
    assert N.and_a_half(3) == "ಮೂರೂವರೆ"
    assert N.and_a_half(1) == "ಒಂದೂವರೆ"
    assert N.decimal("3", "14") == "ಮೂರು ದಶಮಾಂಶ ಒಂದು ನಾಲ್ಕು"
    assert N.digits("0801") == "ಸೊನ್ನೆ ಎಂಟು ಸೊನ್ನೆ ಒಂದು"
    assert N.fraction(1, 2) == "ಅರ್ಧ" and N.fraction(3, 4) == "ಮುಕ್ಕಾಲು"
    assert N.cardinal(-5) == "ಮೈನಸ್ ಐದು"


# ----------------------------------------------------------------------------- normalizer
NORMALIZE_CASES = [
    # currency: number first, then unit (review finding F8)
    ("₹250", "ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ"),
    ("₹ 1,00,000", "ಒಂದು ಲಕ್ಷ ರೂಪಾಯಿ"),
    ("₹2.50", "ಎರಡು ರೂಪಾಯಿ ಐವತ್ತು ಪೈಸೆ"),
    ("ರೂ. 500", "ಐನೂರು ರೂಪಾಯಿ"),
    ("500 ರೂ.", "ಐನೂರು ರೂಪಾಯಿ"),
    ("$20", "ಇಪ್ಪತ್ತು ಡಾಲರ್"),
    # the sentence from the notebook / report
    ("ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250 ಆಗಿದೆ ಮತ್ತು ಇದು 2026ರಲ್ಲಿ ಪ್ರಕಟಿಸಲಾಯಿತು.",
     "ಈ ಪುಸ್ತಕದ ಬೆಲೆ ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ ಆಗಿದೆ ಮತ್ತು ಇದು ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರರಲ್ಲಿ ಪ್ರಕಟಿಸಲಾಯಿತು."),
    # decimals, percentages, fractions, ranges, negatives
    ("3.5", "ಮೂರು ದಶಮಾಂಶ ಐದು"),
    ("೪೨.೭ ಡಿಗ್ರಿ", "ನಲವತ್ತೆರಡು ದಶಮಾಂಶ ಏಳು ಡಿಗ್ರಿ"),
    ("25%", "ಶೇಕಡಾ ಇಪ್ಪತ್ತೈದು"),                 # native-check (prefix order)
    ("ಶೇ. 50", "ಶೇಕಡಾ ಐವತ್ತು"),
    ("ಗಂಡಸರಲ್ಲಿ 3 1/2 ಮೊಳ, ಹೆಂಗಸರಲ್ಲಿ 3 ಮೊಳ.", "ಗಂಡಸರಲ್ಲಿ ಮೂರೂವರೆ ಮೊಳ, ಹೆಂಗಸರಲ್ಲಿ ಮೂರು ಮೊಳ."),
    ("1/2 ಕೆ.ಜಿ.", "ಅರ್ಧ ಕೆಜಿ"),
    ("10-20 ಜನ", "ಹತ್ತರಿಂದ ಇಪ್ಪತ್ತು ಜನ"),
    ("12 ರಿಂದ 15 ವರ್ಷ", "ಹನ್ನೆರಡರಿಂದ ಹದಿನೈದು ವರ್ಷ"),
    ("-5 ಡಿಗ್ರಿ", "ಮೈನಸ್ ಐದು ಡಿಗ್ರಿ"),
    ("1.5 ಲಕ್ಷ", "ಒಂದೂವರೆ ಲಕ್ಷ"),
    # dates and times
    ("05/11/2026", "ಐದನೇ ನವೆಂಬರ್ ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರು"),
    ("15-08-1947", "ಹದಿನೈದನೇ ಆಗಸ್ಟ್ ಸಾವಿರದ ಒಂಬೈನೂರ ನಲವತ್ತೇಳು"),
    ("10:30", "ಹತ್ತೂವರೆ ಗಂಟೆ"),
    ("10:15", "ಹತ್ತು ಗಂಟೆ ಹದಿನೈದು ನಿಮಿಷ"),
    ("9 AM", "ಬೆಳಿಗ್ಗೆ ಒಂಬತ್ತು ಗಂಟೆ"),
    ("ರೈಲು 10:30ಕ್ಕೆ ಹೊರಡುತ್ತದೆ.", "ರೈಲು ಹತ್ತೂವರೆ ಗಂಟೆಗೆ ಹೊರಡುತ್ತದೆ."),
    ("ಸಭೆ 4:15 ಕ್ಕೆ", "ಸಭೆ ನಾಲ್ಕು ಗಂಟೆ ಹದಿನೈದು ನಿಮಿಷಕ್ಕೆ"),
    ("ಪಿನ್‌ಕೋಡ್ 560054", "ಪಿನ್ಕೋಡ್ ಐದು ಆರು ಸೊನ್ನೆ ಸೊನ್ನೆ ಐದು ನಾಲ್ಕು"),
    ("ಓಟಿಪಿ 482913 ಹೇಳಬೇಡಿ", "ಓಟಿಪಿ ನಾಲ್ಕು ಎಂಟು ಎರಡು ಒಂಬತ್ತು ಒಂದು ಮೂರು ಹೇಳಬೇಡಿ"),
    ("ನನ್ನ laptop ಕೆಟ್ಟಿದೆ", "ನನ್ನ ಲ್ಯಾಪ್ಟಾಪ್ ಕೆಟ್ಟಿದೆ"),
    ("Bank account", "ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್"),
    # ordinals / attached and detached case suffixes (occur in OpenSLR text)
    ("4ನೆಯ ಶತಮಾನ", "ನಾಲ್ಕನೆಯ ಶತಮಾನ"),
    ("2ನೇ", "ಎರಡನೇ"),
    ("1906ರಲ್ಲಿ", "ಸಾವಿರದ ಒಂಬೈನೂರ ಆರರಲ್ಲಿ"),
    ("೧೯೩೫ರಲ್ಲಿ ಇದನ್ನು", "ಸಾವಿರದ ಒಂಬೈನೂರ ಮೂವತ್ತೈದರಲ್ಲಿ ಇದನ್ನು"),
    ("ಸಂಖ್ಯೆ 1622 ಕ್ಕೆ ಮೇಲ್ಪಟ್ಟು.", "ಸಂಖ್ಯೆ ಸಾವಿರದ ಆರುನೂರ ಇಪ್ಪತ್ತೆರಡಕ್ಕೆ ಮೇಲ್ಪಟ್ಟು."),
    ("ಇವು 2015 ರ ವರೆಗೆ", "ಇವು ಎರಡು ಸಾವಿರದ ಹದಿನೈದರ ವರೆಗೆ"),
    ("12 ಗಾಲಿಗಳಲ್ಲಿ 11 ಅನ್ನು", "ಹನ್ನೆರಡು ಗಾಲಿಗಳಲ್ಲಿ ಹನ್ನೊಂದನ್ನು"),
    # grouping, phone numbers, leading zeros, digit context
    ("1,000,000", "ಹತ್ತು ಲಕ್ಷ"),
    ("9880012345", "ಒಂಬತ್ತು ಎಂಟು ಎಂಟು ಸೊನ್ನೆ ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು"),
    ("ಫೋನ್ 98800", "ಫೋನ್ ಒಂಬತ್ತು ಎಂಟು ಎಂಟು ಸೊನ್ನೆ ಸೊನ್ನೆ"),
    ("0801", "ಸೊನ್ನೆ ಎಂಟು ಸೊನ್ನೆ ಒಂದು"),
    ("080 2345 6789", "ಸೊನ್ನೆ ಎಂಟು ಸೊನ್ನೆ ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು"),
    ("+91 98450-12345", "ಒಂಬತ್ತು ಒಂದು ಒಂಬತ್ತು ಎಂಟು ನಾಲ್ಕು ಐದು ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು"),
    ("1800 425 1234 ಗೆ ಕರೆ", "ಒಂದು ಎಂಟು ಸೊನ್ನೆ ಸೊನ್ನೆ ನಾಲ್ಕು ಎರಡು ಐದು ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕಕ್ಕೆ ಕರೆ"),
    ("1800 425 1234", "ಒಂದು ಎಂಟು ಸೊನ್ನೆ ಸೊನ್ನೆ ನಾಲ್ಕು ಎರಡು ಐದು ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು"),
    ("ಪರೀಕ್ಷೆ 26-01-2026 ರಂದು", "ಪರೀಕ್ಷೆ ಇಪ್ಪತ್ತಾರನೇ ಜನವರಿ ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರರಂದು"),
    ("ದಿನಕ್ಕೆ 6, 7 ಸಾರಿ", "ದಿನಕ್ಕೆ ಆರು, ಏಳು ಸಾರಿ"),
    # alphanumerics, acronym tags, Latin
    ("ಟಿ20", "ಟಿ ಇಪ್ಪತ್ತು"),
    ("ಜಿ_letter-en ಪಿ_letter-en ಎಸ್_letter-en ಸಿಗ್ನಲ್", "ಜಿ ಪಿ ಎಸ್ ಸಿಗ್ನಲ್"),
    ("ಲೇಖಕರು ಟಿ_letter ಜಿ_letter ಶ್ರೀನಿಧಿ.", "ಲೇಖಕರು ಟಿ ಜಿ ಶ್ರೀನಿಧಿ."),
    ("U-ತಿರುವು ಮಾಡಿ", "ಯು ತಿರುವು ಮಾಡಿ"),
    ("GPS", "ಜಿ ಪಿ ಎಸ್"),
    ("ನಾಲ್ಕುxನೂರು ಮೀಟರ್", "ನಾಲ್ಕು ಎಕ್ಸ್ ನೂರು ಮೀಟರ್"),
    ("5 km ದೂರ", "ಐದು ಕಿಲೋಮೀಟರ್ ದೂರ"),
    # abbreviations
    ("ಡಾ. ರಾಜ್", "ಡಾಕ್ಟರ್ ರಾಜ್"),
    ("10 ಕಿ.ಮೀ.", "ಹತ್ತು ಕಿಲೋಮೀಟರ್"),
    # punctuation policy: keep . , ? ! ; map ; : -> , ; drop quotes/brackets/slash
    ("ಹೌದು; ಇಲ್ಲ: ಸರಿ!", "ಹೌದು, ಇಲ್ಲ, ಸರಿ!"),
    ("‘ಸ್ಥಳ ಪರೀಕ್ಷೆ’ ಯ ಮಾದರಿ", "ಸ್ಥಳ ಪರೀಕ್ಷೆ ಯ ಮಾದರಿ"),
    ("ಟಿಸಿಪಿ/ಐಪಿ", "ಟಿಸಿಪಿ ಐಪಿ"),
    ("(ಐ_letter ಎಸ್_letter ಪಿ_letter )", "ಐ ಎಸ್ ಪಿ"),
    ("ಏನು ... ಹೇಳಿದಿರಿ ?", "ಏನು. ಹೇಳಿದಿರಿ?"),
    # whitespace, ZWNJ, empty
    ("  ಎರಡು   ಮೂರು ", "ಎರಡು ಮೂರು"),
    ("ಹರ್ಡ್ಲ‌ಲ್ಸ್", "ಹರ್ಡ್ಲಲ್ಸ್"),
    ("ಆಳುತ್ತಿದ್ದರ೦ತೆ", "ಆಳುತ್ತಿದ್ದರಂತೆ"),          # digit zero typed for anusvara (occurs in OpenSLR)
    ("ಅ೦ಗರಚನಾಶಾಸ್ತ್ರವು", "ಅಂಗರಚನಾಶಾಸ್ತ್ರವು"),
    ("೨೦ ನೇ ಶತಮಾನ", "ಇಪ್ಪತ್ತನೇ ಶತಮಾನ"),
    ("ಮಾರ್ಚಿ ೮ ರಂದು", "ಮಾರ್ಚಿ ಎಂಟರಂದು"),
    ("", ""),
    # decimals must not be broken by punctuation handling, and sentence dots must survive
    ("ಬೆಲೆ 3.5 ಆಗಿದೆ.", "ಬೆಲೆ ಮೂರು ದಶಮಾಂಶ ಐದು ಆಗಿದೆ."),
]


@pytest.mark.parametrize("raw,expected", NORMALIZE_CASES)
def test_normalize(raw, expected):
    assert norm.normalize(raw) == expected


def test_output_contains_no_digits_or_latin_for_corpus_like_inputs():
    for raw, _ in NORMALIZE_CASES:
        out = norm.normalize(raw)
        assert not any(ch.isdigit() for ch in out), (raw, out)
        assert not any("A" <= ch <= "z" and ch.isalpha() for ch in out), (raw, out)


def test_unhandled_latin_is_counted_not_crashed():
    n = KannadaNormalizer()
    assert n.normalize("whatever ಕನ್ನಡ") == "whatever ಕನ್ನಡ"
    assert n.unhandled_latin["whatever"] == 1


def test_verbose_trace_has_all_stages():
    stages = [s for s, _ in norm.normalize_verbose("₹250")]
    assert stages == ["input", "unicode", "tags_splits", "abbreviations", "numbers", "latin", "output"]


def test_keep_punctuation_option():
    n = KannadaNormalizer(keep_punctuation="")
    assert n.normalize("ಹೌದು, ಇಲ್ಲ.") == "ಹೌದು ಇಲ್ಲ"


@pytest.mark.parametrize("raw,want", [
    ("₹5 ಲಕ್ಷ", "ಐದು ಲಕ್ಷ ರೂಪಾಯಿ"),
    ("₹2.5 ಕೋಟಿ", "ಎರಡೂವರೆ ಕೋಟಿ ರೂಪಾಯಿ"),
    ("₹250ಕ್ಕೆ", "ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿಗೆ"),
    ("₹5 ಲಕ್ಷಕ್ಕೆ", "ಐದು ಲಕ್ಷ ರೂಪಾಯಿಗೆ"),
    ("ಶೇ.50", "ಶೇಕಡಾ ಐವತ್ತು"),
    ("50%ರಷ್ಟು", "ಶೇಕಡಾ ಐವತ್ತರಷ್ಟು"),
])
def test_money_and_percent_with_magnitude_or_suffix(raw, want):
    assert norm.normalize(raw) == want


@pytest.mark.parametrize("raw,want", [
    # words written without a space keep the full number
    ("5ಜನ", "ಐದು ಜನ"), ("4ಜಿ", "ನಾಲ್ಕು ಜಿ"), ("5ಕಿ.ಮೀ. ದೂರ", "ಐದು ಕಿಲೋಮೀಟರ್ ದೂರ"),
    # ranges are read the same way whatever the numbers, with their suffix attached
    ("90-95 ಜನ", "ತೊಂಬತ್ತರಿಂದ ತೊಂಬತ್ತೈದು ಜನ"), ("8000-9000", "ಎಂಟು ಸಾವಿರದಿಂದ ಒಂಬತ್ತು ಸಾವಿರ"),
    ("2020-21ರಲ್ಲಿ", "ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತರಿಂದ ಇಪ್ಪತ್ತೊಂದರಲ್ಲಿ"),
    ("080-12345678", "ಸೊನ್ನೆ ಎಂಟು ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು"),
    # decimals
    ("1,234.56", "ಸಾವಿರದ ಇನ್ನೂರ ಮೂವತ್ತನಾಲ್ಕು ದಶಮಾಂಶ ಐದು ಆರು"), ("3.5ರಷ್ಟು", "ಮೂರು ದಶಮಾಂಶ ಐದರಷ್ಟು"),
    ("0.5 ಲಕ್ಷ", "ಅರ್ಧ ಲಕ್ಷ"),
    # two-digit years and the time of day                                      # native-check
    ("05.11.98", "ಐದನೇ ನವೆಂಬರ್ ಸಾವಿರದ ಒಂಬೈನೂರ ತೊಂಬತ್ತೆಂಟು"), ("05.11.26", "ಐದನೇ ನವೆಂಬರ್ ಎರಡು ಸಾವಿರದ ಇಪ್ಪತ್ತಾರು"),
    ("1:15 PM", "ಮಧ್ಯಾಹ್ನ ಒಂದು ಗಂಟೆ ಹದಿನೈದು ನಿಮಿಷ"), ("6:45 PM", "ಸಂಜೆ ಆರು ಗಂಟೆ ನಲವತ್ತೈದು ನಿಮಿಷ"),
    ("9:30 pm", "ರಾತ್ರಿ ಒಂಬತ್ತೂವರೆ ಗಂಟೆ"), ("12:30 AM", "ರಾತ್ರಿ ಹನ್ನೆರಡೂವರೆ ಗಂಟೆ"),
    # suffixes after words that do not end in ು                                 # native-check
    ("1000ಅನ್ನು", "ಒಂದು ಸಾವಿರವನ್ನು"), ("1000ಗೆ", "ಒಂದು ಸಾವಿರಕ್ಕೆ"), ("10000000ಕ್ಕೆ", "ಒಂದು ಕೋಟಿಗೆ"),
    ("10000000ಕ್ಕಿಂತ", "ಒಂದು ಕೋಟಿಗಿಂತ"), ("5ವರೆಗೆ", "ಐದರವರೆಗೆ"), ("0ರಲ್ಲಿ", "ಸೊನ್ನೆಯಲ್ಲಿ"),
])
def test_numbers_with_words_ranges_and_suffixes(raw, want):
    assert norm.normalize(raw) == want
