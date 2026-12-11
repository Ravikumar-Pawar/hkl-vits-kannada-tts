"""Rule-based Kannada grapheme-to-phoneme conversion (IPA-like phones, one phone per token).

Design (PLAN.md §P1.3):
* **Phones, not syllables.** ``ಕಾ`` -> ``k aː``; the old syllable units (``kaa``, ``ksha``)
  are gone, so the phoneme inventory is small and every conjunct is covered by the
  general consonant + virama rule.
* **Virama (್)** emits the bare consonant. Geminates fall out of that rule
  (``ಕ್ಕೆ`` -> ``k k e``), which fixes the dropped-vowel bug in ``ಎಡಕ್ಕೆ``.
* **Anusvara (ಂ)** becomes the homorganic nasal of the following consonant
  (velar ŋ, palatal ɲ, retroflex ɳ, dental n, labial m); ``m`` elsewhere.
* **Visarga (ಃ)** -> ``h``. **Nukta** forms ``ಜ಼``/``ಫ಼`` -> ``z``/``f``.
* All 13 independent vowels, 34 consonants + ಱ/ೞ, all 14 vowel signs, length marks
  (decomposed ೇ/ೈ/ೀ/ೋ) and ZWJ/ZWNJ are handled; the input is NFC-normalised first.
* Word boundaries are emitted as ``|``; sentence punctuation as ``.`` or ``,``.
* Characters the rules do not know (e.g. Latin letters) become a single ``<unk>`` per run
  and are reported through :meth:`KannadaG2P.unknown_characters`.

The phoneme tokenizer's inventory is *generated* from the tables in this file
(:func:`kannada_frontend.phonemes.build_phoneme_inventory`), so the two can never drift.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# --- Unicode constants -------------------------------------------------------------------
VIRAMA = "್"
ANUSVARA = "ಂ"
VISARGA = "ಃ"
CANDRABINDU = "ಁ"
SPACING_CANDRABINDU = "ಀ"
NUKTA = "಼"
AVAGRAHA = "ಽ"
LENGTH_MARK = "ೕ"      # ೕ : ೆ+ೕ = ೇ, ಿ+ೕ = ೀ, ೊ+ೕ = ೋ
AI_LENGTH_MARK = "ೖ"   # ೖ : ೆ+ೖ = ೈ
ZWNJ = "‌"
ZWJ = "‍"
JOINERS = {ZWNJ, ZWJ}

WORD_BOUNDARY = "|"
PAUSE_LONG = "."
PAUSE_SHORT = ","
UNK = "<unk>"

# --- Tables ------------------------------------------------------------------------------
# Independent vowels -> list of phones.
VOWELS: dict[str, tuple[str, ...]] = {
    "ಅ": ("a",), "ಆ": ("aː",), "ಇ": ("i",), "ಈ": ("iː",), "ಉ": ("u",), "ಊ": ("uː",),
    "ಋ": ("r", "u"), "ೠ": ("r", "uː"), "ಌ": ("l", "u"), "ೡ": ("l", "uː"),
    "ಎ": ("e",), "ಏ": ("eː",), "ಐ": ("ai",), "ಒ": ("o",), "ಓ": ("oː",), "ಔ": ("au",),
}

# Dependent vowel signs -> list of phones.
VOWEL_SIGNS: dict[str, tuple[str, ...]] = {
    "ಾ": ("aː",), "ಿ": ("i",), "ೀ": ("iː",), "ು": ("u",), "ೂ": ("uː",),
    "ೃ": ("r", "u"), "ೄ": ("r", "uː"), "ೢ": ("l", "u"), "ೣ": ("l", "uː"),
    "ೆ": ("e",), "ೇ": ("eː",), "ೈ": ("ai",), "ೊ": ("o",), "ೋ": ("oː",), "ೌ": ("au",),
}

# Consonant letters -> phone.
CONSONANTS: dict[str, str] = {
    "ಕ": "k", "ಖ": "kʰ", "ಗ": "g", "ಘ": "gʰ", "ಙ": "ŋ",
    "ಚ": "c", "ಛ": "cʰ", "ಜ": "ɟ", "ಝ": "ɟʰ", "ಞ": "ɲ",
    "ಟ": "ʈ", "ಠ": "ʈʰ", "ಡ": "ɖ", "ಢ": "ɖʰ", "ಣ": "ɳ",
    "ತ": "t", "ಥ": "tʰ", "ದ": "d", "ಧ": "dʰ", "ನ": "n",
    "ಪ": "p", "ಫ": "pʰ", "ಬ": "b", "ಭ": "bʰ", "ಮ": "m",
    "ಯ": "j", "ರ": "r", "ಱ": "r", "ಲ": "l", "ಳ": "ɭ", "ೞ": "ɻ", "ವ": "ʋ",
    "ಶ": "ʃ", "ಷ": "ʂ", "ಸ": "s", "ಹ": "h",
}

# Consonant + nukta -> phone (only the two forms that occur in modern Kannada loanwords).
NUKTA_FORMS: dict[str, str] = {"ಜ": "z", "ಫ": "f"}

# Anusvara assimilation classes.
_NASAL_FOR_CLASS = {
    frozenset({"k", "kʰ", "g", "gʰ", "ŋ"}): "ŋ",
    frozenset({"c", "cʰ", "ɟ", "ɟʰ", "ɲ", "z"}): "ɲ",
    frozenset({"ʈ", "ʈʰ", "ɖ", "ɖʰ", "ɳ"}): "ɳ",
    frozenset({"t", "tʰ", "d", "dʰ", "n"}): "n",
    frozenset({"p", "pʰ", "b", "bʰ", "m", "f"}): "m",
}
NASAL_BY_CONSONANT: dict[str, str] = {c: n for cls, n in _NASAL_FOR_CLASS.items() for c in cls}
DEFAULT_NASAL = "m"

_LENGTHEN = {"e": "eː", "i": "iː", "o": "oː", "a": "aː", "u": "uː"}

_LONG_PAUSE_CHARS = set(".?!।॥…")
_SHORT_PAUSE_CHARS = set(",;:")
_TOKEN_RE = re.compile(r"\s+")


class KannadaG2P:
    """Convert Kannada text (ideally already normalised) to a list of phone tokens."""

    def __init__(self) -> None:
        self._unknown: dict[str, int] = {}

    # ------------------------------------------------------------------ public API
    def word_to_phones(self, word: str) -> list[str]:
        word = unicodedata.normalize("NFC", word)
        out: list[str] = []
        n = len(word)
        i = 0
        in_unknown_run = False
        while i < n:
            ch = word[i]
            if ch in VOWELS:
                out.extend(VOWELS[ch]); i += 1; in_unknown_run = False
                continue
            if ch in CONSONANTS:
                phone = CONSONANTS[ch]
                j = i + 1
                if j < n and word[j] == NUKTA:
                    phone = NUKTA_FORMS.get(ch, phone); j += 1
                if j < n and word[j] == VIRAMA:
                    out.append(phone); j += 1
                    while j < n and word[j] in JOINERS:
                        j += 1
                elif j < n and word[j] in VOWEL_SIGNS:
                    vowel = list(VOWEL_SIGNS[word[j]]); j += 1
                    vowel, j = self._apply_length_marks(vowel, word, j)
                    out.append(phone); out.extend(vowel)
                else:
                    out.append(phone); out.append("a")
                i = j; in_unknown_run = False
                continue
            if ch in (ANUSVARA, CANDRABINDU, SPACING_CANDRABINDU):
                out.append(self._homorganic_nasal(word, i + 1)); i += 1; in_unknown_run = False
                continue
            if ch == VISARGA:
                out.append("h"); i += 1; in_unknown_run = False
                continue
            if ch in VOWEL_SIGNS:  # stray sign (e.g. after an independent vowel); be lenient
                vowel = list(VOWEL_SIGNS[ch]); j = i + 1
                vowel, j = self._apply_length_marks(vowel, word, j)
                out.extend(vowel); i = j; in_unknown_run = False
                continue
            if ch in (LENGTH_MARK, AI_LENGTH_MARK) and out:
                out[-1] = "ai" if ch == AI_LENGTH_MARK else _LENGTHEN.get(out[-1], out[-1])
                i += 1
                continue
            if ch in JOINERS or ch in (NUKTA, AVAGRAHA, VIRAMA) or unicodedata.category(ch).startswith("M"):
                i += 1
                continue
            if ch in _LONG_PAUSE_CHARS:
                out.append(PAUSE_LONG); i += 1; in_unknown_run = False
                continue
            if ch in _SHORT_PAUSE_CHARS:
                out.append(PAUSE_SHORT); i += 1; in_unknown_run = False
                continue
            if unicodedata.category(ch).startswith("P") or unicodedata.category(ch).startswith("S"):
                i += 1  # other punctuation/symbols carry no phones
                continue
            # Unknown (Latin letters, digits that escaped the normalizer, ...)
            self._unknown[ch] = self._unknown.get(ch, 0) + 1
            if not in_unknown_run:
                out.append(UNK)
                in_unknown_run = True
            i += 1
        return out

    def text_to_phones(self, text: str) -> list[str]:
        """Phones for a whole (normalised) sentence, words separated by ``|``."""
        phones: list[str] = []
        for word in _TOKEN_RE.split(text.strip()):
            if not word:
                continue
            wp = self.word_to_phones(word)
            if not wp:
                continue
            if phones and phones[-1] not in (PAUSE_LONG, PAUSE_SHORT, WORD_BOUNDARY) and wp[0] not in (PAUSE_LONG, PAUSE_SHORT):
                phones.append(WORD_BOUNDARY)
            phones.extend(wp)
        return phones

    def to_string(self, text: str) -> str:
        return " ".join(self.text_to_phones(text))

    def ipa(self, text: str) -> str:
        """Human-readable IPA-ish rendering for tables and the paper."""
        return " ".join("".join(w) for w in self._split_words(self.text_to_phones(text)))

    def unknown_characters(self) -> dict[str, int]:
        """Characters seen so far that produced ``<unk>``, with counts."""
        return dict(sorted(self._unknown.items(), key=lambda kv: -kv[1]))

    def reset_unknown(self) -> None:
        self._unknown.clear()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _apply_length_marks(vowel: list[str], word: str, j: int) -> tuple[list[str], int]:
        n = len(word)
        if j < n and word[j] == LENGTH_MARK:
            vowel[-1] = _LENGTHEN.get(vowel[-1], vowel[-1]); j += 1
        elif j < n and word[j] == AI_LENGTH_MARK:
            vowel[-1] = "ai"; j += 1
        return vowel, j

    @staticmethod
    def _homorganic_nasal(word: str, j: int) -> str:
        n = len(word)
        while j < n and word[j] in JOINERS:
            j += 1
        if j < n:
            nxt = word[j]
            if nxt in CONSONANTS:
                phone = CONSONANTS[nxt]
                if j + 1 < n and word[j + 1] == NUKTA:
                    phone = NUKTA_FORMS.get(nxt, phone)
                return NASAL_BY_CONSONANT.get(phone, DEFAULT_NASAL)
        return DEFAULT_NASAL

    @staticmethod
    def _split_words(phones: Iterable[str]) -> list[list[str]]:
        words: list[list[str]] = [[]]
        for p in phones:
            if p == WORD_BOUNDARY:
                words.append([])
            else:
                words[-1].append(p)
        return [w for w in words if w]


def all_emittable_phones() -> list[str]:
    """Every phone token the rules above can emit (used to build the tokenizer inventory)."""
    phones: set[str] = set()
    for v in VOWELS.values():
        phones.update(v)
    for v in VOWEL_SIGNS.values():
        phones.update(v)
    phones.update(CONSONANTS.values())
    phones.update(NUKTA_FORMS.values())
    phones.update(NASAL_BY_CONSONANT.values())
    phones.update(_LENGTHEN.values())
    phones.update({DEFAULT_NASAL, "h", "a"})
    return sorted(phones)
