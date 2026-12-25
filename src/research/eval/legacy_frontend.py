"""The *old* front-end, copied verbatim (logic unchanged) from hkl_vits_kannada_tts_20261111.ipynb,
so frontend_eval.py can report old-vs-new accuracy on the same gold sets (PLAN §P1.7f).

Do not fix bugs here: this file is the baseline being measured.
"""
from __future__ import annotations

import re

from indic_numtowords import num2words


class LegacyNormalizer:
    symbol_map = {"₹": "ರೂಪಾಯಿ", "$": "ಡಾಲರ್", "€": "ಯೂರೋ", "£": "ಪೌಂಡ್", "%": "ಶೇಕಡಾ", "+": "ಪ್ಲಸ್",
                  "=": "ಸಮಾನ", "&": "ಮತ್ತು", "@": "ಅಟ್", "#": "ನಂಬರ್"}
    punctuation_map = {".": " ... ", ",": " , ", "?": " ... ", "!": " ... ", ":": " , ", ";": " , "}

    @staticmethod
    def normalize_whitespace(text):
        return re.sub(r"\s+", " ", text).strip()

    def replace_symbols(self, text):
        currency_symbols = {"₹", "$", "€", "£"}
        for symbol in currency_symbols:
            value = self.symbol_map.get(symbol)
            if value:
                pattern = rf"{re.escape(symbol)}\s*([0-9][0-9,]*)"
                text = re.sub(pattern, lambda match: f"{match.group(1)} {value}", text)
        for symbol, value in self.symbol_map.items():
            if symbol not in currency_symbols:
                text = text.replace(symbol, f" {value} ")
            elif symbol in text:
                text = text.replace(symbol, f" {value} ")
        return self.normalize_whitespace(text)

    @staticmethod
    def number_to_kannada(value):
        try:
            return num2words(value, lang="kn")
        except Exception:
            return str(value)

    def expand_number_token(self, token):
        match = re.fullmatch(r"([0-9][0-9,]*)(.*)", token)
        if not match:
            return token
        number_text, suffix = match.groups()
        number_text = number_text.replace(",", "")
        if not number_text.isdigit():
            return token
        expanded = self.number_to_kannada(int(number_text))
        if not suffix:
            return expanded
        if suffix[0] in ".,!?:;":
            return expanded + suffix
        return f"{expanded} {suffix}"

    def normalize(self, text):
        if not text:
            return ""
        text = self.normalize_whitespace(text)
        text = self.replace_symbols(text)
        text = " ".join(self.expand_number_token(t) for t in text.split())
        for p, r in self.punctuation_map.items():
            text = text.replace(p, r)
        return self.normalize_whitespace(text)


class LegacyG2P:
    vowels = {"ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ii", "ಉ": "u", "ಊ": "uu", "ಋ": "ru", "ಎ": "e", "ಏ": "ee", "ಐ": "ai",
              "ಒ": "o", "ಓ": "oo", "ಔ": "au"}
    consonants = {"ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "ng", "ಚ": "c", "ಛ": "ch", "ಜ": "j", "ಝ": "jh", "ಞ": "ny",
                  "ಟ": "ṭ", "ಠ": "ṭh", "ಡ": "ḍ", "ಢ": "ḍh", "ಣ": "ṇ", "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n",
                  "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m", "ಯ": "y", "ರ": "r", "ಲ": "l", "ವ": "v", "ಶ": "ś",
                  "ಷ": "ṣ", "ಸ": "s", "ಹ": "h", "ಳ": "ḷ", "ಱ": "ḻ"}
    vowel_marks = {"ಾ": "aa", "ಿ": "i", "ೀ": "ii", "ು": "u", "ೂ": "uu", "ೃ": "ru", "ೆ": "e", "ೇ": "ee", "ೈ": "ai",
                   "ೊ": "o", "ೋ": "oo", "ೌ": "au"}

    def convert_word(self, word: str) -> str:
        output = []
        index = 0
        while index < len(word):
            char = word[index]
            if char in self.vowels:
                output.append(self.vowels[char])
            elif char in self.consonants:
                root = self.consonants[char]
                nxt = index + 1
                if nxt < len(word) and word[nxt] == "್":
                    output.append(root); index = nxt
                elif nxt < len(word) and word[nxt] in self.vowel_marks:
                    output.append(root + self.vowel_marks[word[nxt]]); index = nxt
                else:
                    output.append(root + "a")
            elif char == "ಂ":
                output.append("m")
            elif char == "ಃ":
                output.append("h")
            index += 1
        return " ".join(output)


# --- map the legacy romanised syllable units onto the new phone set (for a fair PER comparison)
_ROOT_TO_PHONE = {"k": "k", "kh": "kʰ", "g": "g", "gh": "gʰ", "ng": "ŋ", "c": "c", "ch": "cʰ", "j": "ɟ", "jh": "ɟʰ",
                  "ny": "ɲ", "ṭ": "ʈ", "ṭh": "ʈʰ", "ḍ": "ɖ", "ḍh": "ɖʰ", "ṇ": "ɳ", "t": "t", "th": "tʰ", "d": "d",
                  "dh": "dʰ", "n": "n", "p": "p", "ph": "pʰ", "b": "b", "bh": "bʰ", "m": "m", "y": "j", "r": "r",
                  "l": "l", "v": "ʋ", "ś": "ʃ", "ṣ": "ʂ", "s": "s", "h": "h", "ḷ": "ɭ", "ḻ": "r"}
_VOWEL_TO_PHONE = {"a": ["a"], "aa": ["aː"], "i": ["i"], "ii": ["iː"], "u": ["u"], "uu": ["uː"], "ru": ["r", "u"],
                   "e": ["e"], "ee": ["eː"], "ai": ["ai"], "o": ["o"], "oo": ["oː"], "au": ["au"]}
_ROOTS = sorted(_ROOT_TO_PHONE, key=len, reverse=True)


def legacy_units_to_phones(units: str) -> list[str]:
    phones: list[str] = []
    for u in units.split():
        if u in _VOWEL_TO_PHONE:
            phones += _VOWEL_TO_PHONE[u]
            continue
        root = next((r for r in _ROOTS if u.startswith(r)), None)
        if root is None:
            phones.append("<unk>")
            continue
        phones.append(_ROOT_TO_PHONE[root])
        rest = u[len(root):]
        if rest:
            phones += _VOWEL_TO_PHONE.get(rest, ["<unk>"])
    return phones
