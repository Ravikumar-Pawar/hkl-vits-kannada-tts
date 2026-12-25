"""
HKL-VITS Hybrid Kannada TTS

Kannada Grapheme-To-Phoneme: thin compatibility wrapper around ``kannada_frontend.KannadaG2P``.

Output units are IPA-like phones (``k aː``), not syllables; see src/kannada_frontend/g2p.py.
"""
from typing import List

from kannada_frontend import KannadaG2P


class HKLKannadaG2P:
    def __init__(self, config=None):
        self.config = config
        self._impl = KannadaG2P()

    def convert_word(self, word: str) -> str:
        return " ".join(self._impl.word_to_phones(word))

    def convert_sentence(self, text: str) -> List[str]:
        return [self.convert_word(w) for w in text.split()]

    def to_phones(self, text: str) -> List[str]:
        return self._impl.text_to_phones(text)

    def to_phoneme_string(self, text: str) -> str:
        return self._impl.to_string(text)

    def ipa(self, text: str) -> str:
        return self._impl.ipa(text)
