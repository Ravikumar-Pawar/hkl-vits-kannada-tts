"""
HKL-VITS Hybrid Kannada TTS

Kannada Phoneme Tokenizer: compatibility wrapper around ``kannada_frontend.PhonemeTokenizer``.

The inventory is generated from the G2P tables (never hand-maintained), so every phone the
G2P can emit has an id and nothing maps to ``<unk>`` for Kannada text.
"""
from kannada_frontend import PhonemeTokenizer


class KannadaPhonemeTokenizer(PhonemeTokenizer):
    @property
    def phonemes(self):
        return self.inventory

    @property
    def phoneme_to_id(self):
        return self.token_to_id

    @property
    def id_to_phoneme(self):
        return self.id_to_token

    def decode(self, ids):  # old API returned a string
        return " ".join(super().decode(ids))
