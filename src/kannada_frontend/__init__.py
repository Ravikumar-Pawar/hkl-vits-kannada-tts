"""Kannada text front-end for HKL-VITS: normalizer, grapheme-to-phoneme, phoneme tokenizer.

This package has no dependency on the FastAPI app or on torch, so the training script,
the evaluation code and the web app all import exactly the same code.

    >>> from kannada_frontend import KannadaNormalizer, KannadaG2P, PhonemeTokenizer
    >>> norm = KannadaNormalizer(); g2p = KannadaG2P(); tok = PhonemeTokenizer()
    >>> text = norm.normalize("ಈ ಪುಸ್ತಕದ ಬೆಲೆ ₹250.")
    >>> ids = tok.encode(g2p.text_to_phones(text))

``FRONTEND_VERSION`` is stored in every training config and checkpoint so results can be
traced to the exact front-end rules that produced them.
"""
from .g2p import KannadaG2P
from .normalizer import KannadaNormalizer
from .phonemes import PhonemeTokenizer, build_phoneme_inventory

FRONTEND_VERSION = "2.0.3"

__all__ = ["KannadaNormalizer", "KannadaG2P", "PhonemeTokenizer", "build_phoneme_inventory", "FRONTEND_VERSION"]
