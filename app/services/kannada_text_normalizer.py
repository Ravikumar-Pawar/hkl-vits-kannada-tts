"""
HKL-VITS Hybrid Kannada TTS

Kannada Text Normalizer: thin compatibility wrapper around ``kannada_frontend.KannadaNormalizer``.

The real implementation lives in the dependency-free ``kannada_frontend`` package at the
repo root so that the app, the training script and the evaluation code share one normalizer
(PLAN.md §P1.3). The ``config`` argument is accepted for backward compatibility; only
``preserve_punctuation`` is honoured.
"""
from typing import List

from kannada_frontend import KannadaNormalizer

from app.config.logger import setup_logger

logger = setup_logger(name=__name__)


class KannadaTextNormalizer:
    def __init__(self, config=None):
        self.config = config
        keep = ".,?!" if config is None or getattr(config, "preserve_punctuation", True) else ""
        self._impl = KannadaNormalizer(keep_punctuation=keep)
        logger.info("KannadaTextNormalizer initialized (kannada_frontend)")

    def normalize(self, text: str) -> str:
        return self._impl.normalize(text)

    def normalize_verbose(self, text: str):
        return self._impl.normalize_verbose(text)

    def tokenize(self, text: str) -> List[str]:
        return self.normalize(text).split()
