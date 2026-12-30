"""Pauses at punctuation marks for connected text (web app).

The MMS letter list has no ``. , ? !``, so the model alone does not pause at every mark. Here each sentence is
spoken on its own and joined with a fixed pause, and ``, : ;`` get at least a shorter pause inside their sentence.
The evaluation does not use this: it scores exactly what the models produce.
"""
from __future__ import annotations

import re

import numpy as np

SENTENCE_PAUSE_S = 0.50
COLON_PAUSE_S = 0.45          # also ";"
COMMA_PAUSE_S = 0.30
GAP_PAUSES = {",": COMMA_PAUSE_S, ":": COLON_PAUSE_S, ";": COLON_PAUSE_S}
_FADE_S = 0.008
_SENTENCE_RE = re.compile(r"[^.?!]+[.?!]*")


def as_commas(text: str) -> str:
    return text.replace(":", ",").replace(";", ",")


def keep_colons(marked: str, normalized: str) -> str:
    """``normalized`` with the ``:`` and ``;`` of ``marked`` in place of their commas.

    ``marked`` comes from a normaliser that keeps these two marks. The reading never changes: if the texts differ in
    anything else, ``normalized`` is returned.
    """
    marked = re.sub(r"([,:;])(?:\s*[,:;])+", r"\1", marked)       # ":," -> ":"
    marked = re.sub(r"\s*[,:;]\s*(?=[.?!])", "", marked).strip(" ,:;")
    return marked if as_commas(marked) == normalized else normalized


def split_sentences(normalized: str) -> list[str]:
    """'ಅ? ಆ, ಇ.' -> ['ಅ?', 'ಆ, ಇ.']. Expects KannadaNormalizer output, where a dot always ends a sentence.

    A comma, colon or semicolon typed without a space gets one, otherwise the words around it would be read as one word.
    """
    normalized = re.sub(r"([,:;])(?=[^\s,:;])", r"\1 ", normalized)
    return [s.strip() for s in _SENTENCE_RE.findall(normalized) if s.strip(" .,:;?!")]


def quiet_samples(wav: np.ndarray, sr: int, level: float = 0.03) -> np.ndarray:
    """True where the loudness (10 ms average) is below ``level`` x the loudest part."""
    n = sr // 100
    energy = np.convolve(np.asarray(wav, dtype=np.float64) ** 2, np.ones(n) / n, "same")
    return np.sqrt(np.maximum(energy, 0)) < level * np.sqrt(max(energy.max(initial=0), 1e-12))


def _faded(wav: np.ndarray, sr: int, start: bool, end: bool) -> np.ndarray:
    out = wav.copy()
    n = min(int(_FADE_S * sr), len(out) // 2)
    if n:
        ramp = np.linspace(0, 1, n, dtype=out.dtype)
        if start:
            out[:n] *= ramp
        if end:
            out[-n:] *= ramp[::-1]
    return out


def join_sentences(wavs: list[np.ndarray], sr: int, pause_s: float = SENTENCE_PAUSE_S) -> np.ndarray:
    """The sentences with ``pause_s`` of silence between them, whatever silence they had at their ends."""
    parts = []
    for i, wav in enumerate(wavs):
        loud = np.flatnonzero(~quiet_samples(wav, sr))
        margin = int(0.03 * sr)       # soft beginnings and endings of words
        first = max(0, loud[0] - margin) if i > 0 and len(loud) else 0
        last = min(len(wav), loud[-1] + 1 + margin) if i < len(wavs) - 1 and len(loud) else len(wav)
        if i > 0:
            parts.append(np.zeros(int(pause_s * sr), dtype=wav.dtype))
        parts.append(_faded(wav[first:last], sr, start=i > 0, end=i < len(wavs) - 1))
    return np.concatenate(parts)


def mark_gaps(text: str, vocab, frames_per_token: np.ndarray, hop: int) -> list[tuple[int, int, float]]:
    """(first sample, last sample, pause in seconds) of the word gap after every ``, : ;``.

    The tokenizer drops characters outside ``vocab`` and puts a blank around each kept one: token 2k+1 is character k.
    """
    kept = [i for i, ch in enumerate(text) if ch in vocab]
    if len(frames_per_token) != 2 * len(kept) + 1:
        return []
    edges = np.concatenate([[0], np.cumsum(frames_per_token)]).astype(int) * hop
    return [(int(edges[2 * k]), int(edges[2 * k + 3]), GAP_PAUSES[text[i - 1]]) for k, i in enumerate(kept)
            if text[i] == " " and i > 0 and text[i - 1] in GAP_PAUSES]


def widen_gaps(wav: np.ndarray, sr: int, gaps: list[tuple[int, int, float]]) -> np.ndarray:
    """Add silence at the quietest point of every gap, so that each has at least its pause."""
    quiet = quiet_samples(wav, sr)
    n = sr // 100
    energy = np.convolve(np.asarray(wav, dtype=np.float64) ** 2, np.ones(n) / n, "same")
    parts, start = [], 0
    for a, b, pause_s in gaps:
        a, b = max(a, start), min(b, len(wav))
        if b <= a:
            continue
        cut = a + int(np.argmin(energy[a:b]))
        left = right = cut
        while left > start and quiet[left - 1]:
            left -= 1
        while right < len(wav) and quiet[right]:
            right += 1
        missing = int(pause_s * sr) - (right - left)
        if missing <= 0:
            continue
        cut = (left + right) // 2
        parts += [_faded(wav[start:cut], sr, start=start > 0, end=True), np.zeros(missing, dtype=wav.dtype)]
        start = cut
    return np.concatenate(parts + [_faded(wav[start:], sr, start=start > 0, end=False)])
