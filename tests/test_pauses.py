"""Pauses at punctuation marks (web app)."""
import numpy as np
import pytest

from research.hkl import pauses

SR = 16000


def tone(seconds: float) -> np.ndarray:
    return (0.5 * np.sin(2 * np.pi * 200 * np.arange(int(seconds * SR)) / SR)).astype(np.float32)


def longest_silence(wav: np.ndarray) -> float:
    best = run = 0
    for q in pauses.quiet_samples(wav, SR):
        run = run + 1 if q else 0
        best = max(best, run)
    return best / SR


def test_sentences_end_at_full_stop_question_and_exclamation_mark():
    assert pauses.split_sentences("ನೀವು ಹೇಗಿದ್ದೀರಿ? ಹೌದು, ಸರಿ! ಮನೆ.") == ["ನೀವು ಹೇಗಿದ್ದೀರಿ?", "ಹೌದು, ಸರಿ!", "ಮನೆ."]
    assert pauses.split_sentences("ಮನೆ,ಶಾಲೆ.") == ["ಮನೆ, ಶಾಲೆ."]
    assert pauses.split_sentences("ಮನೆ") == ["ಮನೆ"] and pauses.split_sentences(". ?") == []


@pytest.mark.parametrize("own_silence", [0.0, 0.2, 1.0])
def test_pause_between_sentences_does_not_depend_on_the_model(own_silence):
    end = np.zeros(int(own_silence * SR), dtype=np.float32)
    wav = pauses.join_sentences([np.concatenate([tone(0.5), end]), np.concatenate([end, tone(0.5)])], SR)
    assert longest_silence(wav) == pytest.approx(pauses.SENTENCE_PAUSE_S, abs=0.08)


def test_colon_is_kept_apart_from_comma_but_times_are_not_split():
    from kannada_frontend import KannadaNormalizer
    marked = KannadaNormalizer(keep_punctuation=".,?!:;")
    for text in ["ಮೊತ್ತ: ೮,೫೦೦ ರೂಪಾಯಿಗಳು.", "ಮೊತ್ತ:೮,೫೦೦ ರೂಪಾಯಿಗಳು.", "ಊರು: ಮೈಸೂರು; ವಯಸ್ಸು: 25"]:
        assert marked.normalize(text).replace(":", ",").replace(";", ",") == KannadaNormalizer().normalize(text)
    assert pauses.split_sentences(marked.normalize("ಮೊತ್ತ:೮,೫೦೦ ರೂಪಾಯಿಗಳು."))[0].startswith("ಮೊತ್ತ: ಎಂಟು")
    assert ":" not in marked.normalize("ಸಮಯ 10:30 ಕ್ಕೆ")
    for text in ["ಮೊತ್ತ:", ": ಮೊತ್ತ", "ಮೊತ್ತ:, ಹಣ", "ಮೊತ್ತ:."]:
        plain = KannadaNormalizer().normalize(text)
        assert pauses.as_commas(pauses.keep_colons(marked.normalize(text), plain)) == plain
    assert pauses.keep_colons("ಅ: ಆ", "ಅ, ಆ") == "ಅ: ಆ" and pauses.keep_colons("ಅ: ಆ", "ಇ, ಆ") == "ಇ, ಆ"
    gap = pauses.mark_gaps("ಅ: ಆ", set("ಅಆ "), np.full(7, 10), 256)
    assert [g[2] for g in gap] == [pauses.COLON_PAUSE_S]


def test_comma_gap_is_found_and_widened_only_when_too_short():
    # "ಅ, ಆ ಇ": 5 kept characters -> 11 tokens; the comma is dropped, its space is character 1
    frames = np.full(11, 10)
    gaps = pauses.mark_gaps("ಅ, ಆ ಇ", set("ಅಆಇ "), frames, 256)
    assert gaps == [(2 * 10 * 256, 5 * 10 * 256, pauses.COMMA_PAUSE_S)]
    wav = tone(110 * 256 / SR)
    wide = pauses.widen_gaps(wav, SR, gaps)
    assert longest_silence(wide) == pytest.approx(pauses.COMMA_PAUSE_S, abs=0.03) and len(wide) > len(wav)
    wav[gaps[0][0]:gaps[0][1]] = 0                 # 480 ms of silence already
    assert np.array_equal(pauses.widen_gaps(wav, SR, gaps), wav)
