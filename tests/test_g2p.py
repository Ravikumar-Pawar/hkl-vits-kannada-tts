"""P1.3x: G2P unit tests. Each case documents the expected phone sequence."""
import pytest

from kannada_frontend import KannadaG2P, PhonemeTokenizer, build_phoneme_inventory
from kannada_frontend.g2p import CONSONANTS, VOWELS, VOWEL_SIGNS, all_emittable_phones

g2p = KannadaG2P()


def phones(word: str) -> str:
    return " ".join(g2p.word_to_phones(word))


WORD_CASES = [
    # basic CV, long vowel, bare consonant
    ("ಕ", "k a"),
    ("ಕಾ", "k aː"),
    ("ಕ್", "k"),
    # gemination via the general virama rule (old code special-cased it and lost the vowel sign)
    ("ಕ್ಕ", "k k a"),
    ("ಎಡಕ್ಕೆ", "e ɖ a k k e"),
    ("ಹತ್ತು", "h a t t u"),
    ("ಕನ್ನಡ", "k a n n a ɖ a"),
    # conjuncts without a whole-word table
    ("ನಮಸ್ಕಾರ", "n a m a s k aː r a"),
    ("ಶ್ರೀ", "ʃ r iː"),
    ("ಕ್ಷ", "k ʂ a"),
    ("ಜ್ಞಾನ", "ɟ ɲ aː n a"),
    ("ಪ್ರಜಾಪ್ರಭುತ್ವ", "p r a ɟ aː p r a bʰ u t ʋ a"),
    ("ರಾಷ್ಟ್ರ", "r aː ʂ ʈ r a"),
    # vowels that the old notebook table lacked
    ("ಎರಡು", "e r a ɖ u"),
    ("ಏಳು", "eː ɭ u"),
    ("ಐದು", "ai d u"),
    ("ಒಂದು", "o n d u"),
    ("ಓದು", "oː d u"),
    ("ಔಷಧ", "au ʂ a dʰ a"),
    ("ಋಷಿ", "r u ʂ i"),
    # consonants that were missing
    ("ಳ", "ɭ a"),
    ("ಞ", "ɲ a"),
    ("ಙ", "ŋ a"),
    ("ಛತ್ರಿ", "cʰ a t r i"),
    ("ಝರಿ", "ɟʰ a r i"),
    ("ಢಾಕಾ", "ɖʰ aː k aː"),
    # vowel signs that were missing
    ("ಕೈ", "k ai"),
    ("ಕೌ", "k au"),
    ("ಕೃಷ್ಣ", "k r u ʂ ɳ a"),
    ("ಹೃದಯ", "h r u d a j a"),
    ("ಕೊ", "k o"),
    ("ಕೋ", "k oː"),
    ("ಕೆ", "k e"),
    ("ಕೇ", "k eː"),
    # anusvara -> homorganic nasal
    ("ಸಂಖ್ಯೆ", "s a ŋ kʰ j e"),
    ("ಅಂತರ", "a n t a r a"),
    ("ಕಂಪನಿ", "k a m p a n i"),
    ("ಸಂಜೆ", "s a ɲ ɟ e"),
    ("ಅಂಡ", "a ɳ ɖ a"),
    ("ಬೆಂಗಳೂರು", "b e ŋ g a ɭ uː r u"),
    ("ಹಂ", "h a m"),
    ("ಸಂಸ್ಕೃತ", "s a m s k r u t a"),
    # visarga, nukta
    ("ದುಃಖ", "d u h kʰ a"),
    ("ಜ಼ಮೀನು", "z a m iː n u"),
    ("ಫ಼ೋನ್", "f oː n"),
    # ZWNJ inside a cluster (occurs in OpenSLR text) must not break anything
    ("ಹರ್ಡ್ಲ‌ಲ್ಸ್", "h a r ɖ l a l s"),
    # decomposed vowel signs (ೆ + ೕ = ೇ ; ೆ + ೖ = ೈ ; ಿ + ೕ = ೀ)
    ("ಕೇ", "k eː"),
    ("ಕೈ", "k ai"),
    ("ಕೀ", "k iː"),
    # rare letters
    ("ಱ", "r a"),
    ("ೞ", "ɻ a"),
]


@pytest.mark.parametrize("word,expected", WORD_CASES)
def test_word(word, expected):
    assert phones(word) == expected


def test_sentence_boundaries_and_punctuation():
    assert g2p.to_string("ಎರಡು ಮೂರು") == "e r a ɖ u | m uː r u"
    assert g2p.to_string("ಹೌದು.") == "h au d u ."
    assert g2p.to_string("ಹೌದು, ಇಲ್ಲ?") == "h au d u , i l l a ."
    assert g2p.to_string("  ") == ""


def test_unknown_characters_are_single_unk_per_run():
    g = KannadaG2P()
    assert g.word_to_phones("abc") == ["<unk>"]
    assert g.word_to_phones("ಕabcಕ") == ["k", "a", "<unk>", "k", "a"]
    assert g.unknown_characters() == {"a": 2, "b": 2, "c": 2}


def test_tables_cover_the_full_kannada_block():
    assert len(VOWELS) == 16
    assert len(CONSONANTS) == 36  # 34 standard + ಱ + ೞ
    assert len(VOWEL_SIGNS) == 15
    # every consonant letter in U+0C95..U+0CB9 is mapped
    for cp in range(0x0C95, 0x0CB9 + 1):
        ch = chr(cp)
        if ch.isalpha():
            assert ch in CONSONANTS, f"{ch} U+{cp:04X} missing"


def test_inventory_is_generated_and_closed():
    inv = build_phoneme_inventory()
    assert inv[0] == "<pad>" and "<unk>" in inv and "|" in inv
    assert len(inv) == len(set(inv))
    tok = PhonemeTokenizer()
    for word, _ in WORD_CASES:
        ids = tok.encode(g2p.word_to_phones(word))
        assert tok.unk_id not in ids, word
    assert set(all_emittable_phones()) <= set(inv)
    # round trip
    ph = g2p.text_to_phones("ನಮಸ್ಕಾರ, ಕನ್ನಡ.")
    assert tok.decode(tok.encode(ph)) == ph


def test_ipa_rendering():
    assert g2p.ipa("ಕನ್ನಡ ನಾಡು") == "kannaɖa naːɖu"
