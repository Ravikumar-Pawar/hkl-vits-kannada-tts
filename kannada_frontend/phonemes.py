"""Phoneme inventory and tokenizer, generated from the G2P tables (never hand-maintained)."""
from __future__ import annotations

import json
from pathlib import Path

from .g2p import PAUSE_LONG, PAUSE_SHORT, UNK, WORD_BOUNDARY, all_emittable_phones

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS, WORD_BOUNDARY, PAUSE_LONG, PAUSE_SHORT]


def build_phoneme_inventory() -> list[str]:
    """``[<pad>, <unk>, <bos>, <eos>, |, ., ,] + sorted phones``. Index 0 is always padding."""
    return SPECIALS + [p for p in all_emittable_phones() if p not in SPECIALS]


class PhonemeTokenizer:
    """Maps phone tokens from :class:`KannadaG2P` to integer ids and back."""

    def __init__(self, inventory: list[str] | None = None, add_bos_eos: bool = False) -> None:
        self.inventory = list(inventory) if inventory is not None else build_phoneme_inventory()
        if self.inventory[0] != PAD or UNK not in self.inventory:
            raise ValueError("inventory must start with <pad> and contain <unk>")
        self.token_to_id = {t: i for i, t in enumerate(self.inventory)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self.pad_id = self.token_to_id[PAD]
        self.unk_id = self.token_to_id[UNK]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.add_bos_eos = add_bos_eos

    @property
    def vocab_size(self) -> int:
        return len(self.inventory)

    def encode(self, phones: list[str] | str) -> list[int]:
        if isinstance(phones, str):
            phones = phones.split()
        ids = [self.token_to_id.get(p, self.unk_id) for p in phones]
        if self.add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token.get(int(i), UNK) for i in ids]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"inventory": self.inventory, "add_bos_eos": self.add_bos_eos},
                                         ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PhonemeTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["inventory"], d.get("add_bos_eos", False))
