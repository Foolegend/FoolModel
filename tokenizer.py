"""Character-level tokenizer.

A character-level vocabulary keeps the example dependency-free and makes the
arithmetic reward easy to inspect.  Unknown characters map to "<unk>".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

UNK_TOKEN = "<unk>"


class CharTokenizer:
    def __init__(self, tokens: Iterable[str]):
        self.itos = list(dict.fromkeys(tokens))
        if UNK_TOKEN not in self.itos:
            self.itos.insert(0, UNK_TOKEN)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.unk_id = self.stoi[UNK_TOKEN]

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "CharTokenizer":
        chars = set()
        for text in texts:
            chars.update(text)
        return cls(sorted(chars))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(
            self.itos[i] if 0 <= i < len(self.itos) else UNK_TOKEN for i in ids
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"type": "char", "itos": self.itos}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["itos"])
