"""Framework-independent counts and source offsets; no implicit downloads."""

import hashlib
from pathlib import Path
from typing import Protocol

from tokenizers import Tokenizer

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    "sentence_bert_config.json": "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf",
    "config.json": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
}


class OffsetTokenizer(Protocol):
    max_input_tokens: int
    special_tokens: int

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Ordered content-token offsets in source characters; spans may overlap."""
        ...

    def count(self, text: str) -> int:
        """Actual input length including special tokens, without truncation."""
        ...


class LocalTokenizer:
    """Adapter for a local HF tokenizer; owns a clone to disable truncation/padding."""

    def __init__(self, backend: Tokenizer, *, max_input_tokens: int):
        if type(max_input_tokens) is not int or max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be a positive integer")
        self.backend = Tokenizer.from_str(backend.to_str())
        self.backend.no_truncation()
        self.backend.no_padding()
        self.max_input_tokens = max_input_tokens
        self.special_tokens = self.backend.num_special_tokens_to_add(False)

    @classmethod
    def bge(cls, directory: Path) -> "LocalTokenizer":
        """Verify the pinned BGE tokenizer/configs and use its 512-token limit."""
        for filename, digest in BGE_FILES.items():
            if (
                hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"BGE artifact fingerprint mismatch: {filename}")
        return cls(
            Tokenizer.from_file(str(directory / "tokenizer.json")), max_input_tokens=512
        )

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return self.backend.encode(text, add_special_tokens=False).offsets

    def count(self, text: str) -> int:
        return len(self.backend.encode(text, add_special_tokens=True).ids)
