"""Injected generation boundary; no implicit providers, network, or parsing."""

from dataclasses import dataclass
from typing import Protocol


class LLM(Protocol):
    def generate(self, *, system: str, user: str) -> str:
        """Return raw response text; callers validate it before use."""
        ...


@dataclass(frozen=True, slots=True)
class FakeLLM:
    """Return one configured response for every call, without mutable call state."""

    response: str

    def __post_init__(self) -> None:
        if type(self.response) is not str:
            raise TypeError("fake response must be a string")

    def generate(self, *, system: str, user: str) -> str:
        if type(system) is not str or type(user) is not str:
            raise TypeError("prompts must be strings")
        return self.response
