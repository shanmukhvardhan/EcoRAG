
"""Minimal language model interface for online reasoning."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class TextGenerator(Protocol):
    """Generate a textual response from a supplied prompt."""

    def generate(self, prompt: str) -> str:
        ...
