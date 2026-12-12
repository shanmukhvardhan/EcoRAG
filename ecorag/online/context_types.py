
"""Configuration and results for final evidence selection."""

from dataclasses import dataclass

from ecorag.online.retrieval_types import RetrievedPassage


@dataclass(frozen=True)
class ContextConfig:
    """Provisional final-context limits."""

    max_passages: int = 8
    max_context_chars: int = 4000

    def __post_init__(self) -> None:

        for name in (
            "max_passages",
            "max_context_chars",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{name} must be a positive integer."
                )


@dataclass
class ContextResult:

    passages: list[RetrievedPassage]

    selected_passage_ids: tuple[str, ...]

    omitted_passage_ids: tuple[str, ...]

    context_chars: int

    evidence_text: str

    @property
    def passage_count(self) -> int:

        return len(self.passages)

    @property
    def was_truncated(self) -> bool:

        return bool(self.omitted_passage_ids)
