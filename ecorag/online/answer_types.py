
"""Contracts for grounded answer generation."""

from dataclasses import dataclass
from enum import Enum

from ecorag.core.schemas import SourceSpan


class AnswerStatus(str, Enum):

    COMPLETE = "complete"

    PARTIAL = "partial"

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    GENERATION_FAILED = "generation_failed"


@dataclass(frozen=True)
class Citation:

    passage_id: str

    node_id: str

    section_path: tuple[str, ...]

    source_spans: tuple[SourceSpan, ...]


@dataclass(frozen=True)
class AnswerClaim:

    requirement_id: str

    text: str

    passage_ids: tuple[str, ...]


@dataclass(frozen=True)
class AnswerConfig:

    max_attempts: int = 2

    def __post_init__(self) -> None:

        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
        ):
            raise ValueError(
                "max_attempts must be a positive integer."
            )


@dataclass(frozen=True)
class AnswerResult:

    question: str

    answer: str

    status: AnswerStatus

    claims: tuple[AnswerClaim, ...]

    citations: tuple[Citation, ...]

    unresolved_requirement_ids: tuple[str, ...]

    attempts: int

    used_fallback: bool = False

    error: str | None = None
