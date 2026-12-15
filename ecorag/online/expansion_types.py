
"""Configuration and result contracts for adaptive evidence recovery."""

from dataclasses import dataclass, field
from enum import Enum

from ecorag.online.coverage_types import CoverageResult
from ecorag.online.retrieval_types import RetrievedPassage


class StopReason(str, Enum):

    ALL_SUPPORTED = "all_supported"

    NO_CANDIDATES = "no_candidates"

    NO_PROGRESS = "no_progress"

    MAX_ROUNDS = "max_rounds"

    NODE_BUDGET = "node_budget"

    PASSAGE_BUDGET = "passage_budget"

    CONTEXT_BUDGET = "context_budget"


@dataclass(frozen=True)
class ExpansionConfig:

    max_rounds: int = 2

    branches_per_requirement: int = 2

    children_per_node: int = 2

    max_node_evaluations: int = 50

    max_new_passages: int = 10

    max_context_chars: int = 6000

    min_branch_score: float = 0.0

    def __post_init__(self) -> None:

        for name in (
            "max_rounds",
            "branches_per_requirement",
            "children_per_node",
            "max_node_evaluations",
            "max_new_passages",
            "max_context_chars",
        ):

            value = getattr(self, name)

            if type(value) is not int or value < 1:

                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if not -1.0 <= self.min_branch_score <= 1.0:

            raise ValueError(
                "min_branch_score must be between -1 and 1."
            )


@dataclass(frozen=True)
class RankedBranch:

    node_id: str

    score: float


@dataclass
class ExpansionRound:

    round_number: int

    targeted_requirement_ids: list[str] = field(
        default_factory=list
    )

    ranked_branches: dict[str, list[RankedBranch]] = field(
        default_factory=dict
    )

    explored_branch_ids: list[str] = field(
        default_factory=list
    )

    new_passage_ids: list[str] = field(
        default_factory=list
    )

    coverage_before: float = 0.0

    coverage_after: float = 0.0

    similarity_evaluations: int = 0

    focused_queries: dict[str, str] = field(default_factory=dict)


@dataclass
class ExpansionResult:

    document_id: str

    question: str

    initial_coverage: CoverageResult

    final_coverage: CoverageResult

    passages: list[RetrievedPassage]

    stop_reason: StopReason

    initial_passage_ids: tuple[str, ...]

    recovered_passage_ids: list[str] = field(
        default_factory=list
    )

    rounds: list[ExpansionRound] = field(
        default_factory=list
    )

    similarity_evaluations: int = 0

    embedding_calls: int = 0

    coverage_llm_calls: int = 0

    @property
    def coverage_gain(self) -> float:

        return (
            self.final_coverage.estimated_coverage
            - self.initial_coverage.estimated_coverage
        )

    @property
    def expansion_performed(self) -> bool:

        return bool(self.rounds)
