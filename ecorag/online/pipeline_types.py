
"""Result contracts for the complete EcoRAG online pipeline."""

from dataclasses import dataclass, field

from ecorag.online.requirement_types import (
    DecompositionResult,
)

from ecorag.online.retrieval_types import RetrievalResult

from ecorag.online.coverage_types import CoverageResult

from ecorag.online.expansion_types import ExpansionResult

from ecorag.online.context_types import ContextResult

from ecorag.online.answer_types import AnswerResult


@dataclass
class PipelineMetrics:

    total_seconds: float

    stage_seconds: dict[str, float] = field(
        default_factory=dict
    )

    initial_similarity_evaluations: int = 0

    expansion_similarity_evaluations: int = 0

    embedding_calls: int = 0

    llm_calls: int = 0

    initial_passage_count: int = 0

    recovered_passage_count: int = 0

    final_passage_count: int = 0

    expansion_rounds: int = 0

    initial_estimated_coverage: float = 0.0

    expanded_estimated_coverage: float = 0.0

    final_estimated_coverage: float = 0.0

    context_similarity_evaluations: int = 0

    context_embedding_calls: int = 0

    @property
    def total_similarity_evaluations(self) -> int:

        return (
            self.initial_similarity_evaluations
            + self.expansion_similarity_evaluations
            + self.context_similarity_evaluations
        )


@dataclass
class QAResult:

    document_id: str

    question: str

    decomposition: DecompositionResult

    initial_retrieval: RetrievalResult

    initial_coverage: CoverageResult

    expansion: ExpansionResult

    final_context: ContextResult

    final_coverage: CoverageResult

    answer: AnswerResult

    metrics: PipelineMetrics
