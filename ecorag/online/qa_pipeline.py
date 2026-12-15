"""End-to-end online question answering for EcoRAG."""

from time import perf_counter

from ecorag.core.interfaces import (
    DocumentIndex,
    EmbeddingModel,
)

from ecorag.online.llm_protocol import TextGenerator

from ecorag.online.requirement_types import (
    DecompositionConfig,
)

from ecorag.online.requirement_decomposer import (
    RequirementDecomposer,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.retrieval import HierarchicalRetriever

from ecorag.online.coverage_types import CoverageConfig

from ecorag.online.coverage_assessor import (
    EvidenceCoverageAssessor,
)

from ecorag.online.expansion_types import ExpansionConfig

from ecorag.online.adaptive_expander import (
    AdaptiveExpander,
)

from ecorag.online.context_types import ContextConfig

from ecorag.online.context_builder import ContextBuilder

from ecorag.online.answer_types import AnswerConfig

from ecorag.online.answer_generator import (
    GroundedAnswerGenerator,
)

from ecorag.online.independent_answer_generator import IndependentAnswerGenerator

from ecorag.online.gap_aware_retrieval import (
    OriginalQuestionDecomposer, GapAwareCoverageAssessor, ComplementaryContextBuilder,
)

from ecorag.online.pipeline_types import (
    PipelineMetrics,
    QAResult,
)


class EcoRAGPipeline:

    def __init__(
        self,
        index: DocumentIndex,
        embedding_model: EmbeddingModel,
        llm: TextGenerator,
        *,
        retrieval_config: RetrievalConfig | None = None,
        decomposition_config: DecompositionConfig | None = None,
        coverage_config: CoverageConfig | None = None,
        expansion_config: ExpansionConfig | None = None,
        context_config: ContextConfig | None = None,
        answer_config: AnswerConfig | None = None,
        independent_answer_generator: IndependentAnswerGenerator | None = None,
        retrieval_mode: str = "original",
    ) -> None:

        if retrieval_mode not in ("original", "gap-aware", "gap-complementary"):
            raise ValueError("Unknown retrieval mode.")
        self.retrieval_mode = retrieval_mode
        refined = retrieval_mode != "original"
        self.index = index

        self.decomposer = (OriginalQuestionDecomposer if refined else RequirementDecomposer)(
            llm,
            decomposition_config,
        )

        self.retriever = HierarchicalRetriever(
            index,
            embedding_model,
            retrieval_config,
        )

        self.assessor = (GapAwareCoverageAssessor if refined else EvidenceCoverageAssessor)(
            llm,
            coverage_config,
        )

        self.expander = AdaptiveExpander(
            index,
            embedding_model,
            self.assessor,
            expansion_config,
            gap_aware=refined,
        )

        self.context_builder = (ComplementaryContextBuilder(embedding_model, context_config)
                                if retrieval_mode == "gap-complementary" else ContextBuilder(context_config))

        self.answer_generator = independent_answer_generator or GroundedAnswerGenerator(
            llm,
            answer_config,
        )

    def run(
        self,
        document_id: str,
        question: str,
    ) -> QAResult:

        if (
            not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError(
                "Question cannot be empty."
            )

        question = question.strip()

        # Fail before making model calls if the
        # requested document does not exist.
        self.index.get_document(document_id)

        total_start = perf_counter()

        timings = {}

        def timed(name, operation, *args, **kwargs):

            start = perf_counter()

            result = operation(*args, **kwargs)

            timings[name] = perf_counter() - start

            return result

        decomposition = timed(
            "decomposition",
            self.decomposer.decompose,
            question,
        )

        initial_retrieval = timed(
            "initial_retrieval",
            self.retriever.retrieve,
            document_id,
            question,
        )

        initial_passages = [
            item.passage
            for item in initial_retrieval.passages
        ]

        initial_coverage = timed(
            "initial_coverage",
            self.assessor.assess,
            question,
            decomposition.requirements,
            initial_passages,
        )

        expansion = timed(
            "expansion",
            self.expander.expand,
            initial_retrieval,
            initial_coverage,
        )

        context_kwargs = {"recovered_passage_ids": expansion.recovered_passage_ids}
        if self.retrieval_mode == "gap-complementary":
            context_kwargs.update(
                question=question, query_embedding=initial_retrieval.query_embedding,
                additional_queries=tuple(query for round_info in expansion.rounds
                                         for query in round_info.focused_queries.values()),
            )
        final_context = timed(
            "context_selection",
            self.context_builder.build,
            expansion.passages,
            expansion.final_coverage,
            **context_kwargs,
        )

        final_passages = [
            item.passage
            for item in final_context.passages
        ]

        # Always assess the evidence actually supplied
        # to the final answer generator.
        final_coverage = timed(
            "final_coverage",
            self.assessor.assess,
            question,
            decomposition.requirements,
            final_passages,
        )

        answer = timed(
            "answer_generation",
            self.answer_generator.generate,
            question,
            final_context,
            final_coverage,
        )

        metrics = PipelineMetrics(
            total_seconds=(
                perf_counter() - total_start
            ),

            stage_seconds=timings,

            initial_similarity_evaluations=(
                initial_retrieval.similarity_evaluations
            ),

            expansion_similarity_evaluations=(
                expansion.similarity_evaluations
            ),

            embedding_calls=(
                1 + expansion.embedding_calls + getattr(final_context, "embedding_calls", 0)
            ),

            llm_calls=(
                decomposition.attempts
                + initial_coverage.attempts
                + expansion.coverage_llm_calls
                + final_coverage.attempts
                + answer.attempts
            ),

            context_similarity_evaluations=getattr(final_context, "similarity_evaluations", 0),
            context_embedding_calls=getattr(final_context, "embedding_calls", 0),
            initial_passage_count=len(
                initial_retrieval.passages
            ),

            recovered_passage_count=len(
                expansion.recovered_passage_ids
            ),

            final_passage_count=len(
                final_context.passages
            ),

            expansion_rounds=len(
                expansion.rounds
            ),

            initial_estimated_coverage=(
                initial_coverage.estimated_coverage
            ),

            expanded_estimated_coverage=(
                expansion.final_coverage.estimated_coverage
            ),

            final_estimated_coverage=(
                final_coverage.estimated_coverage
            ),
        )

        return QAResult(
            document_id=document_id,
            question=question,
            decomposition=decomposition,
            initial_retrieval=initial_retrieval,
            initial_coverage=initial_coverage,
            expansion=expansion,
            final_context=final_context,
            final_coverage=final_coverage,
            answer=answer,
            metrics=metrics,
        )
