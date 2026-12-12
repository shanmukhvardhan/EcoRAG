
import json

import pytest

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.expansion_types import (
    ExpansionConfig,
    StopReason,
)

from ecorag.online.context_types import ContextConfig

from ecorag.online.answer_types import AnswerStatus

from ecorag.online.qa_pipeline import EcoRAGPipeline


QUESTION = "How many epochs and what accuracy?"


class FakeLLM:

    def __init__(self, *responses):

        self.responses = list(responses)

        self.prompts = []

    def generate(self, prompt):

        self.prompts.append(prompt)

        return self.responses.pop(0)


def decomposition_response():

    return json.dumps({

        "requirements": [
            {
                "question_component": (
                    "Determine training epochs."
                ),
                "focused_query": "How many epochs?",
            },
            {
                "question_component": (
                    "Determine achieved accuracy."
                ),
                "focused_query": (
                    "What accuracy was achieved?"
                ),
            },
        ]
    })


def coverage_response(complete=False):

    return json.dumps({

        "assessments": [
            {
                "requirement_id": "R1",
                "status": "supported",
                "supporting_passage_ids": ["P1"],
                "rationale": "P1 establishes training epochs.",
            },
            {
                "requirement_id": "R2",
                "status": (
                    "supported"
                    if complete
                    else "insufficient"
                ),
                "supporting_passage_ids": (
                    ["P2"] if complete else []
                ),
                "rationale": (
                    "P2 establishes accuracy."
                    if complete
                    else "Accuracy evidence is missing."
                ),
            },
        ]
    })


def answer_response(complete=False):

    claims = [
        {
            "requirement_id": "R1",
            "text": "The model was trained for 20 epochs.",
            "passage_ids": ["P1"],
        }
    ]

    if complete:

        claims.append(
            {
                "requirement_id": "R2",
                "text": "The model achieved 92% accuracy.",
                "passage_ids": ["P2"],
            }
        )

    return json.dumps({"claims": claims})


def make_pipeline(
    index,
    model,
    llm,
    restricted=True,
    context_config=None,
    expansion_config=None,
):

    retrieval_config = RetrievalConfig()

    if restricted:

        retrieval_config = RetrievalConfig(
            threshold=ThresholdConfig(
                k_max=1,
                policy=ThresholdPolicy.ECORAG_BOUNDED,
            )
        )

    return EcoRAGPipeline(
        index,
        model,
        llm,
        retrieval_config=retrieval_config,
        context_config=context_config,
        expansion_config=(
            expansion_config
            or ExpansionConfig(
                branches_per_requirement=1
            )
        ),
    )


def test_complete_adaptive_qa_pipeline(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=False),

        coverage_response(complete=True),

        coverage_response(complete=True),

        answer_response(complete=True),
    )

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
    )

    result = pipeline.run(
        synthetic_document_id,
        QUESTION,
    )

    assert result.initial_coverage.estimated_coverage == 0.5

    assert result.expansion.recovered_passage_ids == [
        "P2"
    ]

    assert result.final_coverage.estimated_coverage == 1.0

    assert result.answer.status == AnswerStatus.COMPLETE

    assert "20 epochs" in result.answer.answer

    assert "92% accuracy" in result.answer.answer

    assert result.final_context.selected_passage_ids == (
        "P1",
        "P2",
    )

    assert result.metrics.embedding_calls == 2

    assert result.metrics.llm_calls == 5

    assert result.metrics.initial_passage_count == 1

    assert result.metrics.recovered_passage_count == 1

    assert result.metrics.final_passage_count == 2

    assert result.metrics.expansion_rounds == 1

    assert result.metrics.total_similarity_evaluations == 8

    assert len(llm.prompts) == 5


def test_sufficient_evidence_skips_expansion(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=True),

        coverage_response(complete=True),

        answer_response(complete=True),
    )

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
        restricted=False,
    )

    result = pipeline.run(
        synthetic_document_id,
        QUESTION,
    )

    assert not result.expansion.expansion_performed

    assert result.expansion.stop_reason == (
        StopReason.ALL_SUPPORTED
    )

    assert result.metrics.embedding_calls == 1

    assert result.metrics.llm_calls == 4

    assert result.answer.status == AnswerStatus.COMPLETE


def test_final_context_loss_is_detected(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=False),

        coverage_response(complete=True),

        coverage_response(complete=False),

        answer_response(complete=False),
    )

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
        context_config=ContextConfig(
            max_passages=1
        ),
    )

    result = pipeline.run(
        synthetic_document_id,
        QUESTION,
    )

    assert result.expansion.final_coverage.all_supported

    assert result.final_context.was_truncated

    assert result.final_context.omitted_passage_ids == (
        "P2",
    )

    assert result.final_coverage.estimated_coverage == 0.5

    assert result.answer.status == AnswerStatus.PARTIAL

    assert result.answer.unresolved_requirement_ids == (
        "R2",
    )

    assert "[P2]" not in result.answer.answer


def test_empty_final_context(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=False),

        coverage_response(complete=True),
    )

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
        context_config=ContextConfig(
            max_context_chars=2
        ),
    )

    result = pipeline.run(
        synthetic_document_id,
        QUESTION,
    )

    assert result.final_context.passages == []

    assert result.final_coverage.estimated_coverage == 0.0

    assert result.answer.status == (
        AnswerStatus.INSUFFICIENT_EVIDENCE
    )

    assert result.answer.attempts == 0

    assert result.metrics.llm_calls == 3


def test_budget_exhaustion_returns_partial_answer(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=False),

        coverage_response(complete=False),

        answer_response(complete=False),
    )

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
        expansion_config=ExpansionConfig(
            max_node_evaluations=1
        ),
    )

    result = pipeline.run(
        synthetic_document_id,
        QUESTION,
    )

    assert result.expansion.stop_reason == (
        StopReason.NODE_BUDGET
    )

    assert result.answer.status == AnswerStatus.PARTIAL

    assert result.metrics.recovered_passage_count == 0

    assert result.answer.unresolved_requirement_ids == (
        "R2",
    )


def test_stage_metrics(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    llm = FakeLLM(

        decomposition_response(),

        coverage_response(complete=True),

        coverage_response(complete=True),

        answer_response(complete=True),
    )

    result = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
        restricted=False,
    ).run(
        synthetic_document_id,
        QUESTION,
    )

    expected_stages = {

        "decomposition",
        "initial_retrieval",
        "initial_coverage",
        "expansion",
        "context_selection",
        "final_coverage",
        "answer_generation",
    }

    assert set(result.metrics.stage_seconds) == (
        expected_stages
    )

    assert all(
        value >= 0
        for value in result.metrics.stage_seconds.values()
    )

    assert result.metrics.total_seconds >= 0


@pytest.mark.parametrize(
    "question",
    ["", " ", None],
)
def test_invalid_question(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
    question,
):

    llm = FakeLLM()

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
    )

    with pytest.raises(ValueError):

        pipeline.run(
            synthetic_document_id,
            question,
        )

    assert llm.prompts == []


def test_unknown_document(
    synthetic_index,
    synthetic_embedding_model,
):

    llm = FakeLLM()

    pipeline = make_pipeline(
        synthetic_index,
        synthetic_embedding_model,
        llm,
    )

    with pytest.raises(KeyError):

        pipeline.run(
            "UNKNOWN_DOCUMENT",
            QUESTION,
        )

    assert llm.prompts == []
