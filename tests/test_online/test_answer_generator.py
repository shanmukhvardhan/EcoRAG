
import json

import pytest

from dataclasses import replace

from ecorag.online.requirement_types import Requirement

from ecorag.online.coverage_types import (
    CoverageResult,
    RequirementAssessment,
    SupportStatus,
)

from ecorag.online.retrieval_types import RetrievedPassage

from ecorag.online.context_builder import ContextBuilder

from ecorag.online.answer_generator import (
    GroundedAnswerGenerator,
)

from ecorag.online.answer_types import (
    AnswerConfig,
    AnswerStatus,
)


QUESTION = "How many epochs and what accuracy?"


class FakeLLM:

    def __init__(self, *responses):

        self.responses = list(responses)

        self.prompts = []

    def generate(self, prompt):

        self.prompts.append(prompt)

        return self.responses.pop(0)


def make_claim(requirement_id, text, passage_ids):

    return {
        "requirement_id": requirement_id,
        "text": text,
        "passage_ids": passage_ids,
    }


def make_response(*claims):

    return json.dumps({
        "claims": list(claims)
    })


def complete_response():

    return make_response(

        make_claim(
            "R1",
            "The model was trained for 20 epochs.",
            ["P1"],
        ),

        make_claim(
            "R2",
            "The model achieved 92% accuracy.",
            ["P2"],
        ),
    )


def partial_response():

    return make_response(

        make_claim(
            "R1",
            "The model was trained for 20 epochs.",
            ["P1"],
        ),
    )


@pytest.fixture
def requirements():

    return (
        Requirement(
            "R1",
            "Determine training epochs.",
            "How many epochs?",
        ),
        Requirement(
            "R2",
            "Determine achieved accuracy.",
            "What accuracy was achieved?",
        ),
    )


@pytest.fixture
def complete_coverage(requirements):

    return CoverageResult(

        requirements=requirements,

        assessments=(
            RequirementAssessment(
                "R1",
                SupportStatus.SUPPORTED,
                ("P1",),
                "Training evidence.",
            ),
            RequirementAssessment(
                "R2",
                SupportStatus.SUPPORTED,
                ("P2",),
                "Accuracy evidence.",
            ),
        ),

        evidence_passage_ids=("P1", "P2"),

        attempts=1,
    )


@pytest.fixture
def context(
    synthetic_index,
    complete_coverage,
):

    passages = []

    for passage_id in ("P1", "P2"):

        passage = synthetic_index.get_passage(
            passage_id
        )

        passages.append(
            RetrievedPassage(
                passage=passage,
                score=1.0,
                node_id=passage.node_id,
            )
        )

    return ContextBuilder().build(
        passages,
        complete_coverage,
    )


@pytest.fixture
def partial_coverage(complete_coverage):

    return replace(
        complete_coverage,
        assessments=(
            complete_coverage.assessments[0],
            RequirementAssessment(
                "R2",
                SupportStatus.UNCERTAIN,
                (),
                "Accuracy not established.",
            ),
        ),
    )


def test_complete_answer(
    context,
    complete_coverage,
):

    result = GroundedAnswerGenerator(
        FakeLLM(complete_response())
    ).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    assert result.status == AnswerStatus.COMPLETE

    assert "20 epochs" in result.answer

    assert "92% accuracy" in result.answer

    assert "[P1]" in result.answer

    assert "[P2]" in result.answer

    assert len(result.citations) == 2

    assert result.unresolved_requirement_ids == ()


def test_partial_answer_discloses_gaps(
    context,
    partial_coverage,
):

    result = GroundedAnswerGenerator(
        FakeLLM(partial_response())
    ).generate(
        QUESTION,
        context,
        partial_coverage,
    )

    assert result.status == AnswerStatus.PARTIAL

    assert result.unresolved_requirement_ids == (
        "R2",
    )

    assert "Determine achieved accuracy." in (
        result.answer
    )

    assert "[P2]" not in result.answer


def test_no_supported_requirements(
    context,
    complete_coverage,
):

    coverage = replace(

        complete_coverage,

        assessments=tuple(
            RequirementAssessment(
                item.requirement_id,
                SupportStatus.INSUFFICIENT,
                (),
                "Insufficient evidence.",
            )
            for item in complete_coverage.requirements
        ),
    )

    llm = FakeLLM()

    result = GroundedAnswerGenerator(llm).generate(
        QUESTION,
        context,
        coverage,
    )

    assert (
        result.status
        == AnswerStatus.INSUFFICIENT_EVIDENCE
    )

    assert result.attempts == 0

    assert result.citations == ()

    assert llm.prompts == []


def test_citations_preserve_provenance(
    context,
    complete_coverage,
):

    result = GroundedAnswerGenerator(
        FakeLLM(complete_response())
    ).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    citation = result.citations[0]

    original = context.passages[0].passage

    assert citation.passage_id == original.passage_id

    assert citation.node_id == original.node_id

    assert citation.source_spans == tuple(
        original.source_spans
    )


@pytest.mark.parametrize(
    "response",
    [
        "invalid JSON",
        '{"claims": []}',
        '{"claims": "invalid"}',
        make_response(
            make_claim("R9", "Unknown.", ["P1"])
        ),
        make_response(
            make_claim("R1", "Unsupported.", ["P999"])
        ),
        make_response(
            make_claim("R1", "Wrong evidence.", ["P2"])
        ),
        make_response(
            make_claim("R1", "No evidence.", [])
        ),
        make_response(
            make_claim("R1", "Duplicate.", ["P1", "P1"])
        ),
        make_response(
            make_claim("R1", "", ["P1"])
        ),
        make_response(
            make_claim("R1", "First.", ["P1"]),
            make_claim("R1", "Duplicate.", ["P1"]),
        ),
    ],
)
def test_invalid_claims(
    context,
    complete_coverage,
    response,
):

    result = GroundedAnswerGenerator(

        FakeLLM(response),

        AnswerConfig(max_attempts=1),

    ).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    assert result.status == AnswerStatus.GENERATION_FAILED

    assert result.citations == ()

    assert result.used_fallback


def test_unresolved_claim_rejected(
    context,
    partial_coverage,
):

    result = GroundedAnswerGenerator(

        FakeLLM(complete_response()),

        AnswerConfig(max_attempts=1),

    ).generate(
        QUESTION,
        context,
        partial_coverage,
    )

    assert result.status == AnswerStatus.GENERATION_FAILED


def test_retry_success(
    context,
    complete_coverage,
):

    result = GroundedAnswerGenerator(

        FakeLLM(
            "invalid",
            complete_response(),
        ),

    ).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    assert result.status == AnswerStatus.COMPLETE

    assert result.attempts == 2


def test_coverage_context_mismatch(
    context,
    complete_coverage,
):

    invalid = replace(
        context,
        passages=context.passages[:1],
        selected_passage_ids=("P1",),
    )

    with pytest.raises(ValueError):

        GroundedAnswerGenerator(
            FakeLLM()
        ).generate(
            QUESTION,
            invalid,
            complete_coverage,
        )


def test_inference_failure_propagates(
    context,
    complete_coverage,
):

    class FailingLLM:

        def generate(self, prompt):

            raise ConnectionError(
                "Server unavailable."
            )

    with pytest.raises(ConnectionError):

        GroundedAnswerGenerator(
            FailingLLM()
        ).generate(
            QUESTION,
            context,
            complete_coverage,
        )


def test_invalid_config():

    with pytest.raises(ValueError):

        AnswerConfig(max_attempts=0)

def test_generic_placeholder_claims_rejected(
    context,
    complete_coverage,
):

    response = make_response(
        make_claim(
            "R1",
            "Answer supported by the evidence.",
            ["P1"],
        ),
        make_claim(
            "R2",
            "Answer supported by the evidence.",
            ["P2"],
        ),
    )

    result = GroundedAnswerGenerator(
        FakeLLM(response),
        AnswerConfig(max_attempts=1),
    ).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    assert result.status == AnswerStatus.GENERATION_FAILED

    assert result.used_fallback

    assert result.claims == ()

    assert result.citations == ()


def test_placeholder_response_retry_success(
    context,
    complete_coverage,
):

    invalid_response = make_response(
        make_claim(
            "R1",
            "Answer supported by the evidence.",
            ["P1"],
        ),
        make_claim(
            "R2",
            "Answer supported by the evidence.",
            ["P2"],
        ),
    )

    llm = FakeLLM(
        invalid_response,
        complete_response(),
    )

    result = GroundedAnswerGenerator(llm).generate(
        QUESTION,
        context,
        complete_coverage,
    )

    assert result.status == AnswerStatus.COMPLETE

    assert result.attempts == 2

    assert "20 epochs" in result.answer

    assert "92% accuracy" in result.answer

    assert not result.used_fallback


def test_long_ids_preserve_citation_provenance(
    context,
    complete_coverage,
):

    items = []

    for position, item in enumerate(
        context.passages,
        start=1,
    ):

        passage = replace(
            item.passage,
            passage_id=f"DOCUMENT::PASSAGE::{position}",
        )

        items.append(
            replace(
                item,
                passage=passage,
            )
        )

    revised_coverage = replace(
        complete_coverage,
        assessments=tuple(
            replace(
                assessment,
                supporting_passage_ids=(
                    items[position].passage.passage_id,
                ),
            )
            for position, assessment in enumerate(
                complete_coverage.assessments
            )
        ),
        evidence_passage_ids=tuple(
            item.passage.passage_id
            for item in items
        ),
    )

    revised_context = ContextBuilder().build(
        items,
        revised_coverage,
    )

    llm = FakeLLM(complete_response())

    result = GroundedAnswerGenerator(llm).generate(
        QUESTION,
        revised_context,
        revised_coverage,
    )

    assert result.status == AnswerStatus.COMPLETE

    assert result.citations[0].passage_id == (
        "DOCUMENT::PASSAGE::1"
    )

    assert result.citations[0].source_spans == tuple(
        items[0].passage.source_spans
    )

    assert "DOCUMENT::PASSAGE::1" not in llm.prompts[0]


def test_mismatched_serialized_context_rejected(
    context,
    complete_coverage,
):

    invalid = replace(
        context,
        evidence_text="[]",
    )

    with pytest.raises(ValueError):

        GroundedAnswerGenerator(
            FakeLLM()
        ).generate(
            QUESTION,
            invalid,
            complete_coverage,
        )
