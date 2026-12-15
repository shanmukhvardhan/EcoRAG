
import json

import pytest

from dataclasses import replace

from ecorag.online.requirement_types import Requirement

from ecorag.online.coverage_types import (
    SupportStatus,
    CoverageConfig,
)

from ecorag.online.coverage_assessor import (
    EvidenceCoverageAssessor,
)

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.retrieval import HierarchicalRetriever


QUESTION = "How many epochs and what accuracy?"


class FakeLLM:

    def __init__(self, *responses):

        self.responses = list(responses)

        self.prompts = []

    def generate(self, prompt):

        self.prompts.append(prompt)

        return self.responses.pop(0)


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
def evidence(synthetic_index):

    return [

        synthetic_index.get_passage("P1"),

        synthetic_index.get_passage("P2"),
    ]


def make_assessment(
    requirement_id,
    status,
    passage_ids,
    rationale="Evidence assessment.",
):

    return {

        "requirement_id": requirement_id,

        "status": status,

        "supporting_passage_ids": passage_ids,

        "rationale": rationale,
    }


def make_response(*items):

    return json.dumps({
        "assessments": list(items)
    })


def partial_response():

    return make_response(

        make_assessment(
            "R1",
            "supported",
            ["P1"],
            "P1 establishes 20 training epochs.",
        ),

        make_assessment(
            "R2",
            "insufficient",
            [],
            "No accuracy evidence was supplied.",
        ),
    )


def complete_response():

    return make_response(

        make_assessment(
            "R1",
            "supported",
            ["P1"],
        ),

        make_assessment(
            "R2",
            "supported",
            ["P2"],
        ),
    )


def test_complete_coverage(
    requirements,
    evidence,
):

    llm = FakeLLM(complete_response())

    result = EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        evidence,
    )

    assert result.all_supported

    assert result.supported_count == 2

    assert result.estimated_coverage == 1.0

    assert result.unresolved_requirements == ()

    assert not result.used_fallback


def test_partial_coverage(
    requirements,
    evidence,
):

    llm = FakeLLM(partial_response())

    result = EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        evidence[:1],
    )

    assert not result.all_supported

    assert result.estimated_coverage == 0.5

    assert result.supported_count == 1

    assert result.insufficient_count == 1

    assert result.uncertain_count == 0

    assert result.unresolved_requirements == (
        requirements[1],
    )


def test_uncertain_requirement(
    requirements,
    evidence,
):

    response = make_response(

        make_assessment(
            "R1",
            "supported",
            ["P1"],
        ),

        make_assessment(
            "R2",
            "uncertain",
            [],
        ),
    )

    result = EvidenceCoverageAssessor(
        FakeLLM(response)
    ).assess(
        QUESTION,
        requirements,
        evidence[:1],
    )

    assert result.uncertain_count == 1

    assert result.estimated_coverage == 0.5

    assert len(result.unresolved_requirements) == 1


def test_no_evidence_requires_no_llm_call(
    requirements,
):

    llm = FakeLLM()

    result = EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        [],
    )

    assert result.estimated_coverage == 0.0

    assert result.insufficient_count == 2

    assert result.attempts == 0

    assert llm.prompts == []

    assert not result.used_fallback


def test_unknown_evidence_rejected(
    requirements,
    evidence,
):

    response = make_response(

        make_assessment(
            "R1",
            "supported",
            ["P999"],
        ),

        make_assessment(
            "R2",
            "insufficient",
            [],
        ),
    )

    result = EvidenceCoverageAssessor(

        FakeLLM(response),

        CoverageConfig(max_attempts=1),

    ).assess(
        QUESTION,
        requirements,
        evidence[:1],
    )

    assert result.used_fallback

    assert result.uncertain_count == 2

    assert not result.all_supported


@pytest.mark.parametrize(
    "response",
    [
        "not JSON",
        '{"assessments": []}',
        '{"assessments": "invalid"}',
        make_response(
            make_assessment(
                "R1", "supported", []
            )
        ),
        make_response(
            make_assessment(
                "R9", "supported", ["P1"]
            )
        ),
        make_response(
            make_assessment(
                "R1", "unknown", ["P1"]
            )
        ),
        make_response(
            make_assessment(
                "R1", "supported", ["P1", "P1"]
            )
        ),
        make_response(
            make_assessment(
                "R1", "supported", ["P1"]
            ),
            make_assessment(
                "R1", "supported", ["P1"]
            ),
        ),
        make_response(
            make_assessment(
                "R1", "supported", ["P1"]
            )
        ),
        make_response(
            make_assessment(
                "R1", "supported", ["P1"], ""
            ),
            make_assessment(
                "R2", "insufficient", []
            ),
        ),
    ],
)
def test_invalid_assessments(
    requirements,
    evidence,
    response,
):

    result = EvidenceCoverageAssessor(

        FakeLLM(response),

        CoverageConfig(max_attempts=1),

    ).assess(
        QUESTION,
        requirements,
        evidence,
    )

    assert result.used_fallback

    assert result.uncertain_count == 2

    assert result.estimated_coverage == 0.0


def test_retry_valid_assessment(
    requirements,
    evidence,
):

    llm = FakeLLM(
        "invalid",
        complete_response(),
    )

    result = EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        evidence,
    )

    assert result.attempts == 2

    assert result.all_supported

    assert not result.used_fallback


def test_assessment_order_preserved(
    requirements,
    evidence,
):

    response = make_response(

        make_assessment(
            "R2", "supported", ["P2"]
        ),

        make_assessment(
            "R1", "supported", ["P1"]
        ),
    )

    result = EvidenceCoverageAssessor(
        FakeLLM(response)
    ).assess(
        QUESTION,
        requirements,
        evidence,
    )

    assert [
        item.requirement_id
        for item in result.assessments
    ] == ["R1", "R2"]


def test_duplicate_input_requirements(
    requirements,
    evidence,
):

    with pytest.raises(ValueError):

        EvidenceCoverageAssessor(
            FakeLLM()
        ).assess(
            QUESTION,
            [requirements[0], requirements[0]],
            evidence,
        )


def test_duplicate_input_passages(
    requirements,
    evidence,
):

    with pytest.raises(ValueError):

        EvidenceCoverageAssessor(
            FakeLLM()
        ).assess(
            QUESTION,
            requirements,
            [evidence[0], evidence[0]],
        )


def test_mixed_document_evidence(
    requirements,
    evidence,
):

    other_document_passage = replace(
        evidence[1],
        document_id="OTHER_DOCUMENT",
    )

    with pytest.raises(ValueError):

        EvidenceCoverageAssessor(
            FakeLLM()
        ).assess(
            QUESTION,
            requirements,
            [evidence[0], other_document_passage],
        )


def test_empty_requirements(evidence):

    with pytest.raises(ValueError):

        EvidenceCoverageAssessor(
            FakeLLM()
        ).assess(
            QUESTION,
            [],
            evidence,
        )


def test_original_evidence_in_prompt(
    requirements,
    evidence,
):

    llm = FakeLLM(partial_response())

    EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        evidence[:1],
    )

    prompt = llm.prompts[0]

    assert evidence[0].original_text in prompt

    assert '"passage_id": "P1"' in prompt

    assert '"passage_id": "P2"' not in prompt


def test_inference_failure_propagates(
    requirements,
    evidence,
):

    class FailingLLM:

        def generate(self, prompt):

            raise ConnectionError(
                "Server unavailable."
            )

    with pytest.raises(ConnectionError):

        EvidenceCoverageAssessor(
            FailingLLM()
        ).assess(
            QUESTION,
            requirements,
            evidence,
        )


def test_invalid_coverage_config():

    with pytest.raises(ValueError):

        CoverageConfig(max_attempts=0)


def test_retrieval_to_coverage_integration(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
    requirements,
):

    config = RetrievalConfig(

        threshold=ThresholdConfig(

            k_max=1,

            policy=ThresholdPolicy.ECORAG_BOUNDED,
        )
    )

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
        config,
    )

    retrieval = retriever.retrieve(
        synthetic_document_id,
        QUESTION,
    )

    passages = [
        item.passage
        for item in retrieval.passages
    ]

    assessor = EvidenceCoverageAssessor(
        FakeLLM(partial_response())
    )

    coverage = assessor.assess(
        QUESTION,
        requirements,
        passages,
    )

    assert coverage.estimated_coverage == 0.5

    assert coverage.unresolved_requirements[0].requirement_id == "R2"

    assert "N2" in retrieval.pruned_branch_ids

    assert coverage.evidence_passage_ids == ("P1",)


def test_long_ids_resolved_from_aliases(
    requirements,
    evidence,
):

    passages = [
        replace(
            evidence[0],
            passage_id="DOC::TRAINING::0001",
        ),
        replace(
            evidence[1],
            passage_id="DOC::RESULTS::0002",
        ),
    ]

    llm = FakeLLM(complete_response())

    result = EvidenceCoverageAssessor(llm).assess(
        QUESTION,
        requirements,
        passages,
    )

    assert result.all_supported

    assert result.assessments[0].supporting_passage_ids == (
        "DOC::TRAINING::0001",
    )

    assert result.assessments[1].supporting_passage_ids == (
        "DOC::RESULTS::0002",
    )

    assert "DOC::TRAINING::0001" not in llm.prompts[0]
