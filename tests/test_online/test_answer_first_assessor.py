
"""Regression tests for explicit answer-first assessment."""

import json

import pytest

from ecorag.online.answer_first_assessor import (
    AnswerFirstEvidenceAssessor,
)

from ecorag.online.coverage_types import (
    CoverageConfig,
    SupportStatus,
)

from ecorag.online.requirement_types import Requirement


class FakeLLM:

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


@pytest.fixture
def requirement():
    return Requirement(
        "R1",
        "How many epochs?",
        "How many epochs?",
    )


@pytest.fixture
def passages(synthetic_index):
    return [
        synthetic_index.get_passage("P1"),
    ]


def response(
    candidate="20 epochs",
    quotes=None,
    missing=None,
    requirement_id="R1",
):

    if quotes is None:
        quotes = [
            {
                "passage_id": "P1",
                "quote": "20 epochs",
            }
        ]

    if missing is None:
        missing = []

    return json.dumps({
        "assessments": [
            {
                "requirement_id": requirement_id,
                "candidate_answer": candidate,
                "supporting_quotes": quotes,
                "missing_information": missing,
            }
        ]
    })


def assess_once(requirement, passages, output):

    assessor = AnswerFirstEvidenceAssessor(
        FakeLLM(output),
        CoverageConfig(max_attempts=1),
    )

    return assessor.assess(
        requirement.question_component,
        [requirement],
        passages,
    )


def test_supported_answer(requirement, passages):

    result = assess_once(
        requirement,
        passages,
        response(),
    )

    assert result.all_supported
    assert result.estimated_coverage == 1.0
    assert not result.used_fallback

    assessment = result.assessments[0]

    assert assessment.supporting_passage_ids == ("P1",)

    details = json.loads(assessment.rationale)

    assert details["candidate_answer"] == "20 epochs"
    assert details["missing_information"] == []

    assert details["verified_quotes"][0]["quote"] == (
        "20 epochs"
    )


def test_partial_answer(requirement, passages):

    result = assess_once(
        requirement,
        passages,
        response(
            missing=["Additional training details"],
        ),
    )

    assert result.uncertain_count == 1
    assert not result.all_supported
    assert not result.used_fallback


def test_insufficient_evidence(requirement, passages):

    result = assess_once(
        requirement,
        passages,
        response(
            candidate="",
            quotes=[],
            missing=["Requested training information"],
        ),
    )

    assert result.insufficient_count == 1
    assert not result.used_fallback


@pytest.mark.parametrize(
    "output",
    [
        "invalid JSON",

        response(candidate=["20 epochs"]),

        response(quotes=[]),

        response(
            candidate="",
            quotes=[],
            missing=[],
        ),

        response(
            quotes=[
                {
                    "passage_id": "P1",
                    "quote": "200 epochs",
                }
            ],
        ),

        response(
            quotes=[
                {
                    "passage_id": "P999",
                    "quote": "20 epochs",
                }
            ],
        ),

        response(
            candidate="",
            missing=["Unknown"],
        ),

        response(
            missing=["Missing detail", "Missing detail"],
        ),

        response(
            requirement_id="R999",
        ),

        response(
            candidate="Unanswerable",
        ),

        response(
            quotes=[
                {
                    "passage_id": "P1",
                    "quote": "20 epochs",
                },
                {
                    "passage_id": "P1",
                    "quote": "20 epochs",
                },
            ],
        ),
    ],
)
def test_invalid_response(
    requirement,
    passages,
    output,
):

    result = assess_once(
        requirement,
        passages,
        output,
    )

    assert result.used_fallback
    assert result.uncertain_count == 1
    assert not result.all_supported


def test_no_evidence(requirement):

    llm = FakeLLM()

    result = AnswerFirstEvidenceAssessor(llm).assess(
        requirement.question_component,
        [requirement],
        [],
    )

    assert result.insufficient_count == 1
    assert result.attempts == 0
    assert llm.prompts == []


def test_retry_after_invalid_output(
    requirement,
    passages,
):

    llm = FakeLLM(
        response(quotes=[]),
        response(),
    )

    result = AnswerFirstEvidenceAssessor(llm).assess(
        requirement.question_component,
        [requirement],
        passages,
    )

    assert result.all_supported
    assert result.attempts == 2
    assert not result.used_fallback

    assert "Validation error:" in llm.prompts[1]


def test_whitespace_normalization(
    requirement,
    passages,
):

    result = assess_once(
        requirement,
        passages,
        response(
            quotes=[
                {
                    "passage_id": "P1",
                    "quote": "20   epochs",
                }
            ],
        ),
    )

    assert result.all_supported


def test_original_question_and_evidence_in_prompt(
    requirement,
    passages,
):

    assessor = AnswerFirstEvidenceAssessor(
        FakeLLM(),
    )

    prompt = assessor.build_prompt(
        requirement.question_component,
        [requirement],
        passages,
    )

    assert requirement.question_component in prompt
    assert passages[0].original_text in prompt
    assert "candidate_answer" in prompt
    assert "supporting_quotes" in prompt
    assert "missing_information" in prompt


def test_persistent_passage_id_resolution(
    requirement,
    passages,
):

    from dataclasses import replace

    modified = [
        replace(
            passages[0],
            passage_id="DOC::TRAINING::0001",
        )
    ]

    result = assess_once(
        requirement,
        modified,
        response(),
    )

    assert result.assessments[0].status == (
        SupportStatus.SUPPORTED
    )

    assert result.assessments[0].supporting_passage_ids == (
        "DOC::TRAINING::0001",
    )
