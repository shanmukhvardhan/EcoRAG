
import json

import pytest

from ecorag.online.requirement_types import (
    Requirement,
    DecompositionConfig,
)

from ecorag.online.requirement_decomposer import (
    RequirementDecomposer,
)


class FakeLLM:

    def __init__(self, *responses):

        self.responses = list(responses)

        self.prompts = []

    def generate(self, prompt):

        self.prompts.append(prompt)

        return self.responses.pop(0)


def make_response(*components):

    return json.dumps({

        "requirements": [

            {
                "question_component": component,
                "focused_query": component,
            }

            for component in components
        ]
    })


def test_simple_question():

    llm = FakeLLM(
        make_response("How many epochs?")
    )

    decomposer = RequirementDecomposer(llm)

    result = decomposer.decompose(
        "How many epochs?"
    )

    assert len(result.requirements) == 1

    assert result.requirements[0].requirement_id == "R1"

    assert result.attempts == 1

    assert not result.used_fallback


def test_compound_question():

    llm = FakeLLM(
        make_response(
            "How many training epochs?",
            "What accuracy was achieved?",
        )
    )

    decomposer = RequirementDecomposer(llm)

    result = decomposer.decompose(
        "How many epochs and what accuracy?"
    )

    assert len(result.requirements) == 2

    assert [
        item.requirement_id
        for item in result.requirements
    ] == ["R1", "R2"]

    assert result.requirements[1].focused_query == (
        "What accuracy was achieved?"
    )


def test_question_included_in_prompt():

    llm = FakeLLM(
        make_response("Training epochs")
    )

    decomposer = RequirementDecomposer(llm)

    decomposer.decompose("How many epochs?")

    assert "How many epochs?" in llm.prompts[0]


def test_retry_after_invalid_json():

    llm = FakeLLM(
        "invalid",
        make_response("Training epochs"),
    )

    result = RequirementDecomposer(llm).decompose(
        "How many epochs?"
    )

    assert result.attempts == 2

    assert not result.used_fallback

    assert len(llm.prompts) == 2


def test_conservative_fallback():

    llm = FakeLLM("bad", "also bad")

    question = "How many epochs and what accuracy?"

    result = RequirementDecomposer(llm).decompose(
        question
    )

    assert result.used_fallback

    assert result.attempts == 2

    assert result.error

    assert len(result.requirements) == 1

    assert result.requirements[0].question_component == (
        question
    )

    assert result.requirements[0].focused_query == (
        question
    )


@pytest.mark.parametrize(
    "response",
    [
        '{"requirements": []}',
        '{"requirements": "invalid"}',
        '{"requirements": [123]}',
        '{"requirements": [{}]}',
        '{"wrong_field": []}',
        '{"requirements": [{"question_component": "", '
        '"focused_query": "x"}]}',
        '{"requirements": [{"question_component": "x", '
        '"focused_query": ""}]}',
        '{"requirements": [{"question_component": "x", '
        '"focused_query": "x", "extra": 1}]}',
    ],
)
def test_invalid_requirement_schema(response):

    llm = FakeLLM(response)

    decomposer = RequirementDecomposer(
        llm,
        DecompositionConfig(max_attempts=1),
    )

    result = decomposer.decompose("Question?")

    assert result.used_fallback


def test_duplicate_requirements():

    llm = FakeLLM(
        make_response("Accuracy", " accuracy ")
    )

    result = RequirementDecomposer(
        llm,
        DecompositionConfig(max_attempts=1),
    ).decompose("What accuracy?")

    assert result.used_fallback


def test_requirement_limit():

    llm = FakeLLM(
        make_response("A", "B", "C")
    )

    result = RequirementDecomposer(
        llm,
        DecompositionConfig(
            max_requirements=2,
            max_attempts=1,
        ),
    ).decompose("Question?")

    assert result.used_fallback


@pytest.mark.parametrize(
    "question",
    ["", " ", "\n", None],
)
def test_invalid_question(question):

    llm = FakeLLM()

    with pytest.raises(ValueError):

        RequirementDecomposer(llm).decompose(
            question
        )

    assert llm.prompts == []


def test_inference_error_propagates():

    class FailingLLM:

        def generate(self, prompt):

            raise ConnectionError(
                "Inference server unavailable."
            )

    with pytest.raises(ConnectionError):

        RequirementDecomposer(
            FailingLLM()
        ).decompose("Question?")


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_requirements": 0},
        {"max_attempts": 0},
        {"max_attempts": True},
    ],
)
def test_invalid_config(parameters):

    with pytest.raises(ValueError):

        DecompositionConfig(**parameters)


def test_invalid_requirement():

    with pytest.raises(ValueError):

        Requirement("R1", "", "query")
