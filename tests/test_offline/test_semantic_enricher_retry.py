
"""Tests for semantic-enrichment retry behaviour."""

import json

import pytest

from ecorag.offline.semantic_enricher import (
    SemanticEnricher,
)


class SequenceLLM:
    """Fake LLM that returns predefined responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.call_count = 0

    def generate(self, prompt, max_tokens=1200):
        self.prompts.append(prompt)
        self.call_count += 1

        if not self.responses:
            raise RuntimeError(
                "No more fake LLM responses available."
            )

        return self.responses.pop(0)


VALID_RESPONSE = json.dumps({
    "summary": "The section describes the research methodology.",
    "key_points": [
        "Research methodology",
        "Evidence preservation",
    ],
})


def test_malformed_response_recovers_on_retry():

    llm = SequenceLLM([
        "This is malformed JSON.",
        VALID_RESPONSE,
    ])

    enricher = SemanticEnricher(
        llm,
        max_retries=1,
    )

    summary, key_points = enricher._generate_enrichment(
        prompt="Original research analysis task.",
        node_id="N1",
    )

    assert summary == (
        "The section describes the research methodology."
    )

    assert key_points == [
        "Research methodology",
        "Evidence preservation",
    ]

    assert llm.call_count == 2
    assert enricher._llm_call_count == 2
    assert enricher._retry_count == 1

    assert (
        "Original research analysis task."
        in llm.prompts[1]
    )

    assert (
        "previous response"
        in llm.prompts[1].lower()
    )


def test_valid_response_does_not_trigger_retry():

    llm = SequenceLLM([
        VALID_RESPONSE,
    ])

    enricher = SemanticEnricher(
        llm,
        max_retries=1,
    )

    summary, key_points = enricher._generate_enrichment(
        prompt="Analyze this section.",
        node_id="N2",
    )

    assert summary
    assert key_points

    assert llm.call_count == 1
    assert enricher._llm_call_count == 1
    assert enricher._retry_count == 0


def test_repeated_malformed_responses_fail_explicitly():

    llm = SequenceLLM([
        "Malformed response one.",
        "Malformed response two.",
    ])

    enricher = SemanticEnricher(
        llm,
        max_retries=1,
    )

    with pytest.raises(
        ValueError,
        match="Semantic enrichment failed for node N3",
    ):
        enricher._generate_enrichment(
            prompt="Analyze the original evidence.",
            node_id="N3",
        )

    assert llm.call_count == 2
    assert enricher._llm_call_count == 2
    assert enricher._retry_count == 1


def test_retry_can_be_disabled():

    llm = SequenceLLM([
        "Malformed response.",
    ])

    enricher = SemanticEnricher(
        llm,
        max_retries=0,
    )

    with pytest.raises(ValueError):
        enricher._generate_enrichment(
            prompt="Analyze this section.",
            node_id="N4",
        )

    assert llm.call_count == 1
    assert enricher._retry_count == 0


def test_invalid_retry_configuration_rejected():

    llm = SequenceLLM([])

    with pytest.raises(ValueError):
        SemanticEnricher(
            llm,
            max_retries=-1,
        )


def test_retry_count_is_separate_from_call_count():

    llm = SequenceLLM([
        "Malformed response.",
        VALID_RESPONSE,
    ])

    enricher = SemanticEnricher(
        llm,
        max_retries=1,
    )

    enricher._generate_enrichment(
        prompt="Analyze this section.",
        node_id="N5",
    )

    assert enricher._llm_call_count == 2
    assert enricher._retry_count == 1

    assert (
        enricher._llm_call_count
        == enricher._retry_count + 1
    )
