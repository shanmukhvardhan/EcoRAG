import json
from types import SimpleNamespace

import pytest

from ecorag.offline.semantic_enricher import (
    SemanticEnricher,
    _leaf_prompt,
    _parent_prompt,
)


class RecordingLLM:

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, max_tokens=600):
        self.prompts.append(prompt)

        return json.dumps({
            "summary": "Concise technical summary.",
            "key_points": ["Important fact."],
        })


def make_node():
    return SimpleNamespace(
        node_id="test-node",
        local_title="Research section",
        title_path=["Document", "Research section"],
    )


def test_small_leaf_preserves_original_prompt():
    llm = RecordingLLM()

    enricher = SemanticEnricher(llm)

    node = make_node()

    passages = [
        SimpleNamespace(
            original_text="Original evidence."
        )
    ]

    enricher._enrich_leaf_bounded(
        node,
        passages,
    )

    assert llm.prompts == [
        _leaf_prompt(node, passages)
    ]


def test_small_parent_preserves_original_prompt():
    llm = RecordingLLM()

    enricher = SemanticEnricher(llm)

    node = make_node()

    children = [
        SimpleNamespace(
            local_title="Child section",
            summary="Original child summary.",
            key_points=["Original fact."],
        )
    ]

    enricher._aggregate_bounded(
        node,
        children,
    )

    assert llm.prompts == [
        _parent_prompt(node, children)
    ]


def test_large_leaf_uses_bounded_prompts():
    llm = RecordingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
    )

    passages = [
        SimpleNamespace(
            original_text="Technical evidence. " * 500
        )
    ]

    summary, points = enricher._enrich_leaf_bounded(
        make_node(),
        passages,
    )

    assert summary
    assert points
    assert len(llm.prompts) > 1

    assert all(
        len(prompt) <= 3000
        for prompt in llm.prompts
    )


def test_large_leaf_preserves_original_source():
    llm = RecordingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
    )

    original = (
        "START_EVIDENCE "
        + "Technical information. " * 500
        + " END_EVIDENCE"
    )

    passages = [
        SimpleNamespace(
            original_text=original
        )
    ]

    enricher._enrich_leaf_bounded(
        make_node(),
        passages,
    )

    assert passages[0].original_text == original

    leaf_prompts = [
        prompt
        for prompt in llm.prompts
        if "SOURCE CONTENT:\n" in prompt
    ]

    reconstructed = "".join(
        prompt.split(
            "SOURCE CONTENT:\n", 1
        )[1].split(
            "\n\nTasks:", 1
        )[0]
        for prompt in leaf_prompts
    )

    assert reconstructed == original


def test_large_parent_uses_bounded_aggregation():
    llm = RecordingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
    )

    children = [
        SimpleNamespace(
            local_title=f"Child {index}",
            summary="Research information. " * 20,
            key_points=["Important result."],
        )
        for index in range(20)
    ]

    summary, points = enricher._aggregate_bounded(
        make_node(),
        children,
    )

    assert summary
    assert points
    assert len(llm.prompts) > 1

    assert all(
        len(prompt) <= 3000
        for prompt in llm.prompts
    )


def test_oversized_prompt_rejected_before_model_call():
    llm = RecordingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=1000,
    )

    with pytest.raises(ValueError, match="budget"):
        enricher._generate_enrichment(
            "x" * 2000,
            "test-node",
        )

    assert llm.prompts == []


def test_retry_respects_prompt_budget():

    class RetryLLM(RecordingLLM):

        def generate(self, prompt, max_tokens=600):
            self.prompts.append(prompt)

            if len(self.prompts) == 1:
                return "Invalid JSON " * 1000

            return json.dumps({
                "summary": "Recovered summary.",
                "key_points": ["Recovered fact."],
            })

    llm = RetryLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
        max_retries=1,
    )

    original = "Analyze original evidence."

    summary, points = enricher._generate_enrichment(
        original,
        "test-node",
    )

    assert summary == "Recovered summary."
    assert len(llm.prompts) == 2
    assert llm.prompts[1] == original

    assert enricher._llm_call_count == 2
    assert enricher._retry_count == 1

    assert all(
        len(prompt) <= 3000
        for prompt in llm.prompts
    )


def test_oversized_child_fails_explicitly():
    llm = RecordingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
    )

    children = [
        SimpleNamespace(
            local_title="Oversized child",
            summary="x" * 10000,
            key_points=["Important fact."],
        )
    ]

    with pytest.raises(ValueError, match="exceeds"):
        enricher._aggregate_bounded(
            make_node(),
            children,
        )

    assert llm.prompts == []


@pytest.mark.parametrize(
    "budget",
    [0, -1, True, 1.5],
)
def test_invalid_prompt_budget(budget):

    with pytest.raises(ValueError):
        SemanticEnricher(
            RecordingLLM(),
            prompt_char_budget=budget,
        )


@pytest.mark.parametrize(
    "rounds",
    [0, -1, True, 1.5],
)
def test_invalid_aggregation_rounds(rounds):

    with pytest.raises(ValueError):
        SemanticEnricher(
            RecordingLLM(),
            max_aggregation_rounds=rounds,
        )
def test_nonconverging_aggregation_fails():

    class NonReducingLLM(RecordingLLM):

        def generate(self, prompt, max_tokens=600):
            self.prompts.append(prompt)

            return json.dumps({
                "summary": "x" * 1500,
                "key_points": ["Important fact."],
            })

    llm = NonReducingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
        enable_compression_recovery=False,
    )

    children = [
        SimpleNamespace(
            local_title=f"Child {index}",
            summary="x" * 1400,
            key_points=["Important fact."],
        )
        for index in range(4)
    ]

    with pytest.raises(ValueError, match="cannot reduce"):
        enricher._aggregate_bounded(
            make_node(),
            children,
        )

    assert len(llm.prompts) == 4


def test_aggregation_round_limit():

    class SlowlyReducingLLM(RecordingLLM):

        def generate(self, prompt, max_tokens=600):
            self.prompts.append(prompt)

            return json.dumps({
                "summary": "x" * 1000,
                "key_points": ["Fact."],
            })

    llm = SlowlyReducingLLM()

    enricher = SemanticEnricher(
        llm,
        prompt_char_budget=3000,
        max_aggregation_rounds=1,
    )

    children = [
        SimpleNamespace(
            local_title=f"Child {index}",
            summary="x" * 1400,
            key_points=["Fact."],
        )
        for index in range(8)
    ]

    with pytest.raises(
        ValueError,
        match="Maximum semantic aggregation rounds",
    ):
        enricher._aggregate_bounded(
            make_node(),
            children,
        )

    assert llm.prompts

    assert all(
        len(prompt) <= 3000
        for prompt in llm.prompts
    )


def test_compression_recovers_stalled_aggregation():
    class RecoveringLLM(RecordingLLM):
        def generate(self, prompt, max_tokens=600):
            self.prompts.append(prompt)
            if "Compress to at most" in prompt:
                return json.dumps({"summary": "Compact fact.", "key_points": ["Fact."]})
            if "Compressed representation" in prompt:
                return json.dumps({"summary": "Combined facts.", "key_points": ["Fact."]})
            return json.dumps({"summary": "x" * 1500, "key_points": ["Fact."]})

    llm = RecoveringLLM()
    enricher = SemanticEnricher(llm, prompt_char_budget=3000)
    children = [SimpleNamespace(local_title=f"Child {i}", summary="x" * 1400,
                                key_points=["Fact."]) for i in range(2)]
    before = [(c.summary, list(c.key_points)) for c in children]
    summary, _ = enricher._aggregate_bounded(make_node(), children)
    assert summary == "Combined facts."
    assert any("Compress to at most" in p for p in llm.prompts)
    assert all(len(p) <= 3000 for p in llm.prompts)
    assert [(c.summary, c.key_points) for c in children] == before


def test_compression_rejects_noncompliant_output():
    class VerboseLLM(RecordingLLM):
        def generate(self, prompt, max_tokens=600):
            self.prompts.append(prompt)
            return json.dumps({"summary": "x" * 1500, "key_points": ["Fact."]})

    llm = VerboseLLM()
    enricher = SemanticEnricher(llm, prompt_char_budget=3000, max_retries=1)
    children = [SimpleNamespace(local_title=f"Child {i}", summary="x" * 1400,
                                key_points=["Fact."]) for i in range(2)]
    with pytest.raises(ValueError, match="compression output exceeds"):
        enricher._aggregate_bounded(make_node(), children)
    assert len(llm.prompts) == 4
    assert all(len(p) <= 3000 for p in llm.prompts)


def test_invalid_compression_flag():
    with pytest.raises(ValueError, match="boolean"):
        SemanticEnricher(RecordingLLM(), enable_compression_recovery=1)
