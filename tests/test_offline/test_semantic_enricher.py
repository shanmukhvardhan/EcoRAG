
"""Tests for bottom-up semantic enrichment."""

import json

import pytest

from ecorag.core.schemas import (
    Document,
    Node,
    NodeType,
    Passage,
    SourceType,
    StructureCase,
    StructureOrigin,
)

from ecorag.offline.semantic_enricher import (
    SemanticEnricher,
    _extract_json,
)


class FakeLLM:
    """Deterministic LLM substitute for unit tests."""

    def __init__(self):
        self.prompts = []
        self.responses = []

    def generate(self, prompt, max_tokens=1200):
        self.prompts.append(prompt)

        response = {
            "summary": f"Generated summary {len(self.prompts)}",
            "key_points": [
                "Technical knowledge point one",
                "Technical knowledge point two",
            ],
        }

        self.responses.append(response)

        return json.dumps(response)


@pytest.fixture
def document():
    return Document(
        document_id="SEM001",
        version="1",
        content_hash="semantic-test-hash",
        root_id="SEM001::root",
        title="Semantic Test Document",
        source_name="semantic.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=1,
    )


@pytest.fixture
def hierarchy():
    root = Node(
        node_id="SEM001::root",
        document_id="SEM001",
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title="Semantic Test Document",
        title_path=["Semantic Test Document"],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
        children_ids=[
            "SEM001::section1",
            "SEM001::section2",
        ],
    )

    section1 = Node(
        node_id="SEM001::section1",
        document_id="SEM001",
        parent_id="SEM001::root",
        depth=1,
        heading_level=1,
        local_title="Introduction",
        title_path=[
            "Semantic Test Document",
            "Introduction",
        ],
        order_index=1,
        node_type=NodeType.SECTION,
        structure_origin=StructureOrigin.EXPLICIT,
        children_ids=["SEM001::leaf1"],
    )

    section2 = Node(
        node_id="SEM001::section2",
        document_id="SEM001",
        parent_id="SEM001::root",
        depth=1,
        heading_level=1,
        local_title="Results",
        title_path=[
            "Semantic Test Document",
            "Results",
        ],
        order_index=4,
        node_type=NodeType.SECTION,
        structure_origin=StructureOrigin.EXPLICIT,
        children_ids=["SEM001::leaf2"],
    )

    leaf1 = Node(
        node_id="SEM001::leaf1",
        document_id="SEM001",
        parent_id="SEM001::section1",
        depth=2,
        heading_level=None,
        local_title="Introduction evidence",
        title_path=[
            "Semantic Test Document",
            "Introduction",
            "Introduction evidence",
        ],
        order_index=2,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SYNTHETIC,
    )

    leaf2 = Node(
        node_id="SEM001::leaf2",
        document_id="SEM001",
        parent_id="SEM001::section2",
        depth=2,
        heading_level=None,
        local_title="Results evidence",
        title_path=[
            "Semantic Test Document",
            "Results",
            "Results evidence",
        ],
        order_index=5,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SYNTHETIC,
    )

    return [
        root,
        section1,
        leaf1,
        section2,
        leaf2,
    ]


@pytest.fixture
def passages():
    return [
        Passage(
            passage_id="P1",
            document_id="SEM001",
            node_id="SEM001::leaf1",
            original_text=(
                "The research investigates hierarchical retrieval."
            ),
            section_path=[
                "Semantic Test Document",
                "Introduction",
                "Introduction evidence",
            ],
            source_spans=[],
            order_index=0,
        ),
        Passage(
            passage_id="P2",
            document_id="SEM001",
            node_id="SEM001::leaf2",
            original_text=(
                "The experiment achieved 92 percent accuracy."
            ),
            section_path=[
                "Semantic Test Document",
                "Results",
                "Results evidence",
            ],
            source_spans=[],
            order_index=1,
        ),
    ]


def test_leaf_summaries_are_generated(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    result = SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    assert lookup["SEM001::leaf1"].summary
    assert lookup["SEM001::leaf2"].summary


def test_leaf_key_points_are_generated(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    result = SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    assert len(
        lookup["SEM001::leaf1"].key_points
    ) == 2


def test_parent_summaries_are_aggregated(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    result = SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    assert lookup["SEM001::section1"].summary
    assert lookup["SEM001::section2"].summary
    assert lookup["SEM001::root"].summary


def test_enrichment_is_bottom_up(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    assert len(llm.prompts) == 5

    assert "Introduction evidence" in llm.prompts[0]
    assert "Introduction" in llm.prompts[1]

    assert "Results evidence" in llm.prompts[2]
    assert "Results" in llm.prompts[3]

    assert "Semantic Test Document" in llm.prompts[4]


def test_original_nodes_are_not_modified(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    original_summaries = [
        node.summary
        for node in hierarchy
    ]

    SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    assert [
        node.summary
        for node in hierarchy
    ] == original_summaries


def test_original_passages_are_not_modified(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    original_texts = [
        passage.original_text
        for passage in passages
    ]

    SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    assert [
        passage.original_text
        for passage in passages
    ] == original_texts


def test_enrichment_result_counts(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    result = SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    assert result.leaf_count == 2
    assert result.internal_count == 3
    assert result.enriched_count == 5


def test_enriched_hierarchy_preserves_relationships(
    document,
    hierarchy,
    passages,
):
    llm = FakeLLM()

    result = SemanticEnricher(llm).enrich(
        document,
        hierarchy,
        passages,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    for node in result.nodes:

        if node.parent_id is None:
            continue

        assert node.node_id in (
            lookup[node.parent_id].children_ids
        )


def test_invalid_llm_json_rejected(
    document,
    hierarchy,
    passages,
):
    class InvalidLLM:
        def generate(self, prompt, max_tokens=1200):
            return "This is not JSON."

    with pytest.raises(ValueError):
        SemanticEnricher(
            InvalidLLM()
        ).enrich(
            document,
            hierarchy,
            passages,
        )


def test_missing_summary_rejected(
    document,
    hierarchy,
    passages,
):
    class MissingSummaryLLM:
        def generate(self, prompt, max_tokens=1200):
            return json.dumps({
                "key_points": ["Some point"],
            })

    with pytest.raises(ValueError):
        SemanticEnricher(
            MissingSummaryLLM()
        ).enrich(
            document,
            hierarchy,
            passages,
        )


def test_json_code_fence_supported():

    response = """
    ```json
    {
        "summary": "A technical summary.",
        "key_points": ["Point one"]
    }
    ```
    """

    data = _extract_json(response)

    assert data["summary"] == "A technical summary."
    assert data["key_points"] == ["Point one"]


def test_missing_passage_owner_rejected(
    document,
    hierarchy,
):
    llm = FakeLLM()

    invalid_passage = Passage(
        passage_id="INVALID",
        document_id="SEM001",
        node_id="MISSING_NODE",
        original_text="Some evidence.",
        section_path=[],
        source_spans=[],
        order_index=0,
    )

    with pytest.raises(ValueError):
        SemanticEnricher(llm).enrich(
            document,
            hierarchy,
            [invalid_passage],
        )


def test_wrong_document_passage_rejected(
    document,
    hierarchy,
):
    llm = FakeLLM()

    invalid_passage = Passage(
        passage_id="INVALID",
        document_id="OTHER",
        node_id="SEM001::leaf1",
        original_text="Some evidence.",
        section_path=[],
        source_spans=[],
        order_index=0,
    )

    with pytest.raises(ValueError):
        SemanticEnricher(llm).enrich(
            document,
            hierarchy,
            [invalid_passage],
        )
