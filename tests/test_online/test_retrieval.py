
import pytest

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.retrieval import HierarchicalRetriever


def test_focused_methodology_retrieval(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs?",
    )

    assert [
        item.passage.passage_id
        for item in result.passages
    ] == ["P1"]

    assert "N1" in result.selected_node_ids
    assert "N2" in result.pruned_branch_ids
    assert "N3" in result.pruned_branch_ids


def test_focused_results_retrieval(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "What accuracy was achieved?",
    )

    assert [
        item.passage.passage_id
        for item in result.passages
    ] == ["P2"]


def test_combined_reference_retrieval(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs and what accuracy?",
    )

    passage_ids = {
        item.passage.passage_id
        for item in result.passages
    }

    assert passage_ids == {"P1", "P2"}

    assert "N3" in result.pruned_branch_ids


def test_bounded_retrieval_records_missing_branch(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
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

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs and what accuracy?",
    )

    assert [
        item.passage.passage_id
        for item in result.passages
    ] == ["P1"]

    assert "N2" in result.pruned_branch_ids

    root_trace = result.traces[0]

    assert root_trace.parent_id == "N0"

    assert root_trace.selected_ids == ["N1"]

    assert "N2" in root_trace.pruned_ids

    assert root_trace.candidate_scores["N2"] == (
        pytest.approx(0.6)
    )


def test_depth_limit(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
        RetrievalConfig(max_depth=1),
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs?",
    )

    assert result.passages == []

    assert "N1" in result.depth_limited_node_ids

    assert len(result.fallback_nodes) > 0


def test_root_depth_limit(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
        RetrievalConfig(max_depth=0),
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs?",
    )

    assert result.selected_node_ids == ["N0"]

    assert result.depth_limited_node_ids == ["N0"]

    assert result.similarity_evaluations == 1

    assert result.passages == []


def test_leaf_result_limit(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
        RetrievalConfig(
            max_results=1,
            cap_leaf_results=True,
        ),
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs and what accuracy?",
    )

    assert len(result.leaf_matches) == 1
    assert len(result.passages) == 1

    assert result.result_limited_leaf_ids == ["N5"]


def test_original_evidence_preserved(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs?",
    )

    passage = result.passages[0].passage

    assert passage.original_text == (
        "The model was trained for 20 epochs."
    )

    assert len(passage.source_spans) > 0


def test_similarity_evaluation_count(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    result = retriever.retrieve(
        synthetic_document_id,
        "How many epochs?",
    )

    # Root + three siblings + selected branch's leaf.
    assert result.similarity_evaluations == 5


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_empty_query(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
    query,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    with pytest.raises(ValueError):

        retriever.retrieve(
            synthetic_document_id,
            query,
        )


def test_unknown_document(
    synthetic_index,
    synthetic_embedding_model,
):

    retriever = HierarchicalRetriever(
        synthetic_index,
        synthetic_embedding_model,
    )

    with pytest.raises(KeyError):

        retriever.retrieve(
            "UNKNOWN_DOCUMENT",
            "How many epochs?",
        )
