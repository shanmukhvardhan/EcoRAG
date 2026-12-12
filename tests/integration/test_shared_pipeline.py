"""Integration tests for the EcoRAG shared foundation.

These tests verify shared contracts and index behaviour.

They do not establish the effectiveness of hierarchical
retrieval, evidence assessment or targeted expansion.
"""

import hashlib
import math

from copy import deepcopy

import pytest

from ecorag.core.schemas import (
    BenchmarkSourceSpan,
    NodeType,
    SourceType,
)

from ecorag.core.interfaces import (
    DocumentIndex,
    DocumentIndexWriter,
    EmbeddingModel,
)

from ecorag.core.validation import (
    EmbeddingValidationError,
    HierarchyValidationError,
    PassageValidationError,
    validate_document_index,
    validate_embedding,
    validate_embedding_compatibility,
)

from ecorag.core.serialization import (
    index_to_dict,
    index_from_dict,
    index_to_json,
    index_from_json,
)

from ecorag.storage.in_memory import (
    InMemoryDocumentIndex,
)

from scripts.generate_synthetic_fixture import (
    build_synthetic_data,
)


# ==============================================
# Fixture integrity
# ==============================================

def test_fixture_exists(synthetic_fixture_path):
    assert synthetic_fixture_path.is_file()


def test_fixture_matches_generator(synthetic_data):
    generated = build_synthetic_data()

    assert generated == synthetic_data


def test_fixture_generation_is_deterministic():
    first = build_synthetic_data()
    second = build_synthetic_data()

    assert index_to_json(**first) == index_to_json(
        **second
    )


def test_complete_fixture_validation(synthetic_data):
    validate_document_index(**synthetic_data)


def test_fixture_document_identity(synthetic_data):
    document = synthetic_data["document"]

    assert document.document_id == "SYN001"
    assert document.root_id == "N0"
    assert document.source_type is SourceType.SYNTHETIC


def test_fixture_content_hash(
    synthetic_data,
    synthetic_source_units,
):
    text = "\n\n".join(
        synthetic_source_units.values()
    )

    expected = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    assert (
        synthetic_data["document"].content_hash
        == expected
    )


def test_fixture_record_counts(synthetic_data):
    assert len(synthetic_data["nodes"]) == 7
    assert len(synthetic_data["passages"]) == 3
    assert len(synthetic_data["embeddings"]) == 7


def test_fixture_node_types(synthetic_data):
    nodes = synthetic_data["nodes"]

    roots = [
        node for node in nodes.values()
        if node.node_type is NodeType.ROOT
    ]

    sections = [
        node for node in nodes.values()
        if node.node_type is NodeType.SECTION
    ]

    leaves = [
        node for node in nodes.values()
        if node.is_leaf
    ]

    assert len(roots) == 1
    assert len(sections) == 3
    assert len(leaves) == 3


# ==============================================
# Shared Protocol integration
# ==============================================

def test_index_satisfies_reader_protocol(
    synthetic_index,
):
    assert isinstance(
        synthetic_index,
        DocumentIndex,
    )


def test_index_satisfies_writer_protocol(
    synthetic_index,
):
    assert isinstance(
        synthetic_index,
        DocumentIndexWriter,
    )


def test_model_satisfies_embedding_protocol(
    synthetic_embedding_model,
):
    assert isinstance(
        synthetic_embedding_model,
        EmbeddingModel,
    )


def test_model_index_compatibility(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):
    stored_config = (
        synthetic_index.get_embedding_config(
            synthetic_document_id
        )
    )

    validate_embedding_compatibility(
        stored_config,
        synthetic_embedding_model.config,
    )


def test_incompatible_model_is_rejected(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):
    stored_config = (
        synthetic_index.get_embedding_config(
            synthetic_document_id
        )
    )

    incompatible_config = deepcopy(
        synthetic_embedding_model.config
    )

    incompatible_config.model_revision = "v2"

    with pytest.raises(EmbeddingValidationError):
        validate_embedding_compatibility(
            stored_config,
            incompatible_config,
        )


# ==============================================
# Hierarchy traversal
# ==============================================

def test_root_children(
    synthetic_index,
    synthetic_document_id,
):
    root = synthetic_index.get_root(
        synthetic_document_id
    )

    children = synthetic_index.get_children(
        root.node_id
    )

    assert root.node_id == "N0"

    assert [
        node.node_id for node in children
    ] == ["N1", "N2", "N3"]


def test_complete_preorder_traversal(
    synthetic_index,
    synthetic_document_id,
):
    nodes = list(
        synthetic_index.iter_nodes(
            synthetic_document_id
        )
    )

    assert [
        node.node_id for node in nodes
    ] == [
        "N0",
        "N1",
        "N4",
        "N2",
        "N5",
        "N3",
        "N6",
    ]


@pytest.mark.parametrize(
    "section_id,leaf_id",
    [
        ("N1", "N4"),
        ("N2", "N5"),
        ("N3", "N6"),
    ],
)
def test_section_leaf_relationship(
    synthetic_index,
    section_id,
    leaf_id,
):
    section = synthetic_index.get_node(
        section_id
    )

    leaf = synthetic_index.get_node(
        leaf_id
    )

    assert leaf.parent_id == section.node_id

    assert leaf.depth == section.depth + 1

    assert leaf.title_path == (
        section.title_path + [leaf.local_title]
    )

    assert section.children_ids == [leaf_id]


def test_all_parent_child_links(
    synthetic_index,
    synthetic_document_id,
):
    for parent in synthetic_index.iter_nodes(
        synthetic_document_id
    ):
        for child in synthetic_index.get_children(
            parent.node_id
        ):
            assert child.parent_id == parent.node_id


# ==============================================
# Evidence and provenance
# ==============================================

@pytest.mark.parametrize(
    "node_id,passage_id,expected_text",
    [
        ("N4", "P1", "20 epochs"),
        ("N5", "P2", "92% accuracy"),
        ("N6", "P3", "small dataset"),
    ],
)
def test_leaf_evidence_ownership(
    synthetic_index,
    node_id,
    passage_id,
    expected_text,
):
    passages = (
        synthetic_index.get_passages_for_node(
            node_id
        )
    )

    assert len(passages) == 1
    assert passages[0].passage_id == passage_id

    assert (
        expected_text
        in passages[0].original_text
    )


@pytest.mark.parametrize(
    "node_id",
    ["N0", "N1", "N2", "N3"],
)
def test_internal_nodes_do_not_own_passages(
    synthetic_index,
    node_id,
):
    assert (
        synthetic_index.get_passages_for_node(
            node_id
        )
        == []
    )


@pytest.mark.parametrize(
    "passage_id",
    ["P1", "P2", "P3"],
)
def test_source_span_exact_reconstruction(
    synthetic_index,
    synthetic_source_units,
    passage_id,
):
    passage = synthetic_index.get_passage(
        passage_id
    )

    reconstructed_parts = []

    for span in passage.source_spans:
        assert isinstance(
            span,
            BenchmarkSourceSpan,
        )

        source_text = synthetic_source_units[
            span.source_unit_id
        ]

        assert (
            0 <= span.char_start
            < span.char_end
            <= len(source_text)
        )

        reconstructed_parts.append(
            source_text[
                span.char_start:span.char_end
            ]
        )

    reconstructed = "".join(
        reconstructed_parts
    )

    assert reconstructed == passage.original_text


@pytest.mark.parametrize(
    "passage_id",
    ["P1", "P2", "P3"],
)
def test_passage_section_path(
    synthetic_index,
    passage_id,
):
    passage = synthetic_index.get_passage(
        passage_id
    )

    owner = synthetic_index.get_node(
        passage.node_id
    )

    assert passage.section_path == (
        owner.title_path[:-1]
    )


def test_expected_evidence_labels_are_valid(
    synthetic_index,
    synthetic_question_cases,
):
    for case in synthetic_question_cases:
        for passage_id in case[
            "required_passage_ids"
        ]:
            passage = synthetic_index.get_passage(
                passage_id
            )

            assert passage.original_text


# ==============================================
# Embedding integration
# ==============================================

def test_every_node_has_valid_embedding(
    synthetic_index,
    synthetic_document_id,
):
    config = synthetic_index.get_embedding_config(
        synthetic_document_id
    )

    for node in synthetic_index.iter_nodes(
        synthetic_document_id
    ):
        vector = synthetic_index.get_embedding(
            node.node_id
        )

        validate_embedding(vector, config)


def test_query_embeddings_are_compatible(
    synthetic_embedding_model,
    synthetic_question_cases,
):
    for case in synthetic_question_cases:
        vector = (
            synthetic_embedding_model.embed_query(
                case["question"]
            )
        )

        validate_embedding(
            vector,
            synthetic_embedding_model.config,
        )


def test_batch_embedding_order(
    synthetic_embedding_model,
):
    vectors = (
        synthetic_embedding_model.embed_documents(
            [
                "Results",
                "Limitations",
                "Methodology",
            ]
        )
    )

    assert vectors == [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ]


# ==============================================
# Controlled missing-evidence scenario
# ==============================================

def test_synthetic_missing_evidence_setup(
    synthetic_index,
    synthetic_embedding_model,
):
    """Verify fixture geometry, not a retrieval algorithm."""

    query = (
        "How many epochs and what accuracy?"
    )

    query_vector = (
        synthetic_embedding_model.embed_query(
            query
        )
    )

    scores = {}

    for section in synthetic_index.get_children(
        "N0"
    ):
        vector = synthetic_index.get_embedding(
            section.node_id
        )

        # All fixture vectors are unit normalized.
        # Their dot product equals cosine similarity.

        scores[section.node_id] = sum(
            a * b
            for a, b in zip(
                query_vector,
                vector,
            )
        )

    assert math.isclose(scores["N1"], 0.8)
    assert math.isclose(scores["N2"], 0.6)
    assert math.isclose(scores["N3"], 0.0)

    # Fixed threshold used only to construct a
    # controlled missing-evidence test scenario.

    selected = {
        node_id
        for node_id, score in scores.items()
        if score >= 0.7
    }

    assert selected == {"N1"}

    available_passages = set()

    for section_id in selected:
        for leaf in synthetic_index.get_children(
            section_id
        ):
            for passage in (
                synthetic_index.get_passages_for_node(
                    leaf.node_id
                )
            ):
                available_passages.add(
                    passage.passage_id
                )

    required_passages = {"P1", "P2"}

    assert available_passages == {"P1"}

    assert (
        required_passages - available_passages
        == {"P2"}
    )


def test_synthetic_focused_query_geometry(
    synthetic_index,
    synthetic_embedding_model,
):
    focused_query = "What accuracy was achieved?"

    query_vector = (
        synthetic_embedding_model.embed_query(
            focused_query
        )
    )

    scores = {}

    for node_id in ("N2", "N3"):
        vector = synthetic_index.get_embedding(
            node_id
        )

        scores[node_id] = sum(
            a * b
            for a, b in zip(
                query_vector,
                vector,
            )
        )

    assert math.isclose(scores["N2"], 1.0)
    assert math.isclose(scores["N3"], 0.0)

    assert max(scores, key=scores.get) == "N2"

    passages = synthetic_index.get_passages_for_node(
        "N5"
    )

    assert {
        passage.passage_id
        for passage in passages
    } == {"P2"}


# ==============================================
# Serialization and storage integration
# ==============================================

def test_dictionary_round_trip(synthetic_data):
    restored = index_from_dict(
        index_to_dict(**synthetic_data)
    )

    assert restored == synthetic_data


def test_json_round_trip(synthetic_data):
    restored = index_from_json(
        index_to_json(**synthetic_data)
    )

    assert restored == synthetic_data


def test_index_export_matches_fixture(
    synthetic_index,
    synthetic_data,
    synthetic_document_id,
):
    exported = synthetic_index.export_document(
        synthetic_document_id
    )

    assert exported == synthetic_data


def test_save_reload_integration(
    synthetic_index,
    synthetic_document_id,
    tmp_path,
):
    output = tmp_path / "synthetic_copy.json"

    synthetic_index.save_json(
        synthetic_document_id,
        output,
    )

    restored = InMemoryDocumentIndex.from_json(
        output
    )

    assert (
        restored.export_document(
            synthetic_document_id
        )
        == synthetic_index.export_document(
            synthetic_document_id
        )
    )


def test_writer_to_reader_integration(
    synthetic_data,
):
    index = InMemoryDocumentIndex()

    writer: DocumentIndexWriter = index

    document = synthetic_data["document"]

    writer.add_document(document)

    for node in synthetic_data["nodes"].values():
        writer.add_node(node)

    for passage in (
        synthetic_data["passages"].values()
    ):
        writer.add_passage(passage)

    for node_id, embedding in (
        synthetic_data["embeddings"].items()
    ):
        writer.add_embedding(
            node_id,
            embedding,
        )

    manifest = synthetic_data["manifest"]

    writer.set_embedding_config(
        document.document_id,
        manifest.embedding_config,
    )

    writer.set_manifest(manifest)

    reader: DocumentIndex = index

    with pytest.raises(KeyError):
        reader.get_root(document.document_id)

    writer.validate(document.document_id)
    writer.commit()

    assert reader.get_root(
        document.document_id
    ).node_id == "N0"

    assert reader.get_passage(
        "P2"
    ).original_text == (
        "The model achieved 92% accuracy."
    )


# ==============================================
# Invalid index integration
# ==============================================

def test_corrupted_hierarchy_is_rejected(
    synthetic_data,
):
    synthetic_data["nodes"][
        "N1"
    ].children_ids.append("MISSING")

    with pytest.raises(HierarchyValidationError):
        validate_document_index(
            **synthetic_data
        )


def test_corrupted_evidence_is_rejected(
    synthetic_data,
):
    synthetic_data["passages"][
        "P2"
    ].node_id = "N2"

    with pytest.raises(PassageValidationError):
        validate_document_index(
            **synthetic_data
        )


def test_corrupted_embedding_is_rejected(
    synthetic_data,
):
    synthetic_data["embeddings"][
        "N5"
    ] = [1.0]

    with pytest.raises(EmbeddingValidationError):
        validate_document_index(
            **synthetic_data
        )


def test_reader_mutation_does_not_corrupt_index(
    synthetic_index,
    synthetic_document_id,
):
    before = synthetic_index.export_document(
        synthetic_document_id
    )

    node = synthetic_index.get_node("N0")
    node.children_ids.clear()

    passage = synthetic_index.get_passage("P1")
    passage.original_text = "Corrupted text"

    vector = synthetic_index.get_embedding("N4")
    vector[0] = 999.0

    after = synthetic_index.export_document(
        synthetic_document_id
    )

    assert after == before
