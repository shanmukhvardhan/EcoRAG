"""Tests for the EcoRAG in-memory document index."""

from copy import deepcopy
from dataclasses import replace

import pytest

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    BenchmarkSourceSpan,
    EmbeddingConfig,
    IndexManifest,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)

from ecorag.core.interfaces import (
    DocumentIndex,
    DocumentIndexWriter,
)

from ecorag.core.validation import (
    HierarchyValidationError,
    PassageValidationError,
    EmbeddingValidationError,
    ManifestValidationError,
)

from ecorag.storage.in_memory import (
    InMemoryDocumentIndex,
)


# ==============================================
# Test data
# ==============================================

def make_data(prefix="D001"):
    root_id = f"{prefix}:N0"
    leaf1_id = f"{prefix}:N1"
    leaf2_id = f"{prefix}:N2"

    document = Document(
        document_id=prefix,
        version="1",
        content_hash="synthetic-hash",
        root_id=root_id,
        title="Sample Paper",
        source_name="synthetic_paper",
        source_type=SourceType.SYNTHETIC,
        structure_case=StructureCase.B,
    )

    root = Node(
        node_id=root_id,
        document_id=prefix,
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title="Sample Paper",
        title_path=["Sample Paper"],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,

        # Deliberately reversed to test sorting.

        children_ids=[
            leaf2_id,
            leaf1_id,
        ],
    )

    leaf1 = Node(
        node_id=leaf1_id,
        document_id=prefix,
        parent_id=root_id,
        depth=1,
        heading_level=None,
        local_title="Training",
        title_path=[
            "Sample Paper",
            "Training",
        ],
        order_index=0,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
        summary="Model training.",
        key_points=["20 epochs"],
    )

    leaf2 = Node(
        node_id=leaf2_id,
        document_id=prefix,
        parent_id=root_id,
        depth=1,
        heading_level=None,
        local_title="Results",
        title_path=[
            "Sample Paper",
            "Results",
        ],
        order_index=1,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
        summary="Model evaluation.",
        key_points=["92% accuracy"],
    )

    texts = [
        "The model was trained for 20 epochs.",
        "The Adam optimizer was used.",
        "The model achieved 92% accuracy.",
    ]

    passage1 = Passage(
        passage_id=f"{prefix}:P1",
        document_id=prefix,
        node_id=leaf1_id,
        original_text=texts[0],
        section_path=["Sample Paper"],
        order_index=0,
        source_spans=[
            BenchmarkSourceSpan(
                source_unit_id=f"{prefix}:U1",
                char_start=0,
                char_end=len(texts[0]),
            )
        ],
    )

    passage2 = Passage(
        passage_id=f"{prefix}:P2",
        document_id=prefix,
        node_id=leaf1_id,
        original_text=texts[1],
        section_path=["Sample Paper"],
        order_index=1,
        source_spans=[
            BenchmarkSourceSpan(
                source_unit_id=f"{prefix}:U2",
                char_start=0,
                char_end=len(texts[1]),
            )
        ],
    )

    passage3 = Passage(
        passage_id=f"{prefix}:P3",
        document_id=prefix,
        node_id=leaf2_id,
        original_text=texts[2],
        section_path=["Sample Paper"],
        order_index=0,
        source_spans=[
            BenchmarkSourceSpan(
                source_unit_id=f"{prefix}:U3",
                char_start=0,
                char_end=len(texts[2]),
            )
        ],
    )

    config = EmbeddingConfig(
        model_name="synthetic-embedding",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version="node-semantic-v1",
    )

    manifest = IndexManifest(
        schema_version="1.0.0",
        document_id=prefix,
        document_version="1",
        embedding_config=config,
    )

    return {
        "document": document,
        "nodes": {
            root_id: root,
            leaf1_id: leaf1,
            leaf2_id: leaf2,
        },
        "passages": {
            passage2.passage_id: passage2,
            passage1.passage_id: passage1,
            passage3.passage_id: passage3,
        },
        "embeddings": {
            root_id: [0.8, 0.6, 0.0],
            leaf1_id: [1.0, 0.0, 0.0],
            leaf2_id: [0.0, 1.0, 0.0],
        },
        "manifest": manifest,
    }


def stage_data(index, data):
    index.add_document(
        data["document"]
    )

    for node in data["nodes"].values():
        index.add_node(node)

    for passage in data["passages"].values():
        index.add_passage(passage)

    for node_id, embedding in (
        data["embeddings"].items()
    ):
        index.add_embedding(
            node_id,
            embedding,
        )

    index.set_manifest(
        data["manifest"]
    )


@pytest.fixture
def sample_data():
    return make_data()


@pytest.fixture
def staged_index(sample_data):
    index = InMemoryDocumentIndex()

    stage_data(
        index,
        sample_data,
    )

    return index


@pytest.fixture
def committed_index(staged_index):
    staged_index.commit()

    return staged_index


# ==============================================
# Protocol tests
# ==============================================

def test_reader_protocol():
    index = InMemoryDocumentIndex()

    assert isinstance(
        index,
        DocumentIndex,
    )


def test_writer_protocol():
    index = InMemoryDocumentIndex()

    assert isinstance(
        index,
        DocumentIndexWriter,
    )


# ==============================================
# Read operations
# ==============================================

def test_get_document(committed_index):
    doc = committed_index.get_document(
        "D001"
    )

    assert doc.document_id == "D001"
    assert doc.title == "Sample Paper"


def test_get_root(committed_index):
    root = committed_index.get_root(
        "D001"
    )

    assert root.node_id == "D001:N0"
    assert root.parent_id is None


def test_get_node(committed_index):
    node = committed_index.get_node(
        "D001:N1"
    )

    assert node.local_title == "Training"


def test_get_children_sorted(committed_index):
    children = committed_index.get_children(
        "D001:N0"
    )

    assert [
        child.node_id for child in children
    ] == [
        "D001:N1",
        "D001:N2",
    ]


def test_leaf_has_no_children(committed_index):
    assert committed_index.get_children(
        "D001:N1"
    ) == []


def test_get_embedding(committed_index):
    assert committed_index.get_embedding(
        "D001:N1"
    ) == [1.0, 0.0, 0.0]


def test_get_passage(committed_index):
    passage = committed_index.get_passage(
        "D001:P1"
    )

    assert "20 epochs" in passage.original_text


def test_get_passages_sorted(committed_index):
    passages = (
        committed_index.get_passages_for_node(
            "D001:N1"
        )
    )

    assert [
        passage.passage_id
        for passage in passages
    ] == [
        "D001:P1",
        "D001:P2",
    ]


def test_internal_node_has_no_direct_passages(
    committed_index,
):
    assert (
        committed_index.get_passages_for_node(
            "D001:N0"
        )
        == []
    )


def test_preorder_traversal(committed_index):
    nodes = list(
        committed_index.iter_nodes("D001")
    )

    assert [
        node.node_id for node in nodes
    ] == [
        "D001:N0",
        "D001:N1",
        "D001:N2",
    ]


def test_get_embedding_config(committed_index):
    config = (
        committed_index.get_embedding_config(
            "D001"
        )
    )

    assert config.dimension == 3
    assert config.normalized is True


def test_get_manifest(committed_index):
    manifest = committed_index.get_manifest(
        "D001"
    )

    assert manifest.schema_version == "1.0.0"
    assert manifest.document_version == "1"


def test_list_document_ids(committed_index):
    assert committed_index.list_document_ids() == [
        "D001"
    ]


@pytest.mark.parametrize(
    "method_name",
    [
        "get_document",
        "get_root",
        "get_node",
        "get_children",
        "get_embedding",
        "get_passage",
        "get_passages_for_node",
        "get_embedding_config",
        "get_manifest",
    ],
)
def test_missing_identifier(
    committed_index,
    method_name,
):
    method = getattr(
        committed_index,
        method_name,
    )

    with pytest.raises(KeyError):
        method("MISSING")


def test_iter_unknown_document(committed_index):
    with pytest.raises(KeyError):
        list(
            committed_index.iter_nodes(
                "MISSING"
            )
        )


# ==============================================
# Staging and publication tests
# ==============================================

def test_staged_data_is_not_visible(staged_index):
    assert staged_index.list_document_ids() == []

    with pytest.raises(KeyError):
        staged_index.get_document("D001")


def test_validate_staged_index(staged_index):
    staged_index.validate("D001")


def test_commit_publishes_data(staged_index):
    staged_index.commit()

    assert staged_index.get_document(
        "D001"
    ).document_id == "D001"


def test_empty_commit():
    index = InMemoryDocumentIndex()

    index.commit()

    assert index.list_document_ids() == []


def test_repeated_commit(committed_index):
    before = committed_index.export_document(
        "D001"
    )

    committed_index.commit()

    assert (
        committed_index.export_document("D001")
        == before
    )


def test_rollback_discards_staged_data(staged_index):
    staged_index.rollback()
    staged_index.commit()

    assert staged_index.list_document_ids() == []


def test_rollback_preserves_committed_data(
    committed_index,
):
    stage_data(
        committed_index,
        make_data("D002"),
    )

    committed_index.rollback()

    assert committed_index.list_document_ids() == [
        "D001"
    ]


# ==============================================
# Duplicate and missing owner tests
# ==============================================

def test_duplicate_staged_document(
    staged_index,
    sample_data,
):
    with pytest.raises(ValueError):
        staged_index.add_document(
            sample_data["document"]
        )


def test_duplicate_committed_document(
    committed_index,
    sample_data,
):
    with pytest.raises(ValueError):
        committed_index.add_document(
            sample_data["document"]
        )


def test_duplicate_node(
    staged_index,
    sample_data,
):
    with pytest.raises(ValueError):
        staged_index.add_node(
            sample_data["nodes"]["D001:N1"]
        )


def test_duplicate_passage(
    staged_index,
    sample_data,
):
    with pytest.raises(ValueError):
        staged_index.add_passage(
            sample_data["passages"]["D001:P1"]
        )


def test_duplicate_embedding(staged_index):
    with pytest.raises(ValueError):
        staged_index.add_embedding(
            "D001:N1",
            [1.0, 0.0, 0.0],
        )


def test_node_requires_staged_document(sample_data):
    index = InMemoryDocumentIndex()

    with pytest.raises(KeyError):
        index.add_node(
            sample_data["nodes"]["D001:N1"]
        )


def test_passage_requires_staged_document(
    sample_data,
):
    index = InMemoryDocumentIndex()

    with pytest.raises(KeyError):
        index.add_passage(
            sample_data["passages"]["D001:P1"]
        )


def test_embedding_requires_staged_node():
    index = InMemoryDocumentIndex()

    with pytest.raises(KeyError):
        index.add_embedding(
            "MISSING",
            [1.0, 0.0, 0.0],
        )


# ==============================================
# Validation failure tests
# ==============================================

def test_missing_manifest(sample_data):
    index = InMemoryDocumentIndex()

    index.add_document(
        sample_data["document"]
    )

    with pytest.raises(ManifestValidationError):
        index.commit()


def test_invalid_hierarchy_rejected(sample_data):
    sample_data["nodes"][
        "D001:N0"
    ].children_ids.append("MISSING")

    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    with pytest.raises(HierarchyValidationError):
        index.commit()

    assert index.list_document_ids() == []


def test_invalid_passage_rejected(sample_data):
    sample_data["passages"][
        "D001:P1"
    ].node_id = "MISSING"

    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    with pytest.raises(PassageValidationError):
        index.commit()


def test_invalid_embedding_rejected(sample_data):
    sample_data["embeddings"][
        "D001:N1"
    ] = [1.0, 0.0]

    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    with pytest.raises(EmbeddingValidationError):
        index.commit()


def test_missing_embedding_rejected(sample_data):
    sample_data["embeddings"].pop(
        "D001:N1"
    )

    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    with pytest.raises(EmbeddingValidationError):
        index.commit()


def test_stale_manifest_rejected(sample_data):
    sample_data["manifest"].document_version = "2"

    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    with pytest.raises(ManifestValidationError):
        index.commit()


def test_configuration_mismatch(staged_index):
    config = EmbeddingConfig(
        model_name="another-model",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version="node-semantic-v1",
    )

    with pytest.raises(EmbeddingValidationError):
        staged_index.set_embedding_config(
            "D001",
            config,
        )


def test_matching_configuration(staged_index):
    config = make_data()[
        "manifest"
    ].embedding_config

    staged_index.set_embedding_config(
        "D001",
        config,
    )

    staged_index.commit()

    assert (
        staged_index.get_embedding_config("D001")
        == config
    )


# ==============================================
# Mutation isolation tests
# ==============================================

def test_document_copy_independence(
    committed_index,
):
    document = committed_index.get_document(
        "D001"
    )

    document.title = "Changed"

    assert committed_index.get_document(
        "D001"
    ).title == "Sample Paper"


def test_node_copy_independence(committed_index):
    root = committed_index.get_root("D001")

    root.children_ids.clear()

    assert len(
        committed_index.get_children("D001:N0")
    ) == 2


def test_child_copy_independence(committed_index):
    children = committed_index.get_children(
        "D001:N0"
    )

    children[0].local_title = "Changed"

    assert committed_index.get_node(
        "D001:N1"
    ).local_title == "Training"


def test_passage_copy_independence(
    committed_index,
):
    passage = committed_index.get_passage(
        "D001:P1"
    )

    passage.original_text = "Changed"
    passage.source_spans[0].char_start = 99

    restored = committed_index.get_passage(
        "D001:P1"
    )

    assert "20 epochs" in restored.original_text

    assert restored.source_spans[0].char_start == 0


def test_embedding_copy_independence(
    committed_index,
):
    vector = committed_index.get_embedding(
        "D001:N1"
    )

    vector[0] = 999.0

    assert committed_index.get_embedding(
        "D001:N1"
    ) == [1.0, 0.0, 0.0]


def test_manifest_copy_independence(
    committed_index,
):
    manifest = committed_index.get_manifest(
        "D001"
    )

    manifest.embedding_config.dimension = 999

    assert (
        committed_index
        .get_embedding_config("D001")
        .dimension
        == 3
    )


def test_configuration_copy_independence(
    committed_index,
):
    config = committed_index.get_embedding_config(
        "D001"
    )

    config.dimension = 999

    assert (
        committed_index
        .get_embedding_config("D001")
        .dimension
        == 3
    )


def test_inserted_data_is_detached(sample_data):
    index = InMemoryDocumentIndex()

    stage_data(index, sample_data)

    sample_data["document"].title = "Changed"

    sample_data["nodes"][
        "D001:N0"
    ].children_ids.clear()

    sample_data["embeddings"][
        "D001:N1"
    ][0] = 999.0

    index.commit()

    assert index.get_document(
        "D001"
    ).title == "Sample Paper"

    assert len(
        index.get_children("D001:N0")
    ) == 2

    assert index.get_embedding(
        "D001:N1"
    ) == [1.0, 0.0, 0.0]


def test_export_is_detached(committed_index):
    data = committed_index.export_document(
        "D001"
    )

    data["nodes"]["D001:N0"].children_ids.clear()

    assert len(
        committed_index.get_children("D001:N0")
    ) == 2


# ==============================================
# Multiple document tests
# ==============================================

def test_multiple_documents():
    index = InMemoryDocumentIndex()

    stage_data(index, make_data("D001"))
    stage_data(index, make_data("D002"))

    index.commit()

    assert index.list_document_ids() == [
        "D001",
        "D002",
    ]


def test_document_traversal_isolation():
    index = InMemoryDocumentIndex()

    stage_data(index, make_data("D001"))
    stage_data(index, make_data("D002"))

    index.commit()

    nodes = list(
        index.iter_nodes("D002")
    )

    assert len(nodes) == 3

    assert all(
        node.document_id == "D002"
        for node in nodes
    )


def test_document_export_isolation():
    index = InMemoryDocumentIndex()

    stage_data(index, make_data("D001"))
    stage_data(index, make_data("D002"))

    index.commit()

    data = index.export_document("D002")

    assert len(data["nodes"]) == 3
    assert len(data["passages"]) == 3
    assert len(data["embeddings"]) == 3

    assert all(
        node.document_id == "D002"
        for node in data["nodes"].values()
    )


def test_failed_commit_preserves_existing_index(
    committed_index,
):
    before = committed_index.export_document(
        "D001"
    )

    invalid_data = make_data("D002")

    invalid_data["embeddings"][
        "D002:N1"
    ] = [1.0, 0.0]

    stage_data(
        committed_index,
        invalid_data,
    )

    with pytest.raises(EmbeddingValidationError):
        committed_index.commit()

    assert committed_index.list_document_ids() == [
        "D001"
    ]

    assert (
        committed_index.export_document("D001")
        == before
    )


def test_multi_document_commit_is_all_or_nothing():
    index = InMemoryDocumentIndex()

    valid_data = make_data("D001")
    invalid_data = make_data("D002")

    invalid_data["embeddings"][
        "D002:N1"
    ] = [1.0]

    stage_data(index, valid_data)
    stage_data(index, invalid_data)

    with pytest.raises(EmbeddingValidationError):
        index.commit()

    assert index.list_document_ids() == []


def test_failed_commit_can_be_rolled_back():
    index = InMemoryDocumentIndex()

    invalid_data = make_data("D001")

    invalid_data["embeddings"][
        "D001:N1"
    ] = []

    stage_data(index, invalid_data)

    with pytest.raises(EmbeddingValidationError):
        index.commit()

    index.rollback()

    stage_data(
        index,
        make_data("D001"),
    )

    index.commit()

    assert index.list_document_ids() == [
        "D001"
    ]


def test_cross_document_node_id_collision(
    committed_index,
):
    other_data = make_data("D002")

    committed_index.add_document(
        other_data["document"]
    )

    duplicate = replace(
        other_data["nodes"]["D002:N1"],
        node_id="D001:N1",
    )

    with pytest.raises(ValueError):
        committed_index.add_node(duplicate)


# ==============================================
# Serialization integration tests
# ==============================================

def test_export_document(
    committed_index,
    sample_data,
):
    assert (
        committed_index.export_document("D001")
        == sample_data
    )


def test_json_save_and_load(
    committed_index,
    tmp_path,
):
    path = tmp_path / "index.json"

    committed_index.save_json(
        "D001",
        path,
    )

    restored = (
        InMemoryDocumentIndex.from_json(path)
    )

    assert (
        restored.export_document("D001")
        == committed_index.export_document("D001")
    )

    assert isinstance(
        restored,
        DocumentIndex,
    )


def test_loaded_index_traversal(
    committed_index,
    tmp_path,
):
    path = tmp_path / "index.json"

    committed_index.save_json(
        "D001",
        path,
    )

    restored = (
        InMemoryDocumentIndex.from_json(path)
    )

    assert [
        node.node_id
        for node in restored.iter_nodes("D001")
    ] == [
        "D001:N0",
        "D001:N1",
        "D001:N2",
    ]


def test_staged_document_cannot_be_exported(
    staged_index,
):
    with pytest.raises(KeyError):
        staged_index.export_document("D001")


def test_missing_json_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        InMemoryDocumentIndex.from_json(
            tmp_path / "missing.json"
        )
