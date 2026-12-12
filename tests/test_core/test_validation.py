"""Automated tests for EcoRAG index validation."""

from copy import deepcopy
from dataclasses import replace

import pytest

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    PDFSourceSpan,
    BenchmarkSourceSpan,
    EmbeddingConfig,
    IndexManifest,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)

from ecorag.core.validation import (
    ValidationError,
    DocumentValidationError,
    HierarchyValidationError,
    PassageValidationError,
    SourceSpanValidationError,
    EmbeddingValidationError,
    ManifestValidationError,
    validate_document,
    validate_node,
    validate_hierarchy,
    validate_source_span,
    validate_passage,
    validate_passages,
    validate_embedding_config,
    validate_embedding,
    validate_embeddings,
    validate_embedding_compatibility,
    validate_manifest,
    validate_document_index,
)


# ==================================================
# Test fixture
# ==================================================

@pytest.fixture
def sample_index():
    document = Document(
        document_id="D001",
        version="1",
        content_hash="synthetic-hash",
        root_id="N0",
        title="Sample Paper",
        source_name="synthetic_paper",
        source_type=SourceType.SYNTHETIC,
        structure_case=StructureCase.B,
    )

    root = Node(
        node_id="N0",
        document_id="D001",
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title="Sample Paper",
        title_path=["Sample Paper"],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
        children_ids=["N1"],
    )

    section = Node(
        node_id="N1",
        document_id="D001",
        parent_id="N0",
        depth=1,
        heading_level=1,
        local_title="Methodology",
        title_path=[
            "Sample Paper",
            "Methodology",
        ],
        order_index=0,
        node_type=NodeType.SECTION,
        structure_origin=StructureOrigin.EXPLICIT,
        children_ids=["N2"],
    )

    leaf = Node(
        node_id="N2",
        document_id="D001",
        parent_id="N1",
        depth=2,
        heading_level=None,
        local_title="Training chunk",
        title_path=[
            "Sample Paper",
            "Methodology",
            "Training chunk",
        ],
        order_index=0,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
        summary="Model training.",
        key_points=["20 epochs"],
    )

    text = "The model was trained for 20 epochs."

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N2",
        original_text=text,
        section_path=[
            "Sample Paper",
            "Methodology",
        ],
        source_spans=[
            BenchmarkSourceSpan(
                source_unit_id="UNIT001",
                char_start=0,
                char_end=len(text),
            )
        ],
        order_index=0,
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
        document_id="D001",
        document_version="1",
        embedding_config=config,
    )

    return {
        "document": document,
        "nodes": {
            "N0": root,
            "N1": section,
            "N2": leaf,
        },
        "passages": {
            "P1": passage,
        },
        "embeddings": {
            "N0": [1.0, 0.0, 0.0],
            "N1": [0.8, 0.6, 0.0],
            "N2": [1.0, 0.0, 0.0],
        },
        "manifest": manifest,
    }


# ==================================================
# Exception tests
# ==================================================

def test_validation_error_base():
    assert issubclass(ValidationError, ValueError)


@pytest.mark.parametrize(
    "error_class",
    [
        DocumentValidationError,
        HierarchyValidationError,
        PassageValidationError,
        SourceSpanValidationError,
        EmbeddingValidationError,
        ManifestValidationError,
    ],
)
def test_exception_inheritance(error_class):
    assert issubclass(error_class, ValidationError)


# ==================================================
# Document tests
# ==================================================

def test_valid_document(sample_index):
    validate_document(sample_index["document"])


@pytest.mark.parametrize(
    "field",
    [
        "document_id",
        "version",
        "content_hash",
        "root_id",
        "title",
        "source_name",
    ],
)
def test_empty_document_fields(sample_index, field):
    doc = sample_index["document"]

    setattr(doc, field, " ")

    with pytest.raises(DocumentValidationError):
        validate_document(doc)


@pytest.mark.parametrize(
    "page_count",
    [0, -1, True, "10"],
)
def test_invalid_page_count(sample_index, page_count):
    doc = sample_index["document"]

    doc.page_count = page_count

    with pytest.raises(DocumentValidationError):
        validate_document(doc)


def test_pdf_requires_page_count(sample_index):
    doc = sample_index["document"]

    doc.source_type = SourceType.PDF

    with pytest.raises(DocumentValidationError):
        validate_document(doc)


def test_invalid_document_source_type(sample_index):
    doc = sample_index["document"]

    doc.source_type = "pdf"

    with pytest.raises(DocumentValidationError):
        validate_document(doc)


# ==================================================
# Node tests
# ==================================================

def test_valid_node(sample_index):
    validate_node(sample_index["nodes"]["N2"])


@pytest.mark.parametrize("depth", [-1, True, "2"])
def test_invalid_node_depth(sample_index, depth):
    node = sample_index["nodes"]["N2"]

    node.depth = depth

    with pytest.raises(HierarchyValidationError):
        validate_node(node)


def test_duplicate_children(sample_index):
    node = sample_index["nodes"]["N0"]

    node.children_ids.append("N1")

    with pytest.raises(HierarchyValidationError):
        validate_node(node)


def test_self_referencing_node(sample_index):
    node = sample_index["nodes"]["N1"]

    node.children_ids.append("N1")

    with pytest.raises(HierarchyValidationError):
        validate_node(node)


def test_invalid_node_title_path(sample_index):
    node = sample_index["nodes"]["N2"]

    node.title_path = ["Incorrect title"]

    with pytest.raises(HierarchyValidationError):
        validate_node(node)


def test_content_chunk_cannot_have_children(sample_index):
    node = sample_index["nodes"]["N2"]

    node.children_ids = ["N3"]

    with pytest.raises(HierarchyValidationError):
        validate_node(node)


# ==================================================
# Hierarchy tests
# ==================================================

def test_valid_hierarchy(sample_index):
    validate_hierarchy(
        sample_index["document"],
        sample_index["nodes"],
    )


def test_empty_hierarchy(sample_index):
    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            {},
        )


def test_missing_root(sample_index):
    doc = sample_index["document"]
    doc.root_id = "MISSING"

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            doc,
            sample_index["nodes"],
        )


def test_missing_child(sample_index):
    nodes = sample_index["nodes"]

    nodes["N1"].children_ids.append("MISSING")

    with pytest.raises(
        HierarchyValidationError,
        match="missing child",
    ):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_parent_child_mismatch(sample_index):
    nodes = sample_index["nodes"]

    nodes["N2"].parent_id = "N0"

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_missing_reverse_child_reference(sample_index):
    nodes = sample_index["nodes"]

    nodes["N1"].children_ids = []

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_cross_document_node(sample_index):
    nodes = sample_index["nodes"]

    nodes["N2"].document_id = "D002"

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_node_mapping_key_mismatch(sample_index):
    nodes = sample_index["nodes"]

    nodes["WRONG"] = nodes.pop("N2")

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_multiple_roots(sample_index):
    nodes = sample_index["nodes"]

    nodes["N3"] = replace(
        nodes["N0"],
        node_id="N3",
        children_ids=[],
    )

    with pytest.raises(HierarchyValidationError):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_invalid_depth_relationship(sample_index):
    nodes = sample_index["nodes"]

    nodes["N2"].depth = 5

    with pytest.raises(
        HierarchyValidationError,
        match="Invalid depth",
    ):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_invalid_title_path_relationship(sample_index):
    nodes = sample_index["nodes"]

    nodes["N2"].title_path = [
        "Incorrect parent",
        "Training chunk",
    ]

    with pytest.raises(
        HierarchyValidationError,
        match="Invalid title path",
    ):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_duplicate_sibling_order(sample_index):
    nodes = sample_index["nodes"]

    nodes["N3"] = replace(
        nodes["N2"],
        node_id="N3",
    )

    nodes["N1"].children_ids.append("N3")

    with pytest.raises(
        HierarchyValidationError,
        match="Duplicate sibling order",
    ):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


def test_disconnected_cycle(sample_index):
    nodes = sample_index["nodes"]

    nodes["N0"].children_ids = []

    nodes["N1"].parent_id = "N2"

    nodes["N2"].node_type = NodeType.SECTION
    nodes["N2"].children_ids = ["N1"]

    with pytest.raises(
        HierarchyValidationError,
        match="Cycle detected",
    ):
        validate_hierarchy(
            sample_index["document"],
            nodes,
        )


# ==================================================
# SourceSpan tests
# ==================================================

def make_pdf_span():
    return PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
        bbox=(10.0, 20.0, 100.0, 40.0),
    )


def test_valid_pdf_span():
    validate_source_span(make_pdf_span())


def test_valid_benchmark_span():
    span = BenchmarkSourceSpan(
        source_unit_id="UNIT001",
        char_start=0,
        char_end=10,
    )

    validate_source_span(span)


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_index", -1),
        ("page_index", True),
        ("char_start", -1),
        ("char_end", 0),
        ("char_end", -1),
        ("block_id", ""),
        ("bbox", (100.0, 20.0, 10.0, 40.0)),
        ("bbox", (0.0, 0.0, float("nan"), 10.0)),
        ("bbox", (0.0, 1.0)),
    ],
)
def test_invalid_pdf_span(field, value):
    span = make_pdf_span()

    setattr(span, field, value)

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(span)


def test_pdf_page_out_of_bounds(sample_index):
    doc = sample_index["document"]

    doc.source_type = SourceType.PDF
    doc.page_count = 1

    span = make_pdf_span()
    span.page_index = 1

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(span, doc)


def test_source_type_mismatch(sample_index):
    doc = sample_index["document"]

    doc.source_type = SourceType.BENCHMARK

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(make_pdf_span(), doc)


def test_invalid_benchmark_identifier():
    span = BenchmarkSourceSpan(
        source_unit_id="",
        char_start=0,
        char_end=10,
    )

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(span)


def test_invalid_span_discriminator():
    span = make_pdf_span()

    span.source_type = SourceType.BENCHMARK

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(span)


# ==================================================
# Passage tests
# ==================================================

def test_valid_passage(sample_index):
    validate_passage(
        sample_index["passages"]["P1"],
        sample_index["document"],
        sample_index["nodes"],
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("passage_id", ""),
        ("original_text", ""),
        ("node_id", "MISSING"),
        ("node_id", "N1"),
        ("document_id", "D002"),
        ("source_spans", []),
        ("order_index", -1),
        ("section_path", []),
        ("section_path", ["Wrong Section"]),
        ("normalized_text", ""),
    ],
)
def test_invalid_passage(sample_index, field, value):
    passage = sample_index["passages"]["P1"]

    setattr(passage, field, value)

    with pytest.raises(PassageValidationError):
        validate_passage(
            passage,
            sample_index["document"],
            sample_index["nodes"],
        )


def test_invalid_passage_source_span(sample_index):
    passage = sample_index["passages"]["P1"]

    passage.source_spans[0].char_start = -1

    with pytest.raises(SourceSpanValidationError):
        validate_passage(
            passage,
            sample_index["document"],
            sample_index["nodes"],
        )


def test_duplicate_passage_order(sample_index):
    passages = sample_index["passages"]

    passages["P2"] = replace(
        passages["P1"],
        passage_id="P2",
    )

    with pytest.raises(PassageValidationError):
        validate_passages(
            sample_index["document"],
            sample_index["nodes"],
            passages,
        )


def test_leaf_without_evidence(sample_index):
    with pytest.raises(
        PassageValidationError,
        match="no evidence passages",
    ):
        validate_passages(
            sample_index["document"],
            sample_index["nodes"],
            {},
        )


def test_passage_mapping_key_mismatch(sample_index):
    passages = sample_index["passages"]

    passages["WRONG"] = passages.pop("P1")

    with pytest.raises(PassageValidationError):
        validate_passages(
            sample_index["document"],
            sample_index["nodes"],
            passages,
        )


# ==================================================
# Embedding tests
# ==================================================

def test_valid_embedding_config(sample_index):
    validate_embedding_config(
        sample_index["manifest"].embedding_config
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("dimension", 0),
        ("dimension", -3),
        ("dimension", True),
        ("dimension", "3"),
        ("dtype", "unknown"),
        ("model_name", ""),
        ("model_revision", ""),
        ("representation_version", ""),
        ("normalized", 1),
    ],
)
def test_invalid_embedding_config(
    sample_index,
    field,
    value,
):
    config = sample_index["manifest"].embedding_config

    setattr(config, field, value)

    with pytest.raises(EmbeddingValidationError):
        validate_embedding_config(config)


def test_valid_embedding(sample_index):
    config = sample_index["manifest"].embedding_config

    validate_embedding(
        [0.6, 0.8, 0.0],
        config,
    )


@pytest.mark.parametrize(
    "vector",
    [
        [],
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 0.0],
        [float("inf"), 0.0, 0.0],
        ["1.0", 0.0, 0.0],
        [True, 0.0, 0.0],
        [3.0, 4.0, 0.0],
    ],
)
def test_invalid_embedding(sample_index, vector):
    config = sample_index["manifest"].embedding_config

    with pytest.raises(EmbeddingValidationError):
        validate_embedding(vector, config)


def test_unnormalized_embedding_allowed(sample_index):
    config = replace(
        sample_index["manifest"].embedding_config,
        normalized=False,
    )

    validate_embedding(
        [3.0, 4.0, 0.0],
        config,
    )


def test_missing_embedding(sample_index):
    embeddings = sample_index["embeddings"]

    embeddings.pop("N2")

    with pytest.raises(EmbeddingValidationError):
        validate_embeddings(
            sample_index["nodes"],
            embeddings,
            sample_index["manifest"].embedding_config,
        )


def test_unexpected_embedding(sample_index):
    embeddings = sample_index["embeddings"]

    embeddings["UNKNOWN"] = [1.0, 0.0, 0.0]

    with pytest.raises(EmbeddingValidationError):
        validate_embeddings(
            sample_index["nodes"],
            embeddings,
            sample_index["manifest"].embedding_config,
        )


def test_compatible_embedding_configs(sample_index):
    config = sample_index["manifest"].embedding_config

    validate_embedding_compatibility(
        config,
        deepcopy(config),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "another-model"),
        ("model_revision", "v2"),
        ("dimension", 1024),
        ("normalized", False),
        ("representation_version", "v2"),
        ("dtype", "float64"),
    ],
)
def test_incompatible_embedding_configs(
    sample_index,
    field,
    value,
):
    stored = sample_index["manifest"].embedding_config

    active = replace(
        stored,
        **{field: value},
    )

    with pytest.raises(
        EmbeddingValidationError,
        match=field,
    ):
        validate_embedding_compatibility(
            stored,
            active,
        )


# ==================================================
# Manifest tests
# ==================================================

def test_valid_manifest(sample_index):
    validate_manifest(
        sample_index["manifest"],
        sample_index["document"],
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "2.0.0"),
        ("document_id", "D002"),
        ("document_version", "2"),
    ],
)
def test_invalid_manifest(sample_index, field, value):
    manifest = sample_index["manifest"]

    setattr(manifest, field, value)

    with pytest.raises(ManifestValidationError):
        validate_manifest(
            manifest,
            sample_index["document"],
        )


def test_manifest_configuration_mismatch(sample_index):
    manifest = sample_index["manifest"]

    config = replace(
        manifest.embedding_config,
        model_revision="v2",
    )

    with pytest.raises(ManifestValidationError):
        validate_manifest(
            manifest,
            sample_index["document"],
            config,
        )


# ==================================================
# Complete index tests
# ==================================================

def test_valid_complete_index(sample_index):
    validate_document_index(**sample_index)


def test_validation_does_not_mutate_index(sample_index):
    original = deepcopy(sample_index)

    validate_document_index(**sample_index)

    assert sample_index == original


def test_complete_index_rejects_missing_child(sample_index):
    sample_index["nodes"]["N1"].children_ids.append(
        "MISSING"
    )

    with pytest.raises(HierarchyValidationError):
        validate_document_index(**sample_index)


def test_complete_index_rejects_missing_passage(sample_index):
    sample_index["passages"].clear()

    with pytest.raises(PassageValidationError):
        validate_document_index(**sample_index)


def test_complete_index_rejects_invalid_embedding(
    sample_index,
):
    sample_index["embeddings"]["N2"] = [1.0, 0.0]

    with pytest.raises(EmbeddingValidationError):
        validate_document_index(**sample_index)


def test_complete_index_rejects_stale_manifest(sample_index):
    sample_index["manifest"].document_version = "2"

    with pytest.raises(ManifestValidationError):
        validate_document_index(**sample_index)
