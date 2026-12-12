"""Unit tests for EcoRAG shared data schemas."""

from dataclasses import asdict, replace

import pytest

from ecorag.core.schemas import (
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
    Document,
    Node,
    PDFSourceSpan,
    BenchmarkSourceSpan,
    SourceSpan,
    Passage,
    EmbeddingConfig,
    IndexManifest,
)


# --------------------------------------------------
# Test object factories
# --------------------------------------------------

def make_document():
    """Create a fresh synthetic document."""

    return Document(
        document_id="D001",
        version="1",
        content_hash="synthetic-hash-001",
        root_id="N0",
        title="Sample Research Paper",
        source_name="synthetic_paper",
        source_type=SourceType.SYNTHETIC,
        structure_case=StructureCase.B,
    )


def make_root():
    """Create a fresh root node."""

    return Node(
        node_id="N0",
        document_id="D001",
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title="Sample Research Paper",
        title_path=["Sample Research Paper"],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
    )


def make_leaf():
    """Create a fresh content-chunk node."""

    return Node(
        node_id="N1",
        document_id="D001",
        parent_id="N0",
        depth=1,
        heading_level=None,
        local_title="Training chunk",
        title_path=[
            "Sample Research Paper",
            "Training chunk",
        ],
        order_index=0,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
        summary="Describes model training.",
        key_points=["20 epochs"],
    )


def make_embedding_config():
    """Create a synthetic embedding configuration."""

    return EmbeddingConfig(
        model_name="synthetic-embedding",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version="node-semantic-v1",
    )


# --------------------------------------------------
# Enumeration tests
# --------------------------------------------------

def test_source_types():
    assert SourceType.PDF.value == "pdf"
    assert SourceType.BENCHMARK.value == "benchmark"
    assert SourceType.SYNTHETIC.value == "synthetic"


def test_structure_cases():
    assert {item.value for item in StructureCase} == {
        "A", "B", "C"
    }


def test_node_types():
    assert {item.value for item in NodeType} == {
        "root",
        "heading",
        "section",
        "content_chunk",
    }


def test_structure_origins():
    assert {item.value for item in StructureOrigin} == {
        "explicit",
        "inferred",
        "semantic_split",
        "synthetic",
    }


def test_enum_string_conversion():
    assert NodeType("heading") is NodeType.HEADING


def test_invalid_node_type():
    with pytest.raises(ValueError):
        NodeType("heding")


# --------------------------------------------------
# Document tests
# --------------------------------------------------

def test_document_creation():
    doc = make_document()

    assert doc.document_id == "D001"
    assert doc.root_id == "N0"
    assert doc.version == "1"
    assert doc.page_count is None
    assert doc.source_type is SourceType.SYNTHETIC


def test_document_metadata_independence():
    doc1 = make_document()
    doc2 = make_document()

    doc1.source_metadata["author"] = "Test Author"

    assert doc2.source_metadata == {}
    assert doc1.source_metadata is not doc2.source_metadata


def test_document_dictionary_reconstruction():
    doc = make_document()

    restored = Document(**asdict(doc))

    assert restored == doc
    assert restored is not doc


# --------------------------------------------------
# Node tests
# --------------------------------------------------

def test_root_node_creation():
    root = make_root()

    assert root.parent_id is None
    assert root.depth == 0
    assert root.heading_level is None
    assert root.node_type is NodeType.ROOT


def test_node_leaf_property():
    root = make_root()

    assert root.is_leaf is True

    root.children_ids.append("N1")

    assert root.is_leaf is False

    root.children_ids.remove("N1")

    assert root.is_leaf is True


def test_node_parent_child_relationship():
    root = make_root()
    leaf = make_leaf()

    root.children_ids.append(leaf.node_id)

    assert leaf.parent_id == root.node_id
    assert leaf.node_id in root.children_ids
    assert leaf.depth == root.depth + 1


def test_node_independent_defaults():
    node1 = make_root()
    node2 = make_root()

    node1.children_ids.append("N1")
    node1.key_points.append("Test point")
    node1.metadata["test"] = True

    assert node2.children_ids == []
    assert node2.key_points == []
    assert node2.metadata == {}


def test_node_dictionary_reconstruction():
    node = make_leaf()

    restored = Node(**asdict(node))

    assert restored == node
    assert restored is not node
    assert restored.is_leaf is True


def test_declared_missing_child_is_not_leaf():
    node = make_leaf()

    node.children_ids.append("MISSING_NODE")

    assert node.is_leaf is False


# --------------------------------------------------
# SourceSpan tests
# --------------------------------------------------

def test_pdf_page_number():
    span = PDFSourceSpan(
        page_index=3,
        block_id="B12",
        char_start=0,
        char_end=36,
    )

    assert span.page_number == 4
    assert span.source_type is SourceType.PDF


def test_pdf_character_offsets():
    text = "The model was trained for 20 epochs."

    span = PDFSourceSpan(
        page_index=3,
        block_id="B12",
        char_start=26,
        char_end=35,
    )

    assert text[span.char_start:span.char_end] == "20 epochs"


def test_pdf_bounding_box():
    bbox = (72.0, 120.0, 480.0, 140.0)

    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
        bbox=bbox,
    )

    assert span.bbox == bbox


def test_pdf_optional_bounding_box():
    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
    )

    assert span.bbox is None


def test_benchmark_source_span():
    span = BenchmarkSourceSpan(
        source_unit_id="PAPER001:results:1",
        char_start=0,
        char_end=10,
        paragraph_id="1",
        section_id="results",
    )

    assert span.source_type is SourceType.BENCHMARK
    assert span.paragraph_id == "1"
    assert span.section_id == "results"


def test_source_span_union():
    pdf_span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
    )

    benchmark_span = BenchmarkSourceSpan(
        source_unit_id="UNIT001",
        char_start=0,
        char_end=10,
    )

    assert isinstance(pdf_span, SourceSpan)
    assert isinstance(benchmark_span, SourceSpan)
    assert not isinstance(benchmark_span, PDFSourceSpan)


def test_pdf_source_type_constructor_rejection():
    with pytest.raises(TypeError):
        PDFSourceSpan(
            page_index=0,
            block_id="B1",
            char_start=0,
            char_end=10,
            source_type=SourceType.BENCHMARK,
        )


def test_source_span_dictionary_discriminator():
    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
    )

    data = asdict(span)

    assert data["source_type"] is SourceType.PDF
    assert "page_number" not in data


# --------------------------------------------------
# Passage tests
# --------------------------------------------------

def test_passage_original_text():
    text = "The model was trained for 20 epochs."

    span = PDFSourceSpan(
        page_index=3,
        block_id="B12",
        char_start=0,
        char_end=len(text),
    )

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N1",
        original_text=text,
        section_path=["Sample Research Paper"],
        source_spans=[span],
        order_index=0,
    )

    assert passage.original_text == text
    assert passage.node_id == "N1"
    assert passage.normalized_text is None


def test_passage_normalization_preserves_original():
    original = "The model was trained\nfor 20 epochs."
    normalized = " ".join(original.split())

    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=len(original),
    )

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N1",
        original_text=original,
        normalized_text=normalized,
        section_path=["Methodology"],
        source_spans=[span],
        order_index=0,
    )

    assert passage.original_text == original
    assert passage.normalized_text == normalized
    assert passage.original_text != passage.normalized_text


def test_passage_multiple_source_spans():
    text_a = "The model was trained for "
    text_b = "20 epochs."

    span_a = PDFSourceSpan(
        page_index=3,
        block_id="B20",
        char_start=0,
        char_end=len(text_a),
    )

    span_b = PDFSourceSpan(
        page_index=4,
        block_id="B21",
        char_start=0,
        char_end=len(text_b),
    )

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N1",
        original_text=text_a + text_b,
        section_path=["Methodology"],
        source_spans=[span_a, span_b],
        order_index=0,
    )

    assert len(passage.source_spans) == 2

    assert [
        span.page_number
        for span in passage.source_spans
    ] == [4, 5]


def test_multiple_passages_share_owner():
    texts = [
        "The model was trained for 20 epochs.",
        "The Adam optimizer was used.",
    ]

    passages = []

    for index, text in enumerate(texts):
        passages.append(
            Passage(
                passage_id=f"P{index + 1}",
                document_id="D001",
                node_id="N1",
                original_text=text,
                section_path=["Methodology"],
                source_spans=[
                    PDFSourceSpan(
                        page_index=0,
                        block_id=f"B{index + 1}",
                        char_start=0,
                        char_end=len(text),
                    )
                ],
                order_index=index,
            )
        )

    assert len(passages) == 2
    assert all(p.node_id == "N1" for p in passages)

    assert [
        p.order_index for p in passages
    ] == [0, 1]


def test_passage_nested_dictionary_conversion():
    text = "The model achieved 92% accuracy."

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N1",
        original_text=text,
        section_path=["Results"],
        source_spans=[
            BenchmarkSourceSpan(
                source_unit_id="UNIT001",
                char_start=0,
                char_end=len(text),
            )
        ],
        order_index=0,
    )

    data = asdict(passage)

    assert isinstance(data["source_spans"][0], dict)

    assert (
        data["source_spans"][0]["source_type"]
        is SourceType.BENCHMARK
    )


# --------------------------------------------------
# EmbeddingConfig tests
# --------------------------------------------------

def test_embedding_config_creation():
    config = make_embedding_config()

    assert config.dimension == 3
    assert config.normalized is True
    assert config.dtype == "float32"


def test_embedding_config_equality():
    config1 = make_embedding_config()
    config2 = make_embedding_config()

    assert config1 == config2


def test_embedding_model_revision_difference():
    config1 = make_embedding_config()

    config2 = replace(
        config1,
        model_revision="v2",
    )

    assert config1.dimension == config2.dimension
    assert config1 != config2


def test_embedding_config_reconstruction():
    config = make_embedding_config()

    restored = EmbeddingConfig(**asdict(config))

    assert restored == config
    assert restored is not config


# --------------------------------------------------
# IndexManifest tests
# --------------------------------------------------

def test_index_manifest_creation():
    config = make_embedding_config()

    manifest = IndexManifest(
        schema_version="1.0.0",
        document_id="D001",
        document_version="1",
        embedding_config=config,
    )

    assert manifest.schema_version == "1.0.0"
    assert manifest.document_id == "D001"
    assert manifest.embedding_config.dimension == 3


def test_manifest_document_revision():
    doc = make_document()

    manifest = IndexManifest(
        schema_version="1.0.0",
        document_id=doc.document_id,
        document_version=doc.version,
        embedding_config=make_embedding_config(),
    )

    revised_doc = replace(
        doc,
        version="2",
        content_hash="synthetic-hash-002",
    )

    assert manifest.document_id == revised_doc.document_id
    assert manifest.document_version != revised_doc.version


def test_manifest_nested_reconstruction():
    manifest = IndexManifest(
        schema_version="1.0.0",
        document_id="D001",
        document_version="1",
        embedding_config=make_embedding_config(),
    )

    data = asdict(manifest)

    restored = IndexManifest(
        schema_version=data["schema_version"],
        document_id=data["document_id"],
        document_version=data["document_version"],
        embedding_config=EmbeddingConfig(
            **data["embedding_config"]
        ),
    )

    assert restored == manifest
    assert restored is not manifest

    assert isinstance(
        restored.embedding_config,
        EmbeddingConfig,
    )
