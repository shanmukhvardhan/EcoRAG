"""Tests for EcoRAG JSON serialization."""

import json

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

from ecorag.core.serialization import (
    SerializationError,
    document_to_dict,
    document_from_dict,
    node_to_dict,
    node_from_dict,
    source_span_to_dict,
    source_span_from_dict,
    passage_to_dict,
    passage_from_dict,
    embedding_config_to_dict,
    embedding_config_from_dict,
    manifest_to_dict,
    manifest_from_dict,
    index_to_dict,
    index_from_dict,
    index_to_json,
    index_from_json,
    save_index_json,
    load_index_json,
)

from ecorag.core.validation import (
    HierarchyValidationError,
    PassageValidationError,
    EmbeddingValidationError,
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
        source_metadata={
            "authors": ["Test Author"],
            "year": 2026,
        },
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

    leaf = Node(
        node_id="N1",
        document_id="D001",
        parent_id="N0",
        depth=1,
        heading_level=None,
        local_title="Training chunk",
        title_path=[
            "Sample Paper",
            "Training chunk",
        ],
        order_index=0,
        node_type=NodeType.CONTENT_CHUNK,
        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
        summary="Model training information.",
        key_points=["20 epochs"],
    )

    text = "The model was trained\nfor 20 epochs."

    passage = Passage(
        passage_id="P1",
        document_id="D001",
        node_id="N1",
        original_text=text,
        normalized_text=" ".join(text.split()),
        section_path=["Sample Paper"],
        source_spans=[
            PDFSourceSpan(
                page_index=0,
                block_id="B1",
                char_start=0,
                char_end=len(text),
                bbox=(10.0, 20.0, 100.0, 40.0),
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
            "N1": leaf,
        },
        "passages": {
            "P1": passage,
        },
        "embeddings": {
            "N0": [1.0, 0.0, 0.0],
            "N1": [0.6, 0.8, 0.0],
        },
        "manifest": manifest,
    }


# ==================================================
# Document tests
# ==================================================

def test_document_round_trip(sample_index):
    original = sample_index["document"]

    restored = document_from_dict(
        document_to_dict(original)
    )

    assert restored == original
    assert restored is not original


def test_document_enum_serialization(sample_index):
    data = document_to_dict(
        sample_index["document"]
    )

    assert data["source_type"] == "synthetic"
    assert data["structure_case"] == "B"

    assert type(data["source_type"]) is str


def test_document_enum_reconstruction(sample_index):
    restored = document_from_dict(
        document_to_dict(
            sample_index["document"]
        )
    )

    assert restored.source_type is SourceType.SYNTHETIC
    assert restored.structure_case is StructureCase.B


def test_invalid_document_enum(sample_index):
    data = document_to_dict(
        sample_index["document"]
    )

    data["source_type"] = "unknown"

    with pytest.raises(SerializationError):
        document_from_dict(data)


def test_missing_document_field(sample_index):
    data = document_to_dict(
        sample_index["document"]
    )

    data.pop("document_id")

    with pytest.raises(SerializationError):
        document_from_dict(data)


# ==================================================
# Node tests
# ==================================================

def test_node_round_trip(sample_index):
    original = sample_index["nodes"]["N1"]

    restored = node_from_dict(
        node_to_dict(original)
    )

    assert restored == original
    assert restored is not original


def test_node_enums_restored(sample_index):
    node = sample_index["nodes"]["N1"]

    restored = node_from_dict(
        node_to_dict(node)
    )

    assert restored.node_type is NodeType.CONTENT_CHUNK

    assert (
        restored.structure_origin
        is StructureOrigin.SEMANTIC_SPLIT
    )


def test_node_children_preserved(sample_index):
    root = sample_index["nodes"]["N0"]

    restored = node_from_dict(
        node_to_dict(root)
    )

    assert restored.children_ids == ["N1"]
    assert restored.is_leaf is False


def test_invalid_node_enum(sample_index):
    data = node_to_dict(
        sample_index["nodes"]["N1"]
    )

    data["node_type"] = "unknown"

    with pytest.raises(SerializationError):
        node_from_dict(data)


# ==================================================
# SourceSpan tests
# ==================================================

def test_pdf_span_round_trip():
    span = PDFSourceSpan(
        page_index=3,
        block_id="B12",
        char_start=0,
        char_end=20,
        bbox=(10.0, 20.0, 100.0, 40.0),
    )

    data = source_span_to_dict(span)

    restored = source_span_from_dict(
        json.loads(json.dumps(data))
    )

    assert restored == span
    assert isinstance(restored, PDFSourceSpan)
    assert restored.page_number == 4
    assert isinstance(restored.bbox, tuple)


def test_pdf_span_without_bbox():
    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
    )

    restored = source_span_from_dict(
        source_span_to_dict(span)
    )

    assert restored == span
    assert restored.bbox is None


def test_pdf_span_discriminator():
    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=10,
    )

    data = source_span_to_dict(span)

    assert data["source_type"] == "pdf"
    assert "page_number" not in data


def test_benchmark_span_round_trip():
    span = BenchmarkSourceSpan(
        source_unit_id="UNIT001",
        char_start=0,
        char_end=20,
        paragraph_id="P1",
        section_id="results",
    )

    restored = source_span_from_dict(
        source_span_to_dict(span)
    )

    assert restored == span

    assert isinstance(
        restored,
        BenchmarkSourceSpan,
    )


@pytest.mark.parametrize(
    "source_type",
    ["unknown", "synthetic"],
)
def test_unsupported_source_span(source_type):
    with pytest.raises(SerializationError):
        source_span_from_dict({
            "source_type": source_type,
        })


def test_missing_source_discriminator():
    with pytest.raises(SerializationError):
        source_span_from_dict({
            "char_start": 0,
            "char_end": 10,
        })


# ==================================================
# Passage tests
# ==================================================

def test_passage_round_trip(sample_index):
    original = sample_index["passages"]["P1"]

    restored = passage_from_dict(
        passage_to_dict(original)
    )

    assert restored == original
    assert restored is not original


def test_passage_original_text_preserved(sample_index):
    original = sample_index["passages"]["P1"]

    restored = passage_from_dict(
        passage_to_dict(original)
    )

    assert "\n" in restored.original_text
    assert restored.original_text == original.original_text

    assert (
        restored.normalized_text
        == original.normalized_text
    )


def test_passage_nested_span_reconstruction(sample_index):
    passage = sample_index["passages"]["P1"]

    restored = passage_from_dict(
        passage_to_dict(passage)
    )

    assert isinstance(
        restored.source_spans[0],
        PDFSourceSpan,
    )


def test_passage_multiple_spans(sample_index):
    passage = sample_index["passages"]["P1"]

    passage.source_spans.append(
        PDFSourceSpan(
            page_index=1,
            block_id="B2",
            char_start=0,
            char_end=10,
        )
    )

    restored = passage_from_dict(
        passage_to_dict(passage)
    )

    assert restored == passage
    assert len(restored.source_spans) == 2

    assert [
        span.page_index
        for span in restored.source_spans
    ] == [0, 1]


# ==================================================
# Configuration and manifest tests
# ==================================================

def test_embedding_config_round_trip(sample_index):
    original = (
        sample_index["manifest"].embedding_config
    )

    restored = embedding_config_from_dict(
        embedding_config_to_dict(original)
    )

    assert restored == original
    assert restored is not original


def test_manifest_round_trip(sample_index):
    original = sample_index["manifest"]

    restored = manifest_from_dict(
        manifest_to_dict(original)
    )

    assert restored == original
    assert restored is not original


def test_manifest_nested_configuration(sample_index):
    restored = manifest_from_dict(
        manifest_to_dict(
            sample_index["manifest"]
        )
    )

    assert isinstance(
        restored.embedding_config,
        EmbeddingConfig,
    )

    assert restored.embedding_config.dimension == 3


# ==================================================
# Complete index tests
# ==================================================

def test_index_dictionary_round_trip(sample_index):
    restored = index_from_dict(
        index_to_dict(**sample_index)
    )

    assert restored == sample_index


def test_index_json_round_trip(sample_index):
    text = index_to_json(**sample_index)

    restored = index_from_json(text)

    assert restored == sample_index


def test_serialization_does_not_mutate_index(sample_index):
    original = deepcopy(sample_index)

    index_to_json(**sample_index)

    assert sample_index == original


def test_deserialization_does_not_mutate_data(sample_index):
    data = index_to_dict(**sample_index)

    original = deepcopy(data)

    index_from_dict(data)

    assert data == original


def test_json_serialization_deterministic(sample_index):
    first = index_to_json(**sample_index)
    second = index_to_json(**sample_index)

    assert first == second


def test_compact_json_round_trip(sample_index):
    text = index_to_json(
        **sample_index,
        indent=None,
    )

    assert index_from_json(text) == sample_index


def test_unicode_text_preserved(sample_index):
    passage = sample_index["passages"]["P1"]

    passage.original_text = "Training accuracy: 92% — café."

    passage.source_spans[0].char_end = len(
        passage.original_text
    )

    text = index_to_json(**sample_index)

    restored = index_from_json(text)

    assert "café" in text

    assert (
        restored["passages"]["P1"].original_text
        == passage.original_text
    )


@pytest.mark.parametrize(
    "missing_field",
    [
        "document",
        "nodes",
        "passages",
        "embeddings",
        "manifest",
    ],
)
def test_missing_index_field(
    sample_index,
    missing_field,
):
    data = index_to_dict(**sample_index)

    data.pop(missing_field)

    with pytest.raises(SerializationError):
        index_from_dict(data)


def test_unexpected_index_field(sample_index):
    data = index_to_dict(**sample_index)

    data["unexpected"] = True

    with pytest.raises(SerializationError):
        index_from_dict(data)


def test_unsupported_schema_version(sample_index):
    data = index_to_dict(**sample_index)

    data["manifest"]["schema_version"] = "2.0.0"

    with pytest.raises(SerializationError):
        index_from_dict(data)


# ==================================================
# Invalid JSON tests
# ==================================================

@pytest.mark.parametrize(
    "text",
    [
        "",
        "{invalid",
        "null",
        "[]",
        '{"document": 1, "document": 2}',
        '{"value": NaN}',
        '{"value": Infinity}',
        '{"value": -Infinity}',
    ],
)
def test_invalid_json(text):
    with pytest.raises(SerializationError):
        index_from_json(text)


def test_unsupported_metadata_value(sample_index):
    document = sample_index["document"]

    document.source_metadata["invalid"] = {1, 2, 3}

    with pytest.raises(SerializationError):
        index_to_json(**sample_index)


def test_invalid_metadata_key(sample_index):
    document = sample_index["document"]

    document.source_metadata[123] = "Invalid key"

    with pytest.raises(SerializationError):
        index_to_json(**sample_index)


def test_nonfinite_metadata(sample_index):
    document = sample_index["document"]

    document.source_metadata["invalid"] = float("nan")

    with pytest.raises(SerializationError):
        index_to_json(**sample_index)


# ==================================================
# Validation integration tests
# ==================================================

def test_export_rejects_invalid_hierarchy(sample_index):
    sample_index["nodes"]["N0"].children_ids.append(
        "MISSING"
    )

    with pytest.raises(HierarchyValidationError):
        index_to_json(**sample_index)


def test_import_rejects_invalid_hierarchy(sample_index):
    data = index_to_dict(**sample_index)

    data["nodes"]["N0"]["children_ids"].append(
        "MISSING"
    )

    with pytest.raises(HierarchyValidationError):
        index_from_dict(data)


def test_import_rejects_invalid_passage(sample_index):
    data = index_to_dict(**sample_index)

    data["passages"]["P1"]["node_id"] = "MISSING"

    with pytest.raises(PassageValidationError):
        index_from_dict(data)


def test_import_rejects_invalid_embedding(sample_index):
    data = index_to_dict(**sample_index)

    data["embeddings"]["N1"] = [1.0, 0.0]

    with pytest.raises(EmbeddingValidationError):
        index_from_dict(data)


# ==================================================
# File persistence tests
# ==================================================

def test_save_and_load_json(sample_index, tmp_path):
    path = tmp_path / "index.json"

    save_index_json(
        path,
        **sample_index,
    )

    assert path.exists()

    restored = load_index_json(path)

    assert restored == sample_index


def test_save_creates_parent_directories(
    sample_index,
    tmp_path,
):
    path = tmp_path / "nested" / "index.json"

    save_index_json(
        path,
        **sample_index,
    )

    assert path.exists()


def test_missing_index_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_index_json(path)


def test_invalid_index_file(tmp_path):
    path = tmp_path / "invalid.json"

    path.write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(SerializationError):
        load_index_json(path)


def test_invalid_save_preserves_existing_file(
    sample_index,
    tmp_path,
):
    path = tmp_path / "index.json"

    save_index_json(
        path,
        **sample_index,
    )

    original_text = path.read_text(
        encoding="utf-8"
    )

    sample_index["embeddings"]["N1"] = [
        1.0, 0.0
    ]

    with pytest.raises(EmbeddingValidationError):
        save_index_json(
            path,
            **sample_index,
        )

    assert path.read_text(
        encoding="utf-8"
    ) == original_text


def test_successful_save_replaces_existing_file(
    sample_index,
    tmp_path,
):
    path = tmp_path / "index.json"

    save_index_json(
        path,
        **sample_index,
    )

    sample_index["document"] = replace(
        sample_index["document"],
        version="2",
    )

    sample_index["manifest"] = replace(
        sample_index["manifest"],
        document_version="2",
    )

    save_index_json(
        path,
        **sample_index,
    )

    restored = load_index_json(path)

    assert restored["document"].version == "2"

    assert (
        restored["manifest"].document_version
        == "2"
    )


def test_no_temporary_files_remain(
    sample_index,
    tmp_path,
):
    path = tmp_path / "index.json"

    save_index_json(
        path,
        **sample_index,
    )

    assert list(tmp_path.iterdir()) == [path]
