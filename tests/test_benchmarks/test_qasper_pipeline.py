import json

import pytest

from ecorag.core.schemas import EmbeddingConfig

from ecorag.core.validation import (
    validate_index_provenance,
)

from ecorag.benchmarks.qasper_adapter import (
    QasperDocumentAdapter,
)

from ecorag.benchmarks.qasper_evidence import (
    QasperEvidenceMapper,
)

from ecorag.offline.benchmark_pipeline import (
    BenchmarkOfflinePipeline,
)


class FakeLLM:

    def generate(self, prompt, max_tokens=600):
        return json.dumps({
            "summary": "Synthetic research summary.",
            "key_points": ["Synthetic evidence"],
        })


class FakeEmbeddingModel:

    config = EmbeddingConfig(
        model_name="fake-model",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version=(
            "ecorag-node-semantic-v2-title-path"
        ),
    )

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


@pytest.fixture
def record():
    return {
        "document_id": "test-paper",
        "title": "Benchmark Test",
        "abstract": "Research abstract.",
        "full_text": [
            {
                "section_name": "Methods ::: Training",
                "paragraphs": [
                    "The model was trained for 20 epochs.",
                    "",
                ],
            },
            {
                "section_name": "Results",
                "paragraphs": [
                    "Accuracy was 92%.",
                ],
            },
        ],
        "figures_and_tables": [
            {
                "file": "figure.png",
                "caption": "Model architecture.",
            },
        ],
    }


def test_adapter_preserves_source(record):
    result = QasperDocumentAdapter().adapt(record)

    for unit in result.source_units:
        assert (
            result.passages.resolver.get_benchmark_unit_text(
                result.document.document_id,
                result.document.version,
                unit.source_unit_id,
            )
            == unit.original_text
        )


def test_no_pdf_page_numbers(record):
    result = QasperDocumentAdapter().adapt(record)

    assert result.document.page_count is None

    for passage in result.passages.passages:
        for span in passage.source_spans:
            assert hasattr(span, "source_unit_id")
            assert not hasattr(span, "page_index")


def test_empty_paragraph_preserved(record):
    result = QasperDocumentAdapter().adapt(record)

    assert any(
        unit.original_text == ""
        for unit in result.source_units
    )

    assert all(
        passage.original_text.strip()
        for passage in result.passages.passages
    )


def test_synthetic_parent(record):
    result = QasperDocumentAdapter().adapt(record)

    parent = next(
        node for node in result.hierarchy.nodes
        if node.local_title == "Methods"
    )

    assert parent.metadata["synthetic_parent"]
    assert parent.children_ids


def test_exact_evidence_mapping(record):
    result = QasperDocumentAdapter().adapt(record)

    mapper = QasperEvidenceMapper(
        result.source_units,
        result.passages.passages,
    )

    match = mapper.map_evidence(
        "Accuracy was 92%."
    )

    assert match.status == "exact_match"
    assert len(match.source_unit_ids) == 1
    assert match.passage_ids


def test_float_mapping(record):
    result = QasperDocumentAdapter().adapt(record)

    mapper = QasperEvidenceMapper(
        result.source_units,
        result.passages.passages,
    )

    match = mapper.map_evidence(
        "FLOAT SELECTED: Model architecture."
    )

    assert match.status == "float_match"


def test_unmatched_evidence(record):
    result = QasperDocumentAdapter().adapt(record)

    mapper = QasperEvidenceMapper(
        result.source_units,
        result.passages.passages,
    )

    match = mapper.map_evidence(
        "Unsupported evidence."
    )

    assert match.status == "unmatched"
    assert not match.passage_ids


def test_gold_labels_do_not_change_index_input(record):
    adapter = QasperDocumentAdapter()

    original = adapter.adapt(record)

    record["qas"] = [
        {"answer": "Hidden gold answer"}
    ]

    modified = adapter.adapt(record)

    assert original.document == modified.document
    assert original.hierarchy.nodes == modified.hierarchy.nodes
    assert original.passages.passages == modified.passages.passages


def test_complete_benchmark_pipeline(record):
    pipeline = BenchmarkOfflinePipeline(
        FakeLLM(),
        FakeEmbeddingModel(),
    )

    result = pipeline.process_document(record)

    assert result.node_count > 0
    assert result.passage_count > 0
    assert result.embedding_count == result.node_count

    data = result.index.export_document(
        result.document.document_id
    )

    validate_index_provenance(
        result.document,
        data["passages"],
        result.source_resolver,
    )

    for node in result.index.iter_nodes(
        result.document.document_id
    ):
        passages = result.index.get_passages_for_node(
            node.node_id
        )

        assert bool(passages) == node.is_leaf