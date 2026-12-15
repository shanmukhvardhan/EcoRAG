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
from ecorag.storage.index_bundle import (
    save_index_bundle,
    load_index_bundle,
    IndexBundleError,
)

from ecorag.storage.index_bundle import IndexBundleError, load_index_bundle
from ecorag.storage.source_text_json import (
    benchmark_source_text_to_dict,
    source_text_from_dict,
    SourceTextSerializationError,
)


@pytest.fixture
def benchmark_result(record):
    return BenchmarkOfflinePipeline(
        FakeLLM(),
        FakeEmbeddingModel(),
    ).process_document(record)


@pytest.fixture
def benchmark_bundle(
    benchmark_result,
    tmp_path,
):
    output = tmp_path / "benchmark_bundle"

    bundle = save_index_bundle(
        index=benchmark_result.index,
        document_id=(
            benchmark_result.document.document_id
        ),
        source_units=benchmark_result.source_units,
        output_directory=output,
    )

    return output, bundle


def test_benchmark_bundle_round_trip(
    benchmark_result,
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    restored = load_index_bundle(output)

    assert restored.document == (
        benchmark_result.document
    )

    document_id = restored.document_id

    assert restored.index.export_document(
        document_id
    ) == benchmark_result.index.export_document(
        document_id
    )


def test_benchmark_bundle_preserves_all_source_units(
    benchmark_result,
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    restored = load_index_bundle(output)

    for unit in benchmark_result.source_units:
        assert (
            restored.resolver.get_benchmark_unit_text(
                restored.document_id,
                restored.document_version,
                unit.source_unit_id,
            )
            == unit.original_text
        )


def test_benchmark_source_schema(
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    data = json.loads(
        (output / "source_text.json").read_text(
            encoding="utf-8"
        )
    )

    assert data["schema_version"] == "1.1.0"
    assert data["source_type"] == "benchmark"
    assert "benchmark_units" in data
    assert "pdf_blocks" not in data


def test_benchmark_corrupted_evidence_rejected(
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    unit = next(
        item for item in data["benchmark_units"]
        if item["original_text"].strip()
    )

    unit["original_text"] = "Corrupted evidence."

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_index_bundle(output)


def test_benchmark_duplicate_source_rejected(
    benchmark_result,
):
    data = benchmark_source_text_to_dict(
        benchmark_result.document.document_id,
        benchmark_result.document.version,
        benchmark_result.source_units,
    )

    data["benchmark_units"].append(
        dict(data["benchmark_units"][0])
    )

    with pytest.raises(
        SourceTextSerializationError,
        match="Duplicate",
    ):
        source_text_from_dict(data)


def test_benchmark_revision_mismatch_rejected(
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["document_version"] = "incorrect-version"

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="version"):
        load_index_bundle(output)


def test_benchmark_bundle_not_overwritten(
    benchmark_result,
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    with pytest.raises(FileExistsError):
        save_index_bundle(
            index=benchmark_result.index,
            document_id=(
                benchmark_result.document.document_id
            ),
            source_units=benchmark_result.source_units,
            output_directory=output,
        )


def test_benchmark_requires_source_units(
    benchmark_result,
    tmp_path,
):
    with pytest.raises(
        TypeError,
        match="source units",
    ):
        save_index_bundle(
            index=benchmark_result.index,
            document_id=(
                benchmark_result.document.document_id
            ),
            output_directory=tmp_path / "invalid",
        )


def test_benchmark_source_type_mismatch(
    benchmark_bundle,
):
    output, bundle = benchmark_bundle

    path = output / "source_text.json"

    data = {
        "schema_version": "1.0.0",
        "document_id": bundle.document_id,
        "document_version": bundle.document_version,
        "source_type": "pdf",
        "pdf_blocks": [],
    }

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(
        IndexBundleError,
        match="type does not match",
    ):
        load_index_bundle(output)
class RecordingLLM(FakeLLM):

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, max_tokens=600):
        self.prompts.append(prompt)

        return super().generate(
            prompt,
            max_tokens=max_tokens,
        )


class RecordingEmbeddingModel(FakeEmbeddingModel):

    def __init__(self):
        self.inputs = []

    def embed_documents(self, texts):
        self.inputs.extend(texts)
        return super().embed_documents(texts)


def test_gold_annotations_never_enter_offline_models(record):
    from copy import deepcopy

    modified = deepcopy(record)

    secret_answer = "GOLD_ANSWER_SENTINEL_94731"
    secret_evidence = "GOLD_EVIDENCE_SENTINEL_94732"
    secret_question = "GOLD_QUESTION_SENTINEL_94733"

    modified["qas"] = [
        {
            "question_id": "hidden-question",
            "question": secret_question,
            "answers": [
                {
                    "answer": {
                        "free_form_answer": secret_answer,
                        "evidence": [secret_evidence],
                    }
                }
            ],
        }
    ]

    clean_llm = RecordingLLM()
    clean_embedding = RecordingEmbeddingModel()

    BenchmarkOfflinePipeline(
        clean_llm,
        clean_embedding,
    ).process_document(record)

    gold_llm = RecordingLLM()
    gold_embedding = RecordingEmbeddingModel()

    BenchmarkOfflinePipeline(
        gold_llm,
        gold_embedding,
    ).process_document(modified)

    assert clean_llm.prompts
    assert clean_embedding.inputs

    assert clean_llm.prompts == gold_llm.prompts
    assert clean_embedding.inputs == gold_embedding.inputs

    for text in gold_llm.prompts + gold_embedding.inputs:
        assert secret_answer not in text
        assert secret_evidence not in text
        assert secret_question not in text