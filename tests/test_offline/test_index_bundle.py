
"""Tests for coordinated EcoRag index bundle persistence."""

import json

from pathlib import Path

import pymupdf
import pytest

from ecorag.core.schemas import EmbeddingConfig

from ecorag.offline.pipeline import OfflinePipeline

from ecorag.storage.index_bundle import (
    IndexBundleError,
    save_index_bundle,
    load_index_bundle,
)


class FakeLLM:

    def generate(
        self,
        prompt,
        max_tokens=1200,
    ):

        return json.dumps({
            "summary": "Research evidence and supporting information.",
            "key_points": [
                "Research evidence",
                "Supporting information",
            ],
        })


class FakeEmbeddingModel:

    def __init__(self):

        self._config = EmbeddingConfig(
            model_name="bundle-fake-model",
            model_revision="v1",
            dimension=3,
            normalized=True,
            representation_version="ecorag-node-semantic-v2-title-path",
        )

    @property
    def config(self):
        return self._config

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]


@pytest.fixture
def processed_pdf(tmp_path):

    path = tmp_path / "bundle_test.pdf"

    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (72, 80),
        "1. Introduction",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 140),
        (
            "EcoRag preserves original PDF evidence. "
            "The complete offline pipeline constructs "
            "a hierarchy and generates embeddings. "
            "Original source offsets allow exact "
            "evidence reconstruction."
        ),
        fontsize=11,
    )

    page = doc.new_page()

    page.insert_text(
        (72, 80),
        "2. Results",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 140),
        (
            "Every finalized leaf owns original evidence. "
            "Every hierarchy node receives an embedding. "
            "The index is validated before publication."
        ),
        fontsize=11,
    )

    doc.save(path)
    doc.close()

    pipeline = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=FakeEmbeddingModel(),
        passage_max_chars=1000,
        recursive_max_chars=1000,
    )

    result = pipeline.process_pdf(
        path,
        "BUNDLE001",
        "1",
    )

    return result


@pytest.fixture
def published_bundle(processed_pdf, tmp_path):

    output = tmp_path / "indexed_document"

    bundle = save_index_bundle(
        index=processed_pdf.index,
        document_id=processed_pdf.document.document_id,
        extraction=processed_pdf.extraction,
        output_directory=output,
    )

    return output, bundle


def test_bundle_contains_both_files(published_bundle):

    output, bundle = published_bundle

    assert (output / "index.json").is_file()

    assert (output / "source_text.json").is_file()


def test_bundle_loads_successfully(published_bundle):

    output, original = published_bundle

    restored = load_index_bundle(output)

    assert restored.document_id == "BUNDLE001"

    assert restored.document_version == "1"


def test_index_survives_bundle_reload(
    processed_pdf,
    published_bundle,
):

    output, bundle = published_bundle

    restored = load_index_bundle(output)

    original_data = processed_pdf.index.export_document(
        "BUNDLE001"
    )

    restored_data = restored.index.export_document(
        "BUNDLE001"
    )

    assert restored_data == original_data


def test_source_text_survives_bundle_reload(
    processed_pdf,
    published_bundle,
):

    output, bundle = published_bundle

    restored = load_index_bundle(output)

    for block in processed_pdf.extraction.text_blocks:

        original = block.original_text

        loaded = restored.resolver.get_pdf_block_text(
            "BUNDLE001",
            "1",
            block.page_index,
            block.block_id,
        )

        assert loaded == original


def test_reloaded_index_has_valid_evidence(
    published_bundle,
):

    output, bundle = published_bundle

    restored = load_index_bundle(output)

    for passage_id in restored.index.export_document(
        "BUNDLE001"
    )["passages"]:

        passage = restored.index.get_passage(
            passage_id
        )

        assert passage.original_text


def test_missing_index_file_rejected(
    processed_pdf,
    tmp_path,
):

    output = tmp_path / "missing_index"

    output.mkdir()

    (output / "source_text.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        IndexBundleError,
        match="index.json",
    ):

        load_index_bundle(output)


def test_missing_source_text_file_rejected(
    processed_pdf,
    tmp_path,
):

    output = tmp_path / "missing_source"

    output.mkdir()

    processed_pdf.index.save_json(
        "BUNDLE001",
        output / "index.json",
    )

    with pytest.raises(
        IndexBundleError,
        match="source_text.json",
    ):

        load_index_bundle(output)


def test_mismatched_source_revision_rejected(
    published_bundle,
):

    output, bundle = published_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["document_version"] = "2"

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="version"):

        load_index_bundle(output)


def test_corrupted_source_evidence_rejected(
    processed_pdf,
    published_bundle,
):

    output, bundle = published_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["pdf_blocks"][0]["original_text"] = (
        "Corrupted original source."
    )

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_index_bundle(output)


def test_duplicate_source_records_rejected(
    published_bundle,
):

    output, bundle = published_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["pdf_blocks"].append(
        dict(data["pdf_blocks"][0])
    )

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):

        load_index_bundle(output)


def test_existing_bundle_is_not_overwritten(
    processed_pdf,
    published_bundle,
):

    output, bundle = published_bundle

    original_index = (
        output / "index.json"
    ).read_bytes()

    with pytest.raises(FileExistsError):

        save_index_bundle(
            processed_pdf.index,
            "BUNDLE001",
            processed_pdf.extraction,
            output,
        )

    assert (
        output / "index.json"
    ).read_bytes() == original_index


def test_failed_publication_does_not_create_target(
    processed_pdf,
    tmp_path,
    monkeypatch,
):

    import ecorag.storage.index_bundle as bundle_module

    output = tmp_path / "failed_bundle"

    def fail_rename(source, destination):

        raise OSError(
            "Simulated publication failure."
        )

    monkeypatch.setattr(
        bundle_module.os,
        "rename",
        fail_rename,
    )

    with pytest.raises(
        OSError,
        match="publication failure",
    ):

        save_index_bundle(
            processed_pdf.index,
            "BUNDLE001",
            processed_pdf.extraction,
            output,
        )

    assert not output.exists()

    assert not list(
        tmp_path.glob(".failed_bundle.staging-*")
    )


def test_bundle_document_identity(
    published_bundle,
):

    output, bundle = published_bundle

    restored = load_index_bundle(output)

    document = restored.document

    manifest = restored.index.get_manifest(
        document.document_id
    )

    assert document.document_id == manifest.document_id

    assert document.version == manifest.document_version


def test_bundle_rejects_unknown_source_schema(
    published_bundle,
):

    output, bundle = published_bundle

    path = output / "source_text.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["schema_version"] = "99.0.0"

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported source-text schema version",
    ):

        load_index_bundle(output)
