
"""End-to-end tests for the EcoRag offline pipeline."""

import json

import pymupdf
import pytest

from ecorag.core.schemas import EmbeddingConfig

from ecorag.offline.pipeline import (
    OfflinePipeline,
    OfflinePipelineResult,
)


class FakeLLM:
    """Deterministic LLM for pipeline integration tests."""

    def __init__(self):
        self.call_count = 0

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1200,
    ) -> str:
        self.call_count += 1

        return json.dumps({
            "summary": (
                "This section contains research evidence "
                "and supporting information."
            ),
            "key_points": [
                "Research evidence",
                "Supporting information",
            ],
        })


class FakeEmbeddingModel:
    """Deterministic three-dimensional embedding model."""

    def __init__(self):

        self._config = EmbeddingConfig(
            model_name="fake-embedding",
            model_revision="v1",
            dimension=3,
            normalized=True,
            representation_version="ecorag-node-semantic-v2-title-path",
        )

    @property
    def config(self):
        return self._config

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]


@pytest.fixture
def models():

    return FakeLLM(), FakeEmbeddingModel()


@pytest.fixture
def sample_pdf(tmp_path):

    path = tmp_path / "pipeline_sample.pdf"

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
            "EcoRag is a hierarchical retrieval "
            "augmented generation research project. "
            "The document contains original evidence. "
            "Evidence must be preserved exactly. "
            "The pipeline constructs a hierarchy "
            "and generates semantic representations."
        ),
        fontsize=11,
    )

    page = doc.new_page()

    page.insert_text(
        (72, 80),
        "2. Methodology",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 140),
        (
            "The methodology uses document structure "
            "and source provenance. "
            "Every finalized leaf must own evidence. "
            "Every hierarchy node receives an embedding."
        ),
        fontsize=11,
    )

    doc.save(path)
    doc.close()

    return path


@pytest.fixture
def pipeline(models):

    llm, embedding_model = models

    return OfflinePipeline(
        llm=llm,
        embedding_model=embedding_model,
        passage_max_chars=1000,
        recursive_max_chars=1000,
        embedding_batch_size=4,
    )


def test_complete_pdf_pipeline(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        pdf_path=sample_pdf,
        document_id="PIPE001",
        document_version="1",
    )

    assert isinstance(
        result,
        OfflinePipelineResult,
    )

    assert result.document.document_id == "PIPE001"

    assert result.document.version == "1"

    assert result.index is not None


def test_pipeline_creates_document_metadata(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE002",
        "1",
    )

    assert result.document.source_name == sample_pdf.name

    assert result.document.page_count == 2

    assert len(result.document.content_hash) == 64

    assert result.document.source_metadata[
        "pdf_coordinate_system"
    ] == "pymupdf_unrotated"


def test_pipeline_creates_hierarchy(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE003",
        "1",
    )

    assert result.hierarchy.node_count >= 1

    assert result.hierarchy.root_id == (
        result.document.root_id
    )


def test_pipeline_creates_passages(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE004",
        "1",
    )

    assert result.passage_count > 0

    assert result.recursive_split.passage_count > 0


def test_pipeline_enriches_nodes(
    pipeline,
    sample_pdf,
    models,
):

    llm, embedding_model = models

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE005",
        "1",
    )

    assert result.enrichment.enriched_count > 0

    assert llm.call_count > 0

    assert any(
        node.summary
        for node in result.enrichment.nodes
    )


def test_pipeline_embeds_every_node(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE006",
        "1",
    )

    assert (
        result.embedding_count
        == result.node_count
    )

    for node in result.index.iter_nodes(
        result.document.document_id
    ):

        embedding = result.index.get_embedding(
            node.node_id
        )

        assert len(embedding) == 3


def test_pipeline_preserves_original_source_text(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE007",
        "1",
    )

    for block in result.extraction.text_blocks:

        original = result.source_resolver.get_pdf_block_text(
            result.document.document_id,
            result.document.version,
            block.page_index,
            block.block_id,
        )

        assert original == block.original_text


def test_pipeline_leaf_evidence_ownership(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE008",
        "1",
    )

    for node in result.index.iter_nodes(
        result.document.document_id
    ):

        if node.is_leaf:

            assert result.index.get_passages_for_node(
                node.node_id
            )


def test_pipeline_internal_nodes_have_no_passages(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE009",
        "1",
    )

    for node in result.index.iter_nodes(
        result.document.document_id
    ):

        if not node.is_leaf:

            assert result.index.get_passages_for_node(
                node.node_id
            ) == []


def test_pipeline_rejects_missing_pdf(
    pipeline,
    tmp_path,
):

    with pytest.raises(FileNotFoundError):

        pipeline.process_pdf(
            tmp_path / "missing.pdf",
            "PIPE010",
            "1",
        )


@pytest.mark.parametrize(
    "document_id,version",
    [
        ("", "1"),
        ("PIPE011", ""),
        (None, "1"),
        ("PIPE011", None),
    ],
)
def test_pipeline_rejects_invalid_document_identity(
    pipeline,
    sample_pdf,
    document_id,
    version,
):

    with pytest.raises(ValueError):

        pipeline.process_pdf(
            sample_pdf,
            document_id,
            version,
        )


def test_pipeline_rejects_llm_failure(
    sample_pdf,
):

    class FailingLLM:

        def generate(
            self,
            prompt,
            max_tokens=1200,
        ):
            raise RuntimeError(
                "Simulated LLM failure."
            )

    pipeline = OfflinePipeline(
        llm=FailingLLM(),
        embedding_model=FakeEmbeddingModel(),
    )

    with pytest.raises(RuntimeError, match="LLM failure"):

        pipeline.process_pdf(
            sample_pdf,
            "PIPE012",
            "1",
        )


def test_pipeline_rejects_embedding_failure(
    sample_pdf,
):

    class FailingEmbeddingModel(FakeEmbeddingModel):

        def embed_documents(self, texts):

            raise RuntimeError(
                "Simulated embedding failure."
            )

    pipeline = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=FailingEmbeddingModel(),
    )

    with pytest.raises(
        RuntimeError,
        match="embedding failure",
    ):

        pipeline.process_pdf(
            sample_pdf,
            "PIPE013",
            "1",
        )


def test_pipeline_returns_consistent_counts(
    pipeline,
    sample_pdf,
):

    result = pipeline.process_pdf(
        sample_pdf,
        "PIPE014",
        "1",
    )

    assert result.node_count == len(
        result.enrichment.nodes
    )

    assert result.passage_count == len(
        result.recursive_split.passages
    )

    assert result.embedding_count == len(
        result.enrichment.nodes
    )
