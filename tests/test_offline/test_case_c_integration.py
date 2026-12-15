
"""Integration tests for optional Case C semantic hierarchy induction."""

import json

import pymupdf
import pytest

from ecorag.core.schemas import (
    Document,
    EmbeddingConfig,
    NodeType,
    SourceType,
    StructureCase,
    StructureOrigin,
)

from ecorag.core.validation import validate_hierarchy

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    build_document_hierarchy,
)

from ecorag.offline.semantic_segmenter import (
    SemanticSegment,
    SemanticSegmenter,
)

from ecorag.offline.pipeline import OfflinePipeline

from ecorag.storage.index_bundle import (
    save_index_bundle,
    load_index_bundle,
)


class FakeLLM:
    """Deterministic model for offline integration tests."""

    def __init__(self):
        self.call_count = 0

    def generate(self, prompt, max_tokens=1200):

        self.call_count += 1

        return json.dumps({
            "summary": (
                "This section contains technical "
                "research information."
            ),
            "key_points": [
                "Technical research evidence.",
            ],
        })


class TopicEmbeddingModel:
    """Simulate distinct topics using normalized vectors."""

    def __init__(self):

        self.calls = []

        self._config = EmbeddingConfig(
            model_name="fake-embedding",
            model_revision="v1",
            dimension=3,
            normalized=True,
            representation_version=(
                "ecorag-node-semantic-v2-title-path"
            ),
        )

    @property
    def config(self):
        return self._config

    def embed_query(self, text):

        if "marine" in text.lower():
            return [0.0, 1.0, 0.0]

        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):

        self.calls.append(list(texts))

        return [
            self.embed_query(text)
            for text in texts
        ]


@pytest.fixture
def plain_pdf(tmp_path):
    """Create a heading-free PDF with two distinct topics."""

    path = tmp_path / "case_c_topics.pdf"

    texts = [
        (
            "Machine learning systems use numerical "
            "optimization to improve prediction accuracy "
            "across technical research applications."
        ),
        (
            "Machine learning algorithms estimate model "
            "parameters using training examples and "
            "mathematical optimization procedures."
        ),
        (
            "Marine ecosystems contain diverse organisms "
            "that interact through biological processes "
            "and environmental conditions."
        ),
        (
            "Marine research investigates ocean biodiversity "
            "and the relationships between organisms "
            "and their surrounding habitats."
        ),
    ]

    pdf = pymupdf.open()

    for text in texts:

        page = pdf.new_page(
            width=1200,
            height=842,
        )

        page.insert_text(
            (72, 120),
            text,
            fontsize=11,
        )

    pdf.save(path)
    pdf.close()

    return path


@pytest.fixture
def structured_pdf(tmp_path):
    """Create a document with reliable explicit headings."""

    path = tmp_path / "structured.pdf"

    pdf = pymupdf.open()

    for heading, text in [
        (
            "1. Introduction",
            "Research information and supporting evidence.",
        ),
        (
            "2. Methodology",
            "Experimental methods and evaluation procedures.",
        ),
    ]:

        page = pdf.new_page()

        page.insert_text(
            (72, 80),
            heading,
            fontname="hebo",
            fontsize=18,
        )

        page.insert_text(
            (72, 140),
            text,
            fontsize=11,
        )

    pdf.save(path)
    pdf.close()

    return path


@pytest.fixture
def plain_data(plain_pdf):

    extraction = PDFExtractor().extract(
        plain_pdf
    )

    assessment = assess_document_structure(
        plain_pdf,
        extraction,
    )

    assert assessment.structure_case == StructureCase.C

    assert len(extraction.text_blocks) == 4

    document = Document(
        document_id="CASEC001",
        version="1",
        content_hash="case-c-test-hash",
        root_id="CASEC001::root",
        title="Case C Research Document",
        source_name=plain_pdf.name,
        source_type=SourceType.PDF,
        structure_case=StructureCase.C,
        page_count=extraction.page_count,
    )

    return document, extraction, assessment


@pytest.fixture
def segments():

    return (
        SemanticSegment(
            start_index=0,
            end_index=2,
            boundary_similarity=None,
        ),
        SemanticSegment(
            start_index=2,
            end_index=4,
            boundary_similarity=0.0,
        ),
    )


@pytest.fixture
def induced_hierarchy(plain_data, segments):

    document, extraction, assessment = plain_data

    return build_document_hierarchy(
        document,
        extraction,
        assessment,
        semantic_segments=segments,
    )


@pytest.fixture
def case_c_pipeline():

    return OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=TopicEmbeddingModel(),
        passage_max_chars=1000,
        recursive_max_chars=1000,
        embedding_batch_size=4,
        enable_case_c_induction=True,
        semantic_segmenter=SemanticSegmenter(
            similarity_threshold=0.55,
            min_blocks=2,
            max_blocks=12,
            short_block_chars=80,
        ),
    )


@pytest.fixture
def case_c_result(case_c_pipeline, plain_pdf):

    return case_c_pipeline.process_pdf(
        plain_pdf,
        "CASEC_PIPELINE",
        "1",
    )


def test_case_c_creates_inferred_sections(
    induced_hierarchy,
):

    sections = [
        node
        for node in induced_hierarchy.nodes
        if node.node_type == NodeType.HEADING
    ]

    assert len(sections) == 2

    assert sections[0].local_title == (
        "Inferred section 1"
    )

    assert sections[1].local_title == (
        "Inferred section 2"
    )

    assert all(
        node.structure_origin == StructureOrigin.INFERRED
        for node in sections
    )

    assert all(
        node.parent_id == induced_hierarchy.root_id
        for node in sections
    )


def test_case_c_expected_node_counts(
    induced_hierarchy,
):

    # One root, two inferred sections and four leaves.
    assert induced_hierarchy.node_count == 7

    assert induced_hierarchy.leaf_count == 4


def test_case_c_preserves_every_source_block(
    plain_data,
    induced_hierarchy,
):

    document, extraction, assessment = plain_data

    assert list(
        induced_hierarchy.block_to_leaf
    ) == [
        block.block_id
        for block in extraction.text_blocks
    ]

    assert len(
        set(induced_hierarchy.block_to_leaf.values())
    ) == 4


def test_case_c_section_membership(
    plain_data,
    induced_hierarchy,
):

    document, extraction, assessment = plain_data

    lookup = {
        node.node_id: node
        for node in induced_hierarchy.nodes
    }

    for index, block in enumerate(
        extraction.text_blocks
    ):

        leaf_id = (
            induced_hierarchy.block_to_leaf[
                block.block_id
            ]
        )

        leaf = lookup[leaf_id]

        parent = lookup[leaf.parent_id]

        expected_section = (
            1 if index < 2 else 2
        )

        assert parent.local_title == (
            f"Inferred section {expected_section}"
        )

        assert leaf.is_leaf

        assert leaf.depth == 2


def test_case_c_title_paths(
    induced_hierarchy,
):

    lookup = {
        node.node_id: node
        for node in induced_hierarchy.nodes
    }

    for node in induced_hierarchy.nodes:

        if node.parent_id is None:
            continue

        parent = lookup[node.parent_id]

        assert node.title_path == (
            list(parent.title_path)
            + [node.local_title]
        )


def test_case_c_preserves_reading_order(
    plain_data,
    induced_hierarchy,
):

    document, extraction, assessment = plain_data

    leaves = [
        node
        for node in induced_hierarchy.nodes
        if node.is_leaf
    ]

    assert [
        node.metadata["source_block_id"]
        for node in leaves
    ] == [
        block.block_id
        for block in extraction.text_blocks
    ]

    orders = [
        node.order_index
        for node in induced_hierarchy.nodes
    ]

    assert orders == sorted(orders)

    assert len(orders) == len(set(orders))


def test_case_c_section_metadata(
    induced_hierarchy,
):

    sections = [
        node
        for node in induced_hierarchy.nodes
        if node.node_type == NodeType.HEADING
    ]

    first, second = sections

    assert first.metadata["induction_method"] == (
        "adjacent_block_cosine_v1"
    )

    assert first.metadata["start_block_index"] == 0
    assert first.metadata["end_block_index"] == 2
    assert first.metadata["block_count"] == 2

    assert first.metadata["boundary_similarity"] is None

    assert second.metadata["start_block_index"] == 2
    assert second.metadata["end_block_index"] == 4
    assert second.metadata["block_count"] == 2

    assert second.metadata["boundary_similarity"] == 0.0


def test_case_c_hierarchy_validation(
    plain_data,
    induced_hierarchy,
):

    document, extraction, assessment = plain_data

    validate_hierarchy(
        document,
        {
            node.node_id: node
            for node in induced_hierarchy.nodes
        },
    )


def test_case_c_default_remains_flat(
    plain_data,
):

    document, extraction, assessment = plain_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    assert result.node_count == 5

    assert result.leaf_count == 4

    assert all(
        node.parent_id == result.root_id
        for node in result.nodes
        if node.is_leaf
    )


@pytest.mark.parametrize(
    "ranges",
    [
        [(1, 4)],           # Missing first block.
        [(0, 2), (3, 4)],   # Gap.
        [(0, 3), (2, 4)],   # Overlap.
        [(0, 0), (0, 4)],   # Empty segment.
        [(0, 5)],           # Out of bounds.
        [(0, 3)],           # Incomplete coverage.
        [],                 # No coverage.
    ],
)
def test_invalid_segments_rejected(
    plain_data,
    ranges,
):

    document, extraction, assessment = plain_data

    invalid_segments = tuple(
        SemanticSegment(
            start_index=start,
            end_index=end,
            boundary_similarity=None,
        )
        for start, end in ranges
    )

    with pytest.raises(ValueError):

        build_document_hierarchy(
            document,
            extraction,
            assessment,
            semantic_segments=invalid_segments,
        )


def test_semantic_segments_rejected_for_case_b(
    structured_pdf,
):

    extraction = PDFExtractor().extract(
        structured_pdf
    )

    assessment = assess_document_structure(
        structured_pdf,
        extraction,
    )

    assert assessment.structure_case == StructureCase.B

    document = Document(
        document_id="CASEB001",
        version="1",
        content_hash="case-b-test-hash",
        root_id="CASEB001::root",
        title="Structured Research Document",
        source_name=structured_pdf.name,
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=extraction.page_count,
    )

    with pytest.raises(
        ValueError,
        match="only for Case C",
    ):

        build_document_hierarchy(
            document,
            extraction,
            assessment,
            semantic_segments=(
                SemanticSegment(
                    start_index=0,
                    end_index=len(extraction.text_blocks),
                    boundary_similarity=None,
                ),
            ),
        )


def test_case_c_pipeline_creates_semantic_sections(
    case_c_result,
):

    assert (
        case_c_result.assessment.structure_case
        == StructureCase.C
    )

    sections = [
        node
        for node in case_c_result.hierarchy.nodes
        if node.node_type == NodeType.HEADING
    ]

    assert len(sections) == 2

    assert case_c_result.hierarchy.node_count == 7

    assert case_c_result.hierarchy.leaf_count == 4


def test_case_c_pipeline_preserves_original_text(
    case_c_result,
):

    for block in case_c_result.extraction.text_blocks:

        restored = (
            case_c_result.source_resolver.get_pdf_block_text(
                case_c_result.document.document_id,
                case_c_result.document.version,
                block.page_index,
                block.block_id,
            )
        )

        assert restored == block.original_text


def test_case_c_pipeline_leaf_ownership(
    case_c_result,
):

    for node in case_c_result.index.iter_nodes(
        case_c_result.document.document_id
    ):

        passages = (
            case_c_result.index.get_passages_for_node(
                node.node_id
            )
        )

        if node.is_leaf:
            assert passages

        else:
            assert passages == []


def test_case_c_pipeline_embedding_coverage(
    case_c_result,
):

    assert (
        case_c_result.embedding_count
        == case_c_result.node_count
    )

    for node in case_c_result.index.iter_nodes(
        case_c_result.document.document_id
    ):

        embedding = (
            case_c_result.index.get_embedding(
                node.node_id
            )
        )

        assert len(embedding) == 3


def test_case_c_pipeline_enriches_sections(
    case_c_result,
):

    sections = [
        node
        for node in case_c_result.enrichment.nodes
        if node.node_type == NodeType.HEADING
    ]

    assert len(sections) == 2

    assert all(
        node.summary.strip()
        for node in sections
    )

    assert all(
        node.key_points
        for node in sections
    )

    assert (
        case_c_result.enrichment.enriched_count
        == case_c_result.node_count
    )


def test_case_c_temporary_embeddings_not_indexed(
    case_c_result,
    case_c_pipeline,
):

    model = case_c_pipeline.embedding_model

    assert model.calls[0] == [
        block.original_text
        for block in case_c_result.extraction.text_blocks
    ]

    total_embedded_inputs = sum(
        len(batch)
        for batch in model.calls
    )

    assert total_embedded_inputs == (
        len(case_c_result.extraction.text_blocks)
        + case_c_result.embedding_count
    )


def test_case_c_disabled_pipeline(
    plain_pdf,
):

    model = TopicEmbeddingModel()

    pipeline = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=model,
    )

    result = pipeline.process_pdf(
        plain_pdf,
        "CASEC_DISABLED",
        "1",
    )

    assert result.assessment.structure_case == StructureCase.C

    assert result.hierarchy.node_count == 5

    assert not any(
        node.node_type == NodeType.HEADING
        for node in result.hierarchy.nodes
    )

    assert sum(
        len(batch)
        for batch in model.calls
    ) == result.embedding_count


def test_case_b_unchanged_when_induction_enabled(
    structured_pdf,
):

    disabled_model = TopicEmbeddingModel()
    enabled_model = TopicEmbeddingModel()

    disabled = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=disabled_model,
        enable_case_c_induction=False,
    ).process_pdf(
        structured_pdf,
        "CASEB_COMPARE",
        "1",
    )

    enabled = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=enabled_model,
        enable_case_c_induction=True,
    ).process_pdf(
        structured_pdf,
        "CASEB_COMPARE",
        "1",
    )

    assert enabled.assessment.structure_case == StructureCase.B

    assert enabled.hierarchy.nodes == (
        disabled.hierarchy.nodes
    )

    assert enabled.hierarchy.block_to_leaf == (
        disabled.hierarchy.block_to_leaf
    )

    assert enabled.node_count == disabled.node_count

    assert enabled.passage_count == disabled.passage_count

    assert enabled.embedding_count == disabled.embedding_count

    assert enabled_model.calls == disabled_model.calls


def test_case_c_embedding_count_mismatch(
    plain_pdf,
):

    class InvalidEmbeddingModel(TopicEmbeddingModel):

        def embed_documents(self, texts):
            return []

    pipeline = OfflinePipeline(
        llm=FakeLLM(),
        embedding_model=InvalidEmbeddingModel(),
        enable_case_c_induction=True,
    )

    with pytest.raises(
        ValueError,
        match="Case C embedding count mismatch",
    ):

        pipeline.process_pdf(
            plain_pdf,
            "CASEC_INVALID",
            "1",
        )


def test_case_c_invalid_enable_flag():

    with pytest.raises(
        ValueError,
        match="must be a boolean",
    ):

        OfflinePipeline(
            llm=FakeLLM(),
            embedding_model=TopicEmbeddingModel(),
            enable_case_c_induction="true",
        )


def test_case_c_bundle_roundtrip(
    case_c_result,
    tmp_path,
):

    output = tmp_path / "case_c_bundle"

    save_index_bundle(
        index=case_c_result.index,
        document_id=case_c_result.document.document_id,
        extraction=case_c_result.extraction,
        output_directory=output,
    )

    restored = load_index_bundle(output)

    assert restored.document_id == (
        case_c_result.document.document_id
    )

    assert restored.document_version == "1"

    nodes = list(
        restored.index.iter_nodes(
            restored.document_id
        )
    )

    assert len(nodes) == case_c_result.node_count

    sections = [
        node
        for node in nodes
        if node.node_type == NodeType.HEADING
    ]

    assert len(sections) == 2

    assert all(
        node.structure_origin == StructureOrigin.INFERRED
        for node in sections
    )

    for block in case_c_result.extraction.text_blocks:

        restored_text = (
            restored.resolver.get_pdf_block_text(
                restored.document_id,
                restored.document_version,
                block.page_index,
                block.block_id,
            )
        )

        assert restored_text == block.original_text
