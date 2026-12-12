
"""Tests for EcoRag passage construction and source preservation."""

import pymupdf
import pytest

from ecorag.core.schemas import (
    Document,
    SourceType,
    StructureCase,
)

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    build_document_hierarchy,
)

from ecorag.offline.passage_builder import (
    PassageBuilder,
    build_passages,
    split_text_ranges,
)


@pytest.fixture
def pipeline_data(tmp_path):

    path = tmp_path / "passage_test.pdf"

    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text(
        (72, 80),
        "1. Introduction",
        fontname="hebo",
        fontsize=18,
    )

    body = (
        "EcoRag preserves original PDF evidence. "
        "Each passage receives exact source offsets. "
        "The source resolver verifies every passage. "
        "This supports trustworthy retrieval."
    )

    page.insert_text(
        (72, 140),
        body,
        fontsize=11,
    )

    doc.save(path)
    doc.close()

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    document = Document(
        document_id="PASSAGE001",
        version="1",
        content_hash="passage-test-hash",
        root_id="PASSAGE001::root",
        title="Passage Test Document",
        source_name="passage_test.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=extraction.page_count,
    )

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    return document, extraction, hierarchy


def test_build_passages(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    assert result.passage_count > 0
    assert result.resolver is not None


def test_passage_document_identity(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    for passage in result.passages:
        assert passage.document_id == document.document_id


def test_passage_has_valid_owner(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    leaf_ids = set(
        hierarchy.block_to_leaf.values()
    )

    for passage in result.passages:
        assert passage.node_id in leaf_ids


def test_passage_source_offsets(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    for passage in result.passages:

        span = passage.source_spans[0]

        assert span.char_start >= 0
        assert span.char_end > span.char_start


def test_passage_text_matches_source(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    for passage in result.passages:

        span = passage.source_spans[0]

        source_text = result.resolver.get_pdf_block_text(
            document.document_id,
            document.version,
            span.page_index,
            span.block_id,
        )

        assert (
            source_text[span.char_start:span.char_end]
            == passage.original_text
        )


def test_all_source_blocks_preserved(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    passage_block_ids = {
        passage.source_spans[0].block_id
        for passage in result.passages
    }

    expected_block_ids = {
        block.block_id
        for block in extraction.text_blocks
        if block.original_text.strip()
    }

    assert passage_block_ids == expected_block_ids


def test_chunk_reconstruction_is_exact(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
        max_chars=55,
    )

    for block in extraction.text_blocks:

        if not block.original_text.strip():
            continue

        block_passages = [
            passage
            for passage in result.passages
            if passage.source_spans[0].block_id
            == block.block_id
        ]

        block_passages.sort(
            key=lambda passage:
            passage.source_spans[0].char_start
        )

        reconstructed = "".join(
            passage.original_text
            for passage in block_passages
        )

        assert reconstructed == block.original_text


def test_chunk_offsets_cover_original_block(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
        max_chars=55,
    )

    for block in extraction.text_blocks:

        block_passages = [
            passage
            for passage in result.passages
            if passage.source_spans[0].block_id
            == block.block_id
        ]

        if not block_passages:
            continue

        block_passages.sort(
            key=lambda passage:
            passage.source_spans[0].char_start
        )

        assert (
            block_passages[0].source_spans[0].char_start
            == 0
        )

        assert (
            block_passages[-1].source_spans[0].char_end
            == len(block.original_text)
        )

        for previous, current in zip(
            block_passages,
            block_passages[1:],
        ):

            assert (
                previous.source_spans[0].char_end
                == current.source_spans[0].char_start
            )


def test_passage_section_path(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    assert all(
        passage.section_path
        for passage in result.passages
    )


def test_passage_order_is_sequential(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    assert [
        passage.order_index
        for passage in result.passages
    ] == list(range(result.passage_count))


def test_sentence_aware_chunking():

    text = (
        "First sentence. "
        "Second sentence. "
        "Third sentence."
    )

    ranges = split_text_ranges(
        text,
        max_chars=25,
    )

    chunks = [
        text[start:end]
        for start, end in ranges
    ]

    assert "".join(chunks) == text
    assert len(chunks) > 1


def test_chunking_preserves_whitespace():

    text = (
        "  First sentence.  "
        "Second sentence.\n"
        "Third sentence. "
    )

    ranges = split_text_ranges(
        text,
        max_chars=15,
    )

    reconstructed = "".join(
        text[start:end]
        for start, end in ranges
    )

    assert reconstructed == text


def test_chunking_invalid_max_chars():

    with pytest.raises(ValueError):
        split_text_ranges("Some text", 0)


def test_chunking_empty_text():

    assert split_text_ranges("") == []


def test_invalid_document_type(pipeline_data):

    document, extraction, hierarchy = pipeline_data

    document.source_type = SourceType.BENCHMARK

    with pytest.raises(ValueError):

        PassageBuilder().build(
            document,
            extraction,
            hierarchy,
        )


def test_passage_section_path_excludes_owner_title(
    pipeline_data,
):
    """Verify passage section paths exclude the leaf title."""

    document, extraction, hierarchy = pipeline_data

    result = build_passages(
        document,
        extraction,
        hierarchy,
    )

    node_lookup = {
        node.node_id: node
        for node in hierarchy.nodes
    }

    for passage in result.passages:

        owner = node_lookup[passage.node_id]

        assert passage.section_path == (
            owner.title_path[:-1]
        )
