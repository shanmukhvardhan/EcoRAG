
"""Tests for recursive provenance-aware hierarchy splitting."""

import pymupdf
import pytest

from ecorag.core.schemas import (
    Document,
    NodeType,
    SourceType,
    StructureCase,
    StructureOrigin,
)

from ecorag.core.validation import (
    validate_hierarchy,
    validate_passage_provenance,
)

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    build_document_hierarchy,
)

from ecorag.offline.passage_builder import (
    build_passages,
)

from ecorag.offline.recursive_splitter import (
    recursively_split_hierarchy,
)


@pytest.fixture
def long_document(tmp_path):

    path = tmp_path / "long_document.pdf"

    text = (
        "The first sentence describes the research method. "
        "The second sentence explains the experimental setup. "
        "The third sentence describes the collected evidence. "
        "The fourth sentence explains the validation process. "
        "The fifth sentence discusses the final results. "
        "The sixth sentence describes the limitations."
    )

    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_textbox(
        (72, 100, 520, 500),
        text,
        fontsize=11,
        lineheight=1.5,
    )

    doc.save(path)
    doc.close()

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    document = Document(
        document_id="RECURSIVE001",
        version="1",
        content_hash="recursive-test-hash",
        root_id="RECURSIVE001::root",
        title="Recursive Test Document",
        source_name="long_document.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.C,
        page_count=extraction.page_count,
    )

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    passages = build_passages(
        document,
        extraction,
        hierarchy,
        max_chars=2000,
    )

    return (
        document,
        extraction,
        hierarchy,
        passages,
        text,
    )


def test_recursive_split_creates_children(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    assert result.split_section_count >= 1
    assert result.passage_count > 1

    assert any(
        node.node_type == NodeType.CONTENT_CHUNK
        and node.metadata.get("semantic_split")
        for node in result.nodes
    )


def test_original_content_node_becomes_section(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    original_ids = {
        node.node_id
        for node in hierarchy.nodes
    }

    expanded = {
        node.node_id: node
        for node in result.nodes
    }

    promoted = [
        expanded[node_id]
        for node_id in original_ids
        if expanded[node_id].metadata.get(
            "semantic_split_parent"
        )
    ]

    assert promoted

    for node in promoted:
        assert node.node_type == NodeType.SECTION
        assert node.structure_origin == StructureOrigin.SEMANTIC_SPLIT
        assert node.children_ids


def test_child_nodes_have_valid_parents(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    for node in result.nodes:

        if not node.metadata.get("semantic_split"):
            continue

        parent = lookup[node.parent_id]

        assert node.node_id in parent.children_ids
        assert node.depth == parent.depth + 1


def test_hierarchy_passes_shared_validation(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    nodes = {
        node.node_id: node
        for node in result.nodes
    }

    validate_hierarchy(
        document,
        nodes,
    )


def test_all_passages_preserve_exact_evidence(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    for passage in result.passages:

        validate_passage_provenance(
            passage,
            document,
            result.resolver,
        )


def test_split_passages_respect_character_limit(long_document):

    document, extraction, hierarchy, passages, text = long_document

    limit = 65

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=limit,
    )

    split_passages = [
        passage
        for passage in result.passages
        if "::recursive::" in passage.passage_id
    ]

    assert split_passages

    assert all(
        len(passage.original_text) <= limit
        for passage in split_passages
    )


def test_source_text_can_be_reconstructed(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    # Verify the section path of every resulting passage.
    node_lookup = {
        node.node_id: node
        for node in result.nodes
    }

    for passage in result.passages:

        owner = node_lookup[passage.node_id]

        assert passage.section_path == (
            owner.title_path[:-1]
        )

    # Verify exact reconstruction of every original block.
    for block in extraction.text_blocks:

        block_passages = [
            passage
            for passage in result.passages
            if any(
                span.block_id == block.block_id
                for span in passage.source_spans
            )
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


def test_short_document_does_not_expand(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=2000,
    )

    assert result.split_section_count == 0

    assert len(result.nodes) == len(hierarchy.nodes)

    assert len(result.passages) == len(passages.passages)


def test_invalid_max_chars(long_document):

    document, extraction, hierarchy, passages, text = long_document

    with pytest.raises(ValueError):

        recursively_split_hierarchy(
            document,
            hierarchy,
            passages,
            max_chars=0,
        )


def test_source_block_mapping_is_preserved(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    expected = {
        block.block_id
        for block in extraction.text_blocks
        if block.original_text.strip()
    }

    assert set(
        result.source_block_to_chunk_nodes
    ) == expected


def test_split_child_is_content_leaf(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    for node in result.nodes:

        if node.metadata.get("semantic_split"):
            assert node.node_type == NodeType.CONTENT_CHUNK
            assert node.is_leaf


def test_split_result_has_unique_ids(long_document):

    document, extraction, hierarchy, passages, text = long_document

    result = recursively_split_hierarchy(
        document,
        hierarchy,
        passages,
        max_chars=65,
    )

    ids = [
        node.node_id
        for node in result.nodes
    ]

    assert len(ids) == len(set(ids))
