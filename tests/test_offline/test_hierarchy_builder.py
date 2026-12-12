
"""Tests for EcoRag PDF hierarchy construction."""

import pymupdf
import pytest

from ecorag.core.schemas import (
    Document,
    NodeType,
    SourceType,
    StructureCase,
)

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    HierarchyBuilder,
    build_document_hierarchy,
)


def create_structured_pdf(path):
    """Create a PDF containing numbered sections."""

    doc = pymupdf.open()

    pages = [
        ("1. Introduction", "Introduction content."),
        ("2. Methodology", "Methodology content."),
        ("2.1 Data Collection", "Data collection content."),
        ("2.2 Experimental Setup", "Experimental setup content."),
        ("3. Results", "Results content."),
    ]

    for heading, paragraph in pages:

        page = doc.new_page()

        page.insert_text(
            (72, 90),
            heading,
            fontname="hebo",
            fontsize=18,
        )

        page.insert_text(
            (72, 140),
            paragraph,
            fontsize=11,
        )

    doc.save(path)
    doc.close()

    return path


def create_introductory_pdf(path):
    """Create a PDF with content before its first heading."""

    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (72, 80),
        "Research paper introduction.",
        fontsize=11,
    )

    page.insert_text(
        (72, 150),
        "1. Introduction",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 210),
        "Introduction body content.",
        fontsize=11,
    )

    doc.save(path)
    doc.close()

    return path


def create_plain_pdf(path):
    """Create a PDF without heading candidates."""

    doc = pymupdf.open()

    for text in [
        "General technical information.",
        "Further technical information.",
    ]:

        page = doc.new_page()

        page.insert_text(
            (72, 120),
            text,
            fontsize=11,
        )

    doc.save(path)
    doc.close()

    return path


@pytest.fixture
def structured_data(tmp_path):

    path = tmp_path / "structured.pdf"

    create_structured_pdf(path)

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    document = Document(
        document_id="DOC001",
        version="1",
        content_hash="test-hash",
        root_id="DOC001::root",
        title="Research Paper",
        source_name="structured.pdf",
        source_type=SourceType.PDF,
        structure_case=assessment.structure_case,
        page_count=extraction.page_count,
    )

    return document, extraction, assessment


def test_root_node_created(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    root = result.nodes[0]

    assert root.node_id == result.root_id
    assert root.node_type == NodeType.ROOT
    assert root.parent_id is None
    assert root.depth == 0


def test_heading_nodes_created(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    headings = [
        node
        for node in result.nodes
        if node.node_type == NodeType.HEADING
    ]

    assert len(headings) == 5

    assert headings[0].local_title == "1. Introduction"
    assert headings[-1].local_title == "3. Results"


def test_heading_hierarchy(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    lookup = {
        node.local_title: node
        for node in result.nodes
        if node.node_type == NodeType.HEADING
    }

    methodology = lookup["2. Methodology"]
    data_collection = lookup["2.1 Data Collection"]
    experimental = lookup["2.2 Experimental Setup"]
    results = lookup["3. Results"]

    assert data_collection.parent_id == methodology.node_id
    assert experimental.parent_id == methodology.node_id

    assert results.parent_id == result.root_id


def test_document_order_preserved(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    indexes = [
        node.order_index
        for node in result.nodes
    ]

    assert indexes == sorted(indexes)
    assert len(indexes) == len(set(indexes))


def test_title_path_propagation(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    data_collection = next(
        node
        for node in result.nodes
        if node.local_title == "2.1 Data Collection"
    )

    assert data_collection.title_path == [
        "Research Paper",
        "2. Methodology",
        "2.1 Data Collection",
    ]


def test_all_source_blocks_are_preserved(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    assert (
        len(result.block_to_leaf)
        == len(extraction.text_blocks)
    )

    assert set(result.block_to_leaf) == {
        block.block_id
        for block in extraction.text_blocks
    }


def test_all_mapped_nodes_are_leaf_nodes(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    for node_id in result.block_to_leaf.values():

        node = lookup[node_id]

        assert node.node_type == NodeType.CONTENT_CHUNK
        assert node.is_leaf


def test_every_nonroot_node_has_valid_parent(structured_data):

    document, extraction, assessment = structured_data

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    for node in result.nodes:

        if node.node_type == NodeType.ROOT:
            continue

        assert node.parent_id in lookup

        parent = lookup[node.parent_id]

        assert node.node_id in parent.children_ids


def test_introductory_content_preserved(tmp_path):

    path = tmp_path / "intro.pdf"

    create_introductory_pdf(path)

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    document = Document(
        document_id="DOC002",
        version="1",
        content_hash="intro-hash",
        root_id="DOC002::root",
        title="Introductory Paper",
        source_name="intro.pdf",
        source_type=SourceType.PDF,
        structure_case=assessment.structure_case,
        page_count=extraction.page_count,
    )

    result = HierarchyBuilder().build(
        document,
        extraction,
        assessment,
    )

    lookup = {
        node.node_id: node
        for node in result.nodes
    }

    intro_block = next(
        block
        for block in extraction.text_blocks
        if "Research paper introduction"
        in block.original_text
    )

    intro_node_id = result.block_to_leaf[
        intro_block.block_id
    ]

    intro_node = lookup[intro_node_id]

    assert intro_node.parent_id == result.root_id


def test_plain_document_still_gets_hierarchy(tmp_path):

    path = tmp_path / "plain.pdf"

    create_plain_pdf(path)

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    assert assessment.structure_case == StructureCase.C

    document = Document(
        document_id="DOC003",
        version="1",
        content_hash="plain-hash",
        root_id="DOC003::root",
        title="Plain Document",
        source_name="plain.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.C,
        page_count=extraction.page_count,
    )

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    assert len(result.nodes) >= 3

    assert len(result.block_to_leaf) == len(
        extraction.text_blocks
    )


def test_empty_document_creates_root(tmp_path):

    path = tmp_path / "empty.pdf"

    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()

    extraction = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        extraction,
    )

    document = Document(
        document_id="DOC004",
        version="1",
        content_hash="empty-hash",
        root_id="DOC004::root",
        title="Empty Document",
        source_name="empty.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.C,
        page_count=1,
    )

    result = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    assert result.node_count == 1
    assert result.leaf_count == 1
    assert result.block_to_leaf == {}


def test_document_page_count_mismatch(structured_data):

    document, extraction, assessment = structured_data

    document.page_count = 999

    with pytest.raises(ValueError):

        build_document_hierarchy(
            document,
            extraction,
            assessment,
        )
