
"""Regression tests for PDF structure detection reliability."""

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
    TOCEntry,
    _heading_level,
    _normalise_title,
    _parse_printed_toc_line,
    _is_caption,
    detect_heading_candidates,
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    build_document_hierarchy,
)

from ecorag.offline.passage_builder import (
    build_passages,
)


# ==================================================
# Heading numbering reliability
# ==================================================


@pytest.mark.parametrize(
    "text",
    [
        "A new research method",
        "I propose a new approach",
        "a general description",
        "i investigate this problem",
        "B is a matrix",
        "X represents the input",
    ],
)
def test_ordinary_alphabetic_prefix_not_numbered(text):

    assert _heading_level(text) is None


@pytest.mark.parametrize(
    "text,expected_level",
    [
        ("1. Introduction", 1),
        ("2.1 Data Collection", 2),
        ("2.1.3 Evaluation", 3),
        ("Chapter 3 Results", 1),
        ("Section 2 Methods", 1),
        ("A. Appendix", 1),
        ("B) Experimental Details", 1),
        ("A.1 Additional Results", 2),
        ("B.2.1 Further Analysis", 3),
    ],
)
def test_valid_heading_numbering(
    text,
    expected_level,
):

    assert _heading_level(text) == expected_level


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A new approach", "a new approach"),
        ("I propose a method", "i propose a method"),
        ("A. Appendix", "appendix"),
        ("2.1 Data Collection", "data collection"),
    ],
)
def test_title_normalization_preserves_meaning(
    text,
    expected,
):

    assert _normalise_title(text) == expected


# ==================================================
# Caption recognition
# ==================================================


@pytest.mark.parametrize(
    "text",
    [
        "Figure 1: Model architecture",
        "Fig. 2. Experimental results",
        "Table 3: Dataset statistics",
        "TABLE 4 Performance comparison",
        "Figure 2.1: Retrieval architecture",
        "Figure S1: Additional analysis",
        "Table A.1: Supplementary results",
        "Algorithm 1: Evidence expansion",
        "Listing 2: Implementation details",
    ],
)
def test_numbered_captions_recognized(text):

    assert _is_caption(text)


@pytest.mark.parametrize(
    "text",
    [
        "Figure analysis methods",
        "Table construction methodology",
        "Algorithm design",
        "Experimental results",
        "1. Introduction",
        "Tabletop experiments",
    ],
)
def test_non_caption_text_not_filtered(text):

    assert not _is_caption(text)


# ==================================================
# Printed ToC parsing reliability
# ==================================================


@pytest.mark.parametrize(
    "line,expected",
    [
        (
            "1. Introduction .......... 2",
            ("1. Introduction", "2"),
        ),
        (
            "2. Methodology     15",
            ("2. Methodology", "15"),
        ),
        (
            "3. Results\t25",
            ("3. Results", "25"),
        ),
        (
            "Preface \u00b7\u00b7\u00b7\u00b7 iv",
            ("Preface", "iv"),
        ),
        (
            "4. Discussion \u2026 32",
            ("4. Discussion", "32"),
        ),
        (
            "5. Conclusion . . . . 40",
            ("5. Conclusion", "40"),
        ),
        (
            "Appendix A        51",
            ("Appendix A", "51"),
        ),
        (
            "  Research   Methods     12  ",
            ("Research Methods", "12"),
        ),
    ],
)
def test_printed_toc_formats(
    line,
    expected,
):

    assert _parse_printed_toc_line(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        "",
        "Ordinary paragraph",
        "The model was trained for 20",
        "Introduction",
        "Results .... unknown",
    ],
)
def test_invalid_toc_lines_rejected(line):

    assert _parse_printed_toc_line(line) is None


# ==================================================
# Real PDF fixtures
# ==================================================


@pytest.fixture
def reliability_pdf(tmp_path):

    path = tmp_path / "structure_reliability.pdf"

    pdf = pymupdf.open()

    page = pdf.new_page(
        width=1000,
        height=842,
    )

    page.insert_text(
        (72, 80),
        "1. Methodology",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 140),
        "A new approach uses hierarchical retrieval",
        fontsize=11,
    )

    page.insert_text(
        (72, 200),
        "I propose an evidence assessment method",
        fontsize=11,
    )

    page.insert_text(
        (72, 260),
        "Figure 1: Model architecture",
        fontname="hebo",
        fontsize=16,
    )

    page.insert_text(
        (72, 320),
        "Table 1: Dataset statistics",
        fontname="hebo",
        fontsize=16,
    )

    page.insert_text(
        (72, 380),
        "The experiment evaluates evidence recovery.",
        fontsize=11,
    )

    page.insert_text(
        (72, 440),
        "Supporting information is preserved.",
        fontsize=11,
    )

    page.insert_text(
        (72, 500),
        "The retrieval process uses document structure.",
        fontsize=11,
    )

    pdf.save(path)
    pdf.close()

    return path


@pytest.fixture
def reliability_data(reliability_pdf):

    extraction = PDFExtractor().extract(
        reliability_pdf
    )

    assessment = assess_document_structure(
        reliability_pdf,
        extraction,
    )

    document = Document(
        document_id="RELIABILITY001",
        version="1",
        content_hash="reliability-test-hash",
        root_id="RELIABILITY001::root",
        title="Research Reliability Document",
        source_name=reliability_pdf.name,
        source_type=SourceType.PDF,
        structure_case=assessment.structure_case,
        page_count=extraction.page_count,
    )

    return document, extraction, assessment


# ==================================================
# End-to-end structure reliability
# ==================================================


def test_false_alphabetic_headings_rejected(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    headings = [
        heading.text
        for heading in assessment.heading_candidates
    ]

    assert not any(
        text.startswith("A new approach")
        for text in headings
    )

    assert not any(
        text.startswith("I propose")
        for text in headings
    )


def test_formatted_captions_not_headings(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    assert not any(
        _is_caption(heading.text)
        for heading in assessment.heading_candidates
    )


def test_actual_heading_preserved(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    assert assessment.structure_case == StructureCase.B

    assert [
        heading.text
        for heading in assessment.heading_candidates
    ] == ["1. Methodology"]


def test_explicit_toc_caption_match_preserved(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    headings = detect_heading_candidates(
        extraction,
        toc_entries=(
            TOCEntry(
                level=1,
                title="Figure 1: Model architecture",
                source_kind="bookmark",
                target_page_index=0,
            ),
        ),
    )

    matching = [
        heading
        for heading in headings
        if heading.text == "Figure 1: Model architecture"
    ]

    assert len(matching) == 1

    assert matching[0].matched_toc


def test_caption_source_blocks_preserved(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    lookup = {
        node.node_id: node
        for node in hierarchy.nodes
    }

    captions = [
        block
        for block in extraction.text_blocks
        if _is_caption(block.original_text)
    ]

    assert len(captions) == 2

    for block in captions:

        assert block.block_id in hierarchy.block_to_leaf

        leaf = lookup[
            hierarchy.block_to_leaf[block.block_id]
        ]

        assert leaf.is_leaf

        assert leaf.node_type == NodeType.CONTENT_CHUNK

        parent = lookup[leaf.parent_id]

        assert parent.local_title == "1. Methodology"


def test_caption_original_evidence_preserved(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    result = build_passages(
        document,
        extraction,
        hierarchy,
        max_chars=1000,
    )

    captions = [
        block
        for block in extraction.text_blocks
        if _is_caption(block.original_text)
    ]

    assert len(captions) == 2

    for block in captions:

        leaf_id = hierarchy.block_to_leaf[
            block.block_id
        ]

        owned_passages = [
            passage
            for passage in result.passages
            if passage.node_id == leaf_id
        ]

        assert owned_passages

        reconstructed = "".join(
            passage.original_text
            for passage in owned_passages
        )

        assert reconstructed == block.original_text

        restored = result.resolver.get_pdf_block_text(
            document.document_id,
            document.version,
            block.page_index,
            block.block_id,
        )

        assert restored == block.original_text


def test_standalone_heading_remains_evidence(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    result = build_passages(
        document,
        extraction,
        hierarchy,
        max_chars=1000,
    )

    heading_block = next(
        block
        for block in extraction.text_blocks
        if block.original_text.strip() == "1. Methodology"
    )

    leaf_id = hierarchy.block_to_leaf[
        heading_block.block_id
    ]

    owned_passages = [
        passage
        for passage in result.passages
        if passage.node_id == leaf_id
    ]

    assert owned_passages

    assert "".join(
        passage.original_text
        for passage in owned_passages
    ) == heading_block.original_text


def test_all_original_blocks_remain_mapped(
    reliability_data,
):

    document, extraction, assessment = reliability_data

    hierarchy = build_document_hierarchy(
        document,
        extraction,
        assessment,
    )

    assert set(hierarchy.block_to_leaf) == {
        block.block_id
        for block in extraction.text_blocks
    }

    assert len(
        set(hierarchy.block_to_leaf.values())
    ) == len(extraction.text_blocks)
