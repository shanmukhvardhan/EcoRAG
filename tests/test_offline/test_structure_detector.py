
"""Tests for EcoRag PDF structure detection."""

import pymupdf
import pytest

from ecorag.core.schemas import StructureCase

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    extract_pdf_toc,
    detect_heading_candidates,
    assess_document_structure,
)


def create_heading_pdf(path, with_bookmarks=False):
    """Create a structured research-paper PDF."""

    doc = pymupdf.open()

    sections = [
        ("1. Introduction", "Introduction body content."),
        ("2. Methodology", "Methodology body content."),
        ("2.1 Data Collection", "Data collection details."),
        ("3. Results", "Results body content."),
    ]

    for heading, paragraph in sections:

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

    if with_bookmarks:

        doc.set_toc([
            [1, "1. Introduction", 1],
            [1, "2. Methodology", 2],
            [2, "2.1 Data Collection", 3],
            [1, "3. Results", 4],
        ])

    doc.save(path)
    doc.close()

    return path


def create_plain_pdf(path):
    """Create a PDF without usable headings."""

    doc = pymupdf.open()

    paragraphs = [
        "This document contains general information.",
        "The next paragraph explains the research process.",
        "Further information is provided about the results.",
    ]

    for paragraph in paragraphs:

        page = doc.new_page()

        page.insert_text(
            (72, 120),
            paragraph,
            fontsize=11,
        )

    doc.save(path)
    doc.close()

    return path


# ---------------------------------------------
# ToC extraction
# ---------------------------------------------


def test_extract_bookmark_toc(tmp_path):

    path = tmp_path / "bookmark_toc.pdf"

    create_heading_pdf(
        path,
        with_bookmarks=True,
    )

    entries = extract_pdf_toc(path)

    assert len(entries) == 4

    assert entries[0].title == "1. Introduction"
    assert entries[0].level == 1
    assert entries[0].target_page_index == 0
    assert entries[0].source_kind == "bookmark"


def test_extract_printed_toc(tmp_path):

    path = tmp_path / "printed_toc.pdf"

    doc = pymupdf.open()

    toc_page = doc.new_page()

    toc_page.insert_text(
        (72, 80),
        "TABLE OF CONTENTS",
        fontname="hebo",
        fontsize=18,
    )

    toc_page.insert_text(
        (72, 130),
        "1. Introduction .......... 2",
        fontsize=11,
    )

    toc_page.insert_text(
        (72, 160),
        "2. Methodology .......... 3",
        fontsize=11,
    )

    for heading in [
        "1. Introduction",
        "2. Methodology",
    ]:

        page = doc.new_page()

        page.insert_text(
            (72, 90),
            heading,
            fontname="hebo",
            fontsize=18,
        )

        page.insert_text(
            (72, 140),
            "Supporting body content.",
            fontsize=11,
        )

    doc.save(path)
    doc.close()

    result = PDFExtractor().extract(path)

    entries = extract_pdf_toc(path, result)

    assert len(entries) == 2

    assert entries[0].title == "1. Introduction"
    assert entries[0].source_kind == "printed"
    assert entries[0].source_page_index == 0
    assert entries[0].printed_page_label == "2"


def test_no_toc_returns_empty_tuple(tmp_path):

    path = tmp_path / "no_toc.pdf"

    create_heading_pdf(path)

    assert extract_pdf_toc(path) == ()


def test_missing_pdf_raises_error(tmp_path):

    path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf_toc(path)


# ---------------------------------------------
# Heading detection
# ---------------------------------------------


def test_detect_numbered_headings(tmp_path):

    path = tmp_path / "headings.pdf"

    create_heading_pdf(path)

    result = PDFExtractor().extract(path)

    headings = detect_heading_candidates(result)

    assert len(headings) == 4

    assert headings[0].text == "1. Introduction"
    assert headings[0].heading_level == 1

    assert headings[2].text == "2.1 Data Collection"
    assert headings[2].heading_level == 2


def test_heading_formatting_detected(tmp_path):

    path = tmp_path / "formatting.pdf"

    create_heading_pdf(path)

    result = PDFExtractor().extract(path)

    headings = detect_heading_candidates(result)

    heading = headings[0]

    assert heading.is_bold
    assert heading.font_size == 18
    assert heading.score >= 4


def test_heading_reasons_are_recorded(tmp_path):

    path = tmp_path / "reasons.pdf"

    create_heading_pdf(path)

    result = PDFExtractor().extract(path)

    headings = detect_heading_candidates(result)

    heading = headings[0]

    assert "explicit_numbering" in heading.reasons
    assert "larger_font" in heading.reasons
    assert "bold_formatting" in heading.reasons


def test_plain_paragraphs_not_classified_as_headings(tmp_path):

    path = tmp_path / "plain.pdf"

    create_plain_pdf(path)

    result = PDFExtractor().extract(path)

    headings = detect_heading_candidates(result)

    assert len(headings) == 0


# ---------------------------------------------
# Document structure classification
# ---------------------------------------------


def test_case_a_toc_and_headings(tmp_path):

    path = tmp_path / "case_a.pdf"

    create_heading_pdf(
        path,
        with_bookmarks=True,
    )

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    assert assessment.structure_case == StructureCase.A

    assert assessment.toc_present
    assert assessment.usable_headings_present

    assert len(assessment.heading_candidates) == 4
    assert len(assessment.matched_toc_titles) == 4


def test_case_b_headings_without_toc(tmp_path):

    path = tmp_path / "case_b.pdf"

    create_heading_pdf(path)

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    assert assessment.structure_case == StructureCase.B

    assert not assessment.toc_present
    assert assessment.usable_headings_present


def test_case_c_no_usable_headings(tmp_path):

    path = tmp_path / "case_c.pdf"

    create_plain_pdf(path)

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    assert assessment.structure_case == StructureCase.C

    assert not assessment.toc_present
    assert not assessment.usable_headings_present


def test_printed_toc_case_a(tmp_path):

    path = tmp_path / "printed_case_a.pdf"

    doc = pymupdf.open()

    toc_page = doc.new_page()

    toc_page.insert_text(
        (72, 80),
        "CONTENTS",
        fontname="hebo",
        fontsize=18,
    )

    toc_page.insert_text(
        (72, 130),
        "1. Introduction .......... 2",
        fontsize=11,
    )

    page = doc.new_page()

    page.insert_text(
        (72, 90),
        "1. Introduction",
        fontname="hebo",
        fontsize=18,
    )

    page.insert_text(
        (72, 140),
        "This is the introduction.",
        fontsize=11,
    )

    doc.save(path)
    doc.close()

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    assert assessment.structure_case == StructureCase.A

    # The printed ToC page must not be mistaken
    # for a body-heading page.
    assert all(
        heading.page_index != 0
        for heading in assessment.heading_candidates
    )


def test_heading_toc_match_is_recorded(tmp_path):

    path = tmp_path / "toc_match.pdf"

    create_heading_pdf(
        path,
        with_bookmarks=True,
    )

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    matched = [
        heading
        for heading in assessment.heading_candidates
        if heading.matched_toc
    ]

    assert len(matched) == 4


def test_assessment_has_explanation(tmp_path):

    path = tmp_path / "explanation.pdf"

    create_heading_pdf(path)

    result = PDFExtractor().extract(path)

    assessment = assess_document_structure(
        path,
        result,
    )

    assert assessment.rationale
    assert "headings" in assessment.rationale.lower()
