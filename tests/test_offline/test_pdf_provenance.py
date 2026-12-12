
"""Tests for PDF source registration and provenance."""

import pymupdf
import pytest

from ecorag.core.schemas import (
    Document,
    Passage,
    SourceType,
    StructureCase,
)

from ecorag.core.validation import (
    validate_passage_provenance,
    reconstruct_passage_text,
    PassageValidationError,
)

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.pdf_provenance import (
    register_pdf_source_blocks,
    create_pdf_source_span,
    build_pdf_source_metadata,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


@pytest.fixture
def resolver():
    return InMemorySourceTextResolver()


@pytest.fixture
def extracted_pdf(tmp_path):

    path = tmp_path / "provenance.pdf"

    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text(
        (72, 100),
        "The model was trained for 20 epochs.",
        fontsize=12,
    )

    page.insert_text(
        (72, 150),
        "Accuracy was 92%.",
        fontsize=12,
    )

    doc.save(path)
    doc.close()

    return PDFExtractor().extract(path)


@pytest.fixture
def document(extracted_pdf):

    return Document(
        document_id="PDF001",
        version="1",
        content_hash="test-pdf-hash",
        root_id="N0",
        title="Provenance Test",
        source_name="provenance.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=extracted_pdf.page_count,
        source_metadata=build_pdf_source_metadata(
            extracted_pdf
        ),
    )


# ---------------------------------------------
# Source registration
# ---------------------------------------------


def test_register_pdf_blocks(
    extracted_pdf,
    resolver,
):

    count = register_pdf_source_blocks(
        extracted_pdf,
        "PDF001",
        "1",
        resolver,
    )

    assert count == len(extracted_pdf.text_blocks)


def test_original_source_text_preserved(
    extracted_pdf,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        "PDF001",
        "1",
        resolver,
    )

    for block in extracted_pdf.text_blocks:

        recovered = resolver.get_pdf_block_text(
            "PDF001",
            "1",
            block.page_index,
            block.block_id,
        )

        assert recovered == block.original_text


def test_document_revision_isolation(
    extracted_pdf,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        "PDF001",
        "1",
        resolver,
    )

    first_block = extracted_pdf.text_blocks[0]

    with pytest.raises(KeyError):

        resolver.get_pdf_block_text(
            "PDF001",
            "2",
            first_block.page_index,
            first_block.block_id,
        )


def test_duplicate_registration_rejected(
    extracted_pdf,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        "PDF001",
        "1",
        resolver,
    )

    with pytest.raises(ValueError):

        register_pdf_source_blocks(
            extracted_pdf,
            "PDF001",
            "1",
            resolver,
        )


# ---------------------------------------------
# PDFSourceSpan creation
# ---------------------------------------------


def test_create_pdf_source_span(extracted_pdf):

    block = extracted_pdf.text_blocks[0]

    span = create_pdf_source_span(
        block,
        0,
        3,
    )

    assert span.page_index == block.page_index
    assert span.block_id == block.block_id

    assert span.char_start == 0
    assert span.char_end == 3

    assert span.extraction_method == "native"
    assert span.bbox == block.bbox


def test_span_offsets_are_validated(extracted_pdf):

    block = extracted_pdf.text_blocks[0]

    with pytest.raises(ValueError):
        create_pdf_source_span(block, -1, 3)

    with pytest.raises(ValueError):
        create_pdf_source_span(block, 5, 3)

    with pytest.raises(ValueError):
        create_pdf_source_span(
            block,
            0,
            len(block.original_text) + 1,
        )


# ---------------------------------------------
# Exact evidence reconstruction
# ---------------------------------------------


def test_exact_passage_reconstruction(
    extracted_pdf,
    document,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        document.document_id,
        document.version,
        resolver,
    )

    block = extracted_pdf.text_blocks[0]

    evidence = "20 epochs"

    start = block.original_text.index(evidence)
    end = start + len(evidence)

    span = create_pdf_source_span(
        block,
        start,
        end,
    )

    passage = Passage(
        passage_id="P1",
        document_id=document.document_id,
        node_id="N1",
        original_text=evidence,
        section_path=["Provenance Test"],
        source_spans=[span],
        order_index=0,
    )

    reconstructed = reconstruct_passage_text(
        passage,
        document,
        resolver,
    )

    assert reconstructed == evidence

    validate_passage_provenance(
        passage,
        document,
        resolver,
    )


def test_passage_evidence_mismatch(
    extracted_pdf,
    document,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        document.document_id,
        document.version,
        resolver,
    )

    block = extracted_pdf.text_blocks[0]

    evidence = "20 epochs"

    start = block.original_text.index(evidence)

    span = create_pdf_source_span(
        block,
        start,
        start + len(evidence),
    )

    passage = Passage(
        passage_id="P2",
        document_id=document.document_id,
        node_id="N1",
        original_text="30 epochs",
        section_path=["Provenance Test"],
        source_spans=[span],
        order_index=0,
    )

    with pytest.raises(PassageValidationError):

        validate_passage_provenance(
            passage,
            document,
            resolver,
        )


# ---------------------------------------------
# Multiple source spans
# ---------------------------------------------


def test_multiple_source_span_reconstruction(
    extracted_pdf,
    document,
    resolver,
):

    register_pdf_source_blocks(
        extracted_pdf,
        document.document_id,
        document.version,
        resolver,
    )

    block1 = extracted_pdf.text_blocks[0]
    block2 = extracted_pdf.text_blocks[1]

    text1 = "20 epochs"
    text2 = "Accuracy was 92%."

    start1 = block1.original_text.index(text1)
    start2 = block2.original_text.index(text2)

    span1 = create_pdf_source_span(
        block1,
        start1,
        start1 + len(text1),
    )

    span2 = create_pdf_source_span(
        block2,
        start2,
        start2 + len(text2),
    )

    passage = Passage(
        passage_id="P3",
        document_id=document.document_id,
        node_id="N1",
        original_text=text1 + text2,
        section_path=["Provenance Test"],
        source_spans=[span1, span2],
        order_index=0,
    )

    validate_passage_provenance(
        passage,
        document,
        resolver,
    )

    assert reconstruct_passage_text(
        passage,
        document,
        resolver,
    ) == text1 + text2


# ---------------------------------------------
# Page metadata
# ---------------------------------------------


def test_pdf_page_metadata(extracted_pdf):

    metadata = build_pdf_source_metadata(
        extracted_pdf
    )

    assert (
        metadata["pdf_coordinate_system"]
        == "pymupdf_unrotated"
    )

    assert "0" in metadata["pages"]

    page = metadata["pages"]["0"]

    assert page["rotation"] == 0
    assert page["width"] > 0
    assert page["height"] > 0

    assert "mediabox" in page
    assert "cropbox" in page


# ---------------------------------------------
# OCR provenance
# ---------------------------------------------


def test_ocr_method_is_preserved_in_source_span(
    tmp_path,
):

    block = type(
        "SyntheticOCRBlock",
        (),
        {
            "block_id": "p0000-b0000",
            "page_index": 0,
            "bbox": (10.0, 20.0, 100.0, 40.0),
            "original_text": "Scanned evidence",
            "extraction_method": "ocr",
        },
    )()

    # PDFTextBlock type is required by the helper.
    from ecorag.offline.pdf_extractor import PDFTextBlock

    pdf_block = PDFTextBlock(
        block_id=block.block_id,
        page_index=block.page_index,
        bbox=block.bbox,
        original_text=block.original_text,
        extraction_method=block.extraction_method,
    )

    span = create_pdf_source_span(
        pdf_block,
        0,
        len(pdf_block.original_text),
    )

    assert span.extraction_method == "ocr"
