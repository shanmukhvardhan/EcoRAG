
"""Automated tests for EcoRag PDF extraction and OCR."""

import shutil

import pymupdf
import pytest

from ecorag.offline.pdf_extractor import (
    PDFExtractor,
    PDFExtractionError,
)


TESSERACT_AVAILABLE = shutil.which("tesseract") is not None

requires_tesseract = pytest.mark.skipif(
    not TESSERACT_AVAILABLE,
    reason="Tesseract executable is not available in PATH.",
)


@pytest.fixture
def extractor():
    return PDFExtractor()


def create_pdf(path, page_contents):
    """Create a synthetic digitally generated PDF."""

    doc = pymupdf.open()

    for content in page_contents:
        page = doc.new_page()

        if content:
            page.insert_text(
                (72, 100),
                content,
                fontsize=12,
            )

    doc.save(path)
    doc.close()

    return path


def create_scanned_pdf(path, page_contents):
    """Create a PDF containing scanned image pages."""

    output_doc = pymupdf.open()

    for content in page_contents:

        # Create a temporary source page with visible text.
        source_doc = pymupdf.open()
        source_page = source_doc.new_page()

        if content:
            source_page.insert_text(
                (72, 150),
                content,
                fontsize=28,
            )

        # Render the source page as an image.
        pix = source_page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            alpha=False,
        )

        # Create an image-only output page.
        output_page = output_doc.new_page()

        output_page.insert_image(
            output_page.rect,
            pixmap=pix,
        )

        source_doc.close()
        pix = None

    output_doc.save(path)
    output_doc.close()

    return path


# ---------------------------------------------
# Native extraction tests
# ---------------------------------------------


def test_extract_single_page(extractor, tmp_path):

    path = tmp_path / "single.pdf"

    create_pdf(path, ["Hello EcoRag"])

    result = extractor.extract(path)

    assert result.page_count == 1
    assert len(result.pages) == 1
    assert len(result.text_blocks) == 1

    assert "Hello EcoRag" in (
        result.text_blocks[0].original_text
    )


def test_extract_multiple_pages(extractor, tmp_path):

    path = tmp_path / "multiple.pdf"

    create_pdf(
        path,
        ["Page one", "Page two", "Page three"],
    )

    result = extractor.extract(path)

    assert result.page_count == 3
    assert len(result.pages) == 3

    page_indexes = [
        block.page_index
        for block in result.text_blocks
    ]

    assert page_indexes == [0, 1, 2]


def test_empty_page(extractor, tmp_path):

    path = tmp_path / "empty.pdf"

    create_pdf(path, [""])

    result = extractor.extract(path)

    assert result.page_count == 1
    assert len(result.text_blocks) == 0
    assert result.pages[0].page_index == 0


def test_original_text_preserved(extractor, tmp_path):

    path = tmp_path / "original.pdf"

    original = "Original evidence must remain unchanged."

    create_pdf(path, [original])

    result = extractor.extract(path)

    assert (
        result.text_blocks[0].original_text
        == original + "\n"
    )


def test_bounding_box_valid(extractor, tmp_path):

    path = tmp_path / "geometry.pdf"

    create_pdf(path, ["Geometry test"])

    result = extractor.extract(path)

    bbox = result.text_blocks[0].bbox

    assert len(bbox) == 4

    x0, y0, x1, y1 = bbox

    assert x1 > x0
    assert y1 > y0


def test_block_ids_unique(extractor, tmp_path):

    path = tmp_path / "blocks.pdf"

    create_pdf(
        path,
        ["First page", "Second page"],
    )

    result = extractor.extract(path)

    ids = [
        block.block_id
        for block in result.text_blocks
    ]

    assert len(ids) == len(set(ids))


def test_page_metadata(extractor, tmp_path):

    path = tmp_path / "metadata.pdf"

    create_pdf(path, ["Metadata test"])

    result = extractor.extract(path)

    metadata = result.pages[0]

    assert metadata.page_index == 0
    assert metadata.rotation == 0

    assert metadata.page_rect == (
        0.0, 0.0, 595.0, 842.0
    )


def test_missing_pdf_raises_error(extractor, tmp_path):

    path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extractor.extract(path)


def test_invalid_pdf_raises_error(extractor, tmp_path):

    path = tmp_path / "invalid.pdf"

    path.write_text(
        "This is not a valid PDF.",
        encoding="utf-8",
    )

    with pytest.raises(PDFExtractionError):
        extractor.extract(path)


def test_extraction_method_is_native(extractor, tmp_path):

    path = tmp_path / "native.pdf"

    create_pdf(path, ["Native extraction"])

    result = extractor.extract(path)

    assert (
        result.text_blocks[0].extraction_method
        == "native"
    )


# ---------------------------------------------
# Individual lines and spans
# ---------------------------------------------


def test_text_lines_and_spans(extractor, tmp_path):

    path = tmp_path / "spans.pdf"

    create_pdf(path, ["Span extraction test"])

    result = extractor.extract(path)

    block = result.text_blocks[0]

    assert len(block.lines) >= 1
    assert len(block.lines[0].spans) >= 1

    span = block.lines[0].spans[0]

    assert span.text == "Span extraction test"
    assert span.font
    assert span.font_size > 0
    assert len(span.bbox) == 4


def test_line_text_matches_block_text(extractor, tmp_path):

    path = tmp_path / "line_text.pdf"

    create_pdf(
        path,
        ["First line", "Second line"],
    )

    result = extractor.extract(path)

    for block in result.text_blocks:

        reconstructed = "".join(
            line.original_text + "\n"
            for line in block.lines
        )

        assert reconstructed == block.original_text


def test_span_bbox_is_valid(extractor, tmp_path):

    path = tmp_path / "span_geometry.pdf"

    create_pdf(path, ["Span geometry"])

    result = extractor.extract(path)

    span = result.text_blocks[0].lines[0].spans[0]

    x0, y0, x1, y1 = span.bbox

    assert x1 > x0
    assert y1 > y0


def test_line_bbox_is_valid(extractor, tmp_path):

    path = tmp_path / "line_geometry.pdf"

    create_pdf(path, ["Line geometry"])

    result = extractor.extract(path)

    line = result.text_blocks[0].lines[0]

    x0, y0, x1, y1 = line.bbox

    assert x1 > x0
    assert y1 > y0


# ---------------------------------------------
# OCR fallback tests
# ---------------------------------------------


@requires_tesseract
def test_ocr_extracts_scanned_page(tmp_path):

    path = tmp_path / "scanned.pdf"

    create_scanned_pdf(
        path,
        ["Scanned EcoRag document"],
    )

    result = PDFExtractor(
        enable_ocr=True,
        ocr_language="eng",
        ocr_dpi=300,
    ).extract(path)

    assert result.page_count == 1
    assert len(result.text_blocks) >= 1

    extracted_text = " ".join(
        block.original_text
        for block in result.text_blocks
    ).lower()

    assert "scanned ecorag document" in extracted_text

    assert all(
        block.extraction_method == "ocr"
        for block in result.text_blocks
    )


@requires_tesseract
def test_native_page_does_not_use_ocr(tmp_path):

    path = tmp_path / "native_page.pdf"

    create_pdf(
        path,
        ["Digitally generated EcoRag document"],
    )

    result = PDFExtractor(
        enable_ocr=True
    ).extract(path)

    assert len(result.text_blocks) == 1

    assert (
        result.text_blocks[0].extraction_method
        == "native"
    )


@requires_tesseract
def test_mixed_native_and_scanned_pages(tmp_path):

    path = tmp_path / "mixed.pdf"

    native_path = tmp_path / "native_source.pdf"
    scanned_path = tmp_path / "scanned_source.pdf"

    create_pdf(
        native_path,
        ["Native page evidence"],
    )

    create_scanned_pdf(
        scanned_path,
        ["Scanned page evidence"],
    )

    # Combine the two PDFs into one document.
    combined = pymupdf.open()

    native_doc = pymupdf.open(native_path)
    scanned_doc = pymupdf.open(scanned_path)

    combined.insert_pdf(native_doc)
    combined.insert_pdf(scanned_doc)

    combined.save(path)

    native_doc.close()
    scanned_doc.close()
    combined.close()

    result = PDFExtractor(
        enable_ocr=True,
        ocr_language="eng",
    ).extract(path)

    assert result.page_count == 2

    native_blocks = [
        block
        for block in result.text_blocks
        if block.page_index == 0
    ]

    ocr_blocks = [
        block
        for block in result.text_blocks
        if block.page_index == 1
    ]

    assert native_blocks
    assert ocr_blocks

    assert all(
        block.extraction_method == "native"
        for block in native_blocks
    )

    assert all(
        block.extraction_method == "ocr"
        for block in ocr_blocks
    )


def test_ocr_can_be_disabled(tmp_path):

    path = tmp_path / "ocr_disabled.pdf"

    create_scanned_pdf(
        path,
        ["Scanned content"],
    )

    result = PDFExtractor(
        enable_ocr=False
    ).extract(path)

    assert result.page_count == 1
    assert len(result.text_blocks) == 0
