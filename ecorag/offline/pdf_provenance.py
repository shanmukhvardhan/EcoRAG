
"""PDF source registration and evidence provenance for EcoRag."""

from ecorag.core.schemas import PDFSourceSpan
from ecorag.offline.pdf_extractor import (
    PDFExtractionResult,
    PDFTextBlock,
)
from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


def register_pdf_source_blocks(
    result: PDFExtractionResult,
    document_id: str,
    document_version: str,
    resolver: InMemorySourceTextResolver,
) -> int:
    """Register all original extracted PDF blocks.

    Original text is stored without cleaning, normalization,
    whitespace modification or OCR/native conversion.

    Returns the number of registered blocks.
    """

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    if not document_version.strip():
        raise ValueError("document_version cannot be empty.")

    if not isinstance(resolver, InMemorySourceTextResolver):
        raise TypeError(
            "Expected InMemorySourceTextResolver."
        )

    registered = 0

    for block in result.text_blocks:

        resolver.add_pdf_block(
            document_id=document_id,
            document_version=document_version,
            page_index=block.page_index,
            block_id=block.block_id,
            text=block.original_text,
        )

        registered += 1

    return registered


def create_pdf_source_span(
    block: PDFTextBlock,
    char_start: int,
    char_end: int,
) -> PDFSourceSpan:
    """Create a source span referencing an original PDF block.

    Character offsets are zero-based and end-exclusive.

    The block bounding box is used as the initial source region.
    More precise span-level geometry can be added when character
    to glyph coordinate mapping is implemented.
    """

    if not isinstance(block, PDFTextBlock):
        raise TypeError("Expected PDFTextBlock.")

    if type(char_start) is not int:
        raise ValueError("char_start must be an integer.")

    if type(char_end) is not int:
        raise ValueError("char_end must be an integer.")

    if char_start < 0:
        raise ValueError("char_start cannot be negative.")

    if char_end <= char_start:
        raise ValueError(
            "char_end must be greater than char_start."
        )

    if char_end > len(block.original_text):
        raise ValueError(
            "Source span exceeds original block text length."
        )

    return PDFSourceSpan(
        page_index=block.page_index,
        block_id=block.block_id,
        char_start=char_start,
        char_end=char_end,
        bbox=block.bbox,
        extraction_method=block.extraction_method,
    )


def build_pdf_source_metadata(
    result: PDFExtractionResult,
) -> dict:
    """Build page geometry metadata for Document.source_metadata.

    Coordinates use PyMuPDF's unrotated PDF coordinate system.
    """

    page_metadata = {}

    for page in result.pages:

        x0, y0, x1, y1 = page.page_rect

        page_metadata[str(page.page_index)] = {
            "rotation": page.rotation,
            "width": x1 - x0,
            "height": y1 - y0,
            "page_rect": list(page.page_rect),
            "mediabox": list(page.media_box),
            "cropbox": list(page.crop_box),
        }

    return {
        "pdf_coordinate_system": "pymupdf_unrotated",
        "pages": page_metadata,
    }
