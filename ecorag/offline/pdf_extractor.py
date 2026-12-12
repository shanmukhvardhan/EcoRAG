
"""Native PDF and OCR extraction for EcoRag."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class PDFPasswordRequiredError(PDFExtractionError):
    """Raised when an encrypted PDF cannot be opened."""


class OCRError(PDFExtractionError):
    """Raised when OCR processing fails."""


@dataclass(frozen=True)
class PDFPageMetadata:
    """Original PDF page geometry and rotation."""

    page_index: int
    rotation: int

    page_rect: tuple[float, float, float, float]
    media_box: tuple[float, float, float, float]
    crop_box: tuple[float, float, float, float]


@dataclass(frozen=True)
class PDFTextSpan:
    """Individual text span and its formatting."""

    text: str
    bbox: tuple[float, float, float, float]

    font: str
    font_size: float
    flags: int


@dataclass(frozen=True)
class PDFTextLine:
    """A line containing one or more text spans."""

    bbox: tuple[float, float, float, float]
    spans: tuple[PDFTextSpan, ...]
    original_text: str


@dataclass(frozen=True)
class PDFTextBlock:
    """Extracted text and its original source location."""

    block_id: str
    page_index: int

    bbox: tuple[float, float, float, float]
    original_text: str

    extraction_method: str = "native"
    lines: tuple[PDFTextLine, ...] = ()


@dataclass(frozen=True)
class PDFExtractionResult:
    """Complete result of PDF extraction."""

    source_path: str
    page_count: int
    title: str

    pages: tuple[PDFPageMetadata, ...]
    text_blocks: tuple[PDFTextBlock, ...]


def _rect_to_tuple(
    rect,
) -> tuple[float, float, float, float]:
    """Convert a PyMuPDF rectangle into a plain tuple."""

    return (
        float(rect.x0),
        float(rect.y0),
        float(rect.x1),
        float(rect.y1),
    )


class PDFExtractor:
    """Extract native PDF text with OCR fallback."""

    def __init__(
        self,
        enable_ocr: bool = True,
        ocr_language: str = "eng",
        ocr_dpi: int = 300,
        tessdata: str | Path | None = None,
    ):
        if ocr_dpi <= 0:
            raise ValueError("ocr_dpi must be positive.")

        self.enable_ocr = enable_ocr
        self.ocr_language = ocr_language
        self.ocr_dpi = ocr_dpi

        self.tessdata = (
            str(Path(tessdata).resolve())
            if tessdata is not None
            else None
        )

    def _extract_blocks(
        self,
        page,
        page_index: int,
        text_page=None,
        extraction_method: str = "native",
    ) -> list[PDFTextBlock]:
        """Extract original blocks, lines and spans."""

        raw_blocks = page.get_text(
            "blocks",
            textpage=text_page,
            sort=False,
        )

        raw_data = page.get_text(
            "dict",
            textpage=text_page,
            sort=False,
        )

        original_block_text = {
            int(block[5]): block[4]
            for block in raw_blocks
            if len(block) >= 7 and block[6] == 0
        }

        extracted_blocks = []

        for block_index, block in enumerate(raw_data["blocks"]):

            if block["type"] != 0:
                continue

            block_no = int(
                block.get("number", block_index)
            )

            lines = []

            for raw_line in block["lines"]:

                spans = []

                for raw_span in raw_line["spans"]:

                    spans.append(
                        PDFTextSpan(
                            text=raw_span["text"],
                            bbox=_rect_to_tuple(
                                pymupdf.Rect(
                                    raw_span["bbox"]
                                )
                            ),
                            font=raw_span["font"],
                            font_size=float(
                                raw_span["size"]
                            ),
                            flags=int(
                                raw_span["flags"]
                            ),
                        )
                    )

                line_text = "".join(
                    span.text for span in spans
                )

                lines.append(
                    PDFTextLine(
                        bbox=_rect_to_tuple(
                            pymupdf.Rect(
                                raw_line["bbox"]
                            )
                        ),
                        spans=tuple(spans),
                        original_text=line_text,
                    )
                )

            block_text = original_block_text.get(block_no)

            if block_text is None:
                block_text = "\n".join(
                    line.original_text for line in lines
                ) + "\n"

            if not block_text.strip():
                continue

            block_id = (
                f"p{page_index:04d}-"
                f"b{block_no:04d}"
            )

            extracted_blocks.append(
                PDFTextBlock(
                    block_id=block_id,
                    page_index=page_index,
                    bbox=_rect_to_tuple(
                        pymupdf.Rect(block["bbox"])
                    ),
                    original_text=block_text,
                    extraction_method=extraction_method,
                    lines=tuple(lines),
                )
            )

        return extracted_blocks

    def _extract_page_text(
        self,
        page,
        page_index: int,
    ) -> list[PDFTextBlock]:
        """Extract native text, falling back to OCR when needed."""

        native_blocks = self._extract_blocks(
            page=page,
            page_index=page_index,
            extraction_method="native",
        )

        # Native extraction is preferred.
        if any(block.original_text.strip() for block in native_blocks):
            return native_blocks

        # OCR is unnecessary for a blank page without images.
        if not page.get_images(full=True):
            return []

        if not self.enable_ocr:
            return []

        try:
            text_page = page.get_textpage_ocr(
                flags=0,
                language=self.ocr_language,
                dpi=self.ocr_dpi,
                full=True,
                tessdata=self.tessdata,
            )

            return self._extract_blocks(
                page=page,
                page_index=page_index,
                text_page=text_page,
                extraction_method="ocr",
            )

        except Exception as exc:
            raise OCRError(
                f"OCR failed on PDF page {page_index + 1}. "
                f"Check Tesseract installation and language data."
            ) from exc

    def extract(
        self,
        pdf_path: str | Path,
        password: str | None = None,
    ) -> PDFExtractionResult:
        """Extract a PDF using native text and OCR fallback."""

        path = Path(pdf_path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(path)

        if not path.is_file():
            raise PDFExtractionError(
                f"Not a PDF file path: {path}"
            )

        try:
            with pymupdf.open(path) as document:

                if document.needs_pass:

                    if password is None:
                        raise PDFPasswordRequiredError(
                            "PDF requires a password."
                        )

                    if not document.authenticate(password):
                        raise PDFPasswordRequiredError(
                            "Incorrect PDF password."
                        )

                pages = []
                text_blocks = []

                for page_index, page in enumerate(document):

                    pages.append(
                        PDFPageMetadata(
                            page_index=page_index,
                            rotation=page.rotation,
                            page_rect=_rect_to_tuple(page.rect),
                            media_box=_rect_to_tuple(
                                page.mediabox
                            ),
                            crop_box=_rect_to_tuple(
                                page.cropbox
                            ),
                        )
                    )

                    page_blocks = self._extract_page_text(
                        page=page,
                        page_index=page_index,
                    )

                    text_blocks.extend(page_blocks)

                metadata = document.metadata or {}

                return PDFExtractionResult(
                    source_path=str(path),
                    page_count=document.page_count,
                    title=(
                        metadata.get("title")
                        or path.stem
                    ),
                    pages=tuple(pages),
                    text_blocks=tuple(text_blocks),
                )

        except PDFExtractionError:
            raise

        except pymupdf.FileDataError as exc:
            raise PDFExtractionError(
                f"Invalid or unreadable PDF: {path}"
            ) from exc

        except Exception as exc:
            raise PDFExtractionError(
                f"PDF extraction failed: {path}"
            ) from exc
