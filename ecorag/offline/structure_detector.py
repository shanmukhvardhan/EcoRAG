
"""PDF table-of-contents and heading detection for EcoRag.

This module performs heuristic structure assessment.
It does not construct the final document hierarchy.

Reliability improvements:
- Conservative alphabetic section numbering.
- Figure and table caption filtering.
- Whitespace-preserving printed ToC parsing.
- Unicode leader character support.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import statistics

import pymupdf

from ecorag.core.schemas import StructureCase
from ecorag.offline.pdf_extractor import PDFExtractionResult


@dataclass(frozen=True)
class TOCEntry:
    """A PDF bookmark or printed table-of-contents entry."""

    level: int
    title: str
    source_kind: str
    target_page_index: int | None = None
    source_page_index: int | None = None
    printed_page_label: str | None = None


@dataclass(frozen=True)
class HeadingCandidate:
    """A possible body heading detected from PDF formatting."""

    block_id: str
    page_index: int
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    is_bold: bool
    heading_level: int | None
    score: int
    confidence: float
    matched_toc: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class StructureAssessment:
    """Document-level structure detection result."""

    structure_case: StructureCase
    toc_entries: tuple[TOCEntry, ...]
    heading_candidates: tuple[HeadingCandidate, ...]
    matched_toc_titles: tuple[str, ...]
    unmatched_toc_titles: tuple[str, ...]
    toc_present: bool
    usable_headings_present: bool
    rationale: str


# Alphabetic prefixes require punctuation or hierarchical
# numbering. Ordinary sentences beginning with A or I
# must not receive explicit numbering scores.

_NUMBERING_PATTERN = (
    r"(?:"
    r"(?:chapter|section)\s+\d+[A-Za-z]?[.)]?"
    r"|"
    r"\d+(?:\.\d+){0,5}[.)]?"
    r"|"
    r"[A-Z](?:\.\d+){1,3}[.)]?"
    r"|"
    r"[A-Z][.)]"
    r")"
)

_NUMBERED_HEADING = re.compile(
    rf"^{_NUMBERING_PATTERN}\s+\S+",
    re.IGNORECASE,
)

_NUMBER_PREFIX = re.compile(
    rf"^{_NUMBERING_PATTERN}\s+",
    re.IGNORECASE,
)

_PAGE_LABEL = r"(?:\d{1,4}|[ivxlcdm]+)"


# Recognize common numbered scientific figure/table captions.
# Do not classify general sentences such as
# "Figure analysis methods" as captions.

_CAPTION_PREFIX = re.compile(
    r"^(?:"
    r"fig(?:ure)?\.?"
    r"|"
    r"table"
    r"|"
    r"algorithm"
    r"|"
    r"listing"
    r"|"
    r"plate"
    r")"
    r"\s+"
    r"(?:[A-Z]\.?)?"
    r"\d+(?:[.-]\d+)*[A-Za-z]?"
    r"(?=\s|[:.)\-\u2013\u2014]|$)",
    re.IGNORECASE,
)


def _is_caption(text: str) -> bool:
    """Recognize common numbered figure and table captions."""

    return bool(
        _CAPTION_PREFIX.match(text.strip())
    )


def _normalise_title(text: str) -> str:
    """Normalize a title for comparison only."""

    text = " ".join(text.split()).strip()

    text = _NUMBER_PREFIX.sub("", text)

    return text.strip(" .\t").casefold()


def _heading_level(text: str) -> int | None:
    """Infer a preliminary level from explicit numbering."""

    match = _NUMBERED_HEADING.match(text)

    if not match:
        return None

    prefix = match.group(0)

    if re.match(
        r"^(chapter|section)\s+",
        prefix,
        re.IGNORECASE,
    ):
        return 1

    numeric = re.match(
        r"^(\d+(?:\.\d+)*)",
        prefix,
    )

    if numeric:
        return numeric.group(1).count(".") + 1

    alphabetic = re.match(
        r"^([A-Z](?:\.\d+)*)",
        prefix,
        re.IGNORECASE,
    )

    if alphabetic:
        return alphabetic.group(1).count(".") + 1

    return 1


def _parse_printed_toc_line(
    line: str,
) -> tuple[str, str] | None:
    """Parse a printed ToC line.

    Supports:
    - Dotted leaders.
    - Middle-dot leaders.
    - Unicode ellipsis leaders.
    - Leaders containing spaces between dots.
    - Whitespace-separated page labels.
    - Tab-separated page labels.

    Returns (title, printed_page_label).
    """

    # Preserve internal whitespace until the alignment
    # separator has been identified.
    line = line.strip()

    if not line:
        return None

    # Unicode escapes avoid encoding-dependent corruption.
    # A single Unicode ellipsis represents multiple dots.
    leader_pattern = re.compile(
        rf"^(?P<title>.+?)\s*"
        rf"(?P<leader>"
        rf"(?:[.\u00b7]\s*){{2,}}"
        rf"|"
        rf"(?:\u2026\s*)+"
        rf")"
        rf"\s*(?P<page>{_PAGE_LABEL})$",
        re.IGNORECASE,
    )

    match = leader_pattern.match(line)

    if match:

        title = " ".join(
            match.group("title").split()
        ).strip()

        page_label = match.group("page")

        if title:
            return title, page_label

    # Some PDFs use multiple spaces or tabs to align
    # page labels instead of visible leader characters.
    whitespace_pattern = re.compile(
        rf"^(?P<title>.+?)"
        rf"(?:[ ]{{2,}}|[ \t]*\t[ \t]*)"
        rf"(?P<page>{_PAGE_LABEL})$",
        re.IGNORECASE,
    )

    match = whitespace_pattern.match(line)

    if match:

        title = " ".join(
            match.group("title").split()
        ).strip()

        page_label = match.group("page")

        if title:
            return title, page_label

    return None


def _get_printed_toc_entries(
    result: PDFExtractionResult,
) -> tuple[TOCEntry, ...]:
    """Detect printed ToC pages and their entries."""

    entries = []

    blocks_by_page = {}

    for block in result.text_blocks:

        blocks_by_page.setdefault(
            block.page_index,
            [],
        ).append(block)

    for page in result.pages:

        page_blocks = blocks_by_page.get(
            page.page_index,
            [],
        )

        lines = [
            line.original_text.strip()
            for block in page_blocks
            for line in block.lines
            if line.original_text.strip()
        ]

        # Find a printed ToC heading.
        toc_heading_index = None

        for index, line in enumerate(lines):

            normalized = " ".join(
                line.casefold().split()
            ).strip(" .:")

            if normalized in {
                "contents",
                "table of contents",
                "contents page",
            }:

                toc_heading_index = index

                break

        if toc_heading_index is None:
            continue

        # Parse entries after the ToC heading.
        for line in lines[toc_heading_index + 1:]:

            parsed = _parse_printed_toc_line(line)

            if parsed is None:
                continue

            title, page_label = parsed

            entries.append(
                TOCEntry(
                    level=_heading_level(title) or 1,
                    title=title,
                    source_kind="printed",
                    source_page_index=page.page_index,
                    printed_page_label=page_label,
                )
            )

    return tuple(entries)


def extract_pdf_toc(
    pdf_path: str | Path,
    result: PDFExtractionResult | None = None,
) -> tuple[TOCEntry, ...]:
    """Extract PDF bookmarks and printed ToC entries."""

    path = Path(pdf_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(path)

    entries = []

    try:

        with pymupdf.open(path) as document:

            for item in document.get_toc(simple=True):

                level, title, page_number = item

                entries.append(
                    TOCEntry(
                        level=int(level),
                        title=title.strip(),
                        source_kind="bookmark",
                        target_page_index=(
                            int(page_number) - 1
                            if page_number > 0
                            else None
                        ),
                    )
                )

    except pymupdf.FileDataError as exc:

        raise ValueError(
            f"Unable to read PDF ToC: {path}"
        ) from exc

    if result is not None:

        entries.extend(
            _get_printed_toc_entries(result)
        )

    return tuple(entries)


def detect_heading_candidates(
    result: PDFExtractionResult,
    toc_entries: tuple[TOCEntry, ...] = (),
) -> tuple[HeadingCandidate, ...]:
    """Identify likely body headings using layout and text signals."""

    toc_titles = {
        _normalise_title(entry.title)
        for entry in toc_entries
    }

    toc_page_indexes = {
        entry.source_page_index
        for entry in toc_entries
        if entry.source_page_index is not None
    }

    block_font_sizes = []

    for block in result.text_blocks:

        if block.page_index in toc_page_indexes:
            continue

        sizes = [
            span.font_size
            for line in block.lines
            for span in line.spans
            if span.text.strip()
        ]

        if sizes:

            block_font_sizes.append(
                statistics.median(sizes)
            )

    body_font_size = (
        statistics.median(block_font_sizes)
        if block_font_sizes
        else 12.0
    )

    candidates = []

    for block in result.text_blocks:

        if block.page_index in toc_page_indexes:
            continue

        text = " ".join(
            block.original_text.split()
        ).strip()

        if not text or len(text) > 180:
            continue

        matched_toc = (
            _normalise_title(text) in toc_titles
        )

        # Captions should remain ordinary content blocks.
        # An explicit ToC match is retained as stronger
        # structural evidence.
        if _is_caption(text) and not matched_toc:
            continue

        spans = [
            span
            for line in block.lines
            for span in line.spans
            if span.text.strip()
        ]

        if not spans:
            continue

        font_size = statistics.median(
            span.font_size
            for span in spans
        )

        is_bold = any(
            (span.flags & 16) != 0
            or "bold" in span.font.casefold()
            for span in spans
        )

        numbered = bool(
            _NUMBERED_HEADING.match(text)
        )

        score = 0
        reasons = []

        if numbered:

            score += 3

            reasons.append(
                "explicit_numbering"
            )

        if font_size >= body_font_size * 1.15:

            score += 2

            reasons.append(
                "larger_font"
            )

        if is_bold:

            score += 2

            reasons.append(
                "bold_formatting"
            )

        if len(text) <= 120:

            score += 1

            reasons.append(
                "short_text"
            )

        if text.isupper() and len(text) > 3:

            score += 1

            reasons.append(
                "uppercase_style"
            )

        if matched_toc:

            score += 4

            reasons.append(
                "toc_match"
            )

        if text.endswith((".", "?", "!", ";")):

            score -= 2

            reasons.append(
                "sentence_punctuation"
            )

        if score < 4:
            continue

        lines = [
            line
            for line in block.lines
            if line.original_text.strip()
        ]

        if len(lines) > 3:
            continue

        candidates.append(
            HeadingCandidate(
                block_id=block.block_id,
                page_index=block.page_index,
                text=text,
                bbox=block.bbox,
                font_size=float(font_size),
                is_bold=is_bold,
                heading_level=_heading_level(text),
                score=score,
                confidence=min(score / 8.0, 1.0),
                matched_toc=matched_toc,
                reasons=tuple(reasons),
            )
        )

    return tuple(candidates)


def assess_document_structure(
    pdf_path: str | Path,
    result: PDFExtractionResult,
) -> StructureAssessment:
    """Classify a PDF into Case A, B or C."""

    toc_entries = extract_pdf_toc(
        pdf_path,
        result,
    )

    headings = detect_heading_candidates(
        result,
        toc_entries,
    )

    toc_present = bool(toc_entries)

    headings_present = bool(headings)

    matched_titles = {
        _normalise_title(heading.text)
        for heading in headings
        if heading.matched_toc
    }

    matched_toc = tuple(
        entry.title
        for entry in toc_entries
        if _normalise_title(entry.title) in matched_titles
    )

    unmatched_toc = tuple(
        entry.title
        for entry in toc_entries
        if _normalise_title(entry.title) not in matched_titles
    )

    if toc_present and headings_present:

        structure_case = StructureCase.A

        rationale = (
            "A ToC or bookmark structure and body headings "
            "were detected. Validate their relationship "
            "before hierarchy construction."
        )

    elif headings_present:

        structure_case = StructureCase.B

        rationale = (
            "Body headings were detected, but no usable "
            "ToC or PDF bookmarks were found."
        )

    else:

        structure_case = StructureCase.C

        rationale = (
            "No usable body headings were detected. "
            "The document requires experimental weak-structure "
            "segmentation."
        )

    return StructureAssessment(
        structure_case=structure_case,
        toc_entries=toc_entries,
        heading_candidates=headings,
        matched_toc_titles=matched_toc,
        unmatched_toc_titles=unmatched_toc,
        toc_present=toc_present,
        usable_headings_present=headings_present,
        rationale=rationale,
    )
