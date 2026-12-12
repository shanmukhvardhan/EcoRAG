
"""Construct evidence passages from hierarchical PDF content."""

from dataclasses import dataclass
import re

from ecorag.core.schemas import (
    Document,
    Passage,
    SourceType,
)

from ecorag.core.validation import (
    validate_passage_provenance,
)

from ecorag.offline.pdf_extractor import (
    PDFExtractionResult,
)

from ecorag.offline.pdf_provenance import (
    register_pdf_source_blocks,
    create_pdf_source_span,
)

from ecorag.offline.hierarchy_builder import (
    HierarchyBuildResult,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


@dataclass(frozen=True)
class PassageBuildResult:
    """Passages and their original source-text resolver."""

    passages: tuple[Passage, ...]
    resolver: InMemorySourceTextResolver

    @property
    def passage_count(self) -> int:
        return len(self.passages)


def _find_chunk_boundary(
    text: str,
    start: int,
    limit: int,
) -> int:
    """Find a sentence or whitespace boundary."""

    sentence_pattern = re.compile(
        r"""[.!?]["')\]]*\s+"""
    )

    sentence_matches = list(
        sentence_pattern.finditer(
            text,
            start,
            limit,
        )
    )

    if sentence_matches:
        return sentence_matches[-1].end()

    # Use a compiled pattern so pos and endpos are supported.
    whitespace_pattern = re.compile(r"\s+")

    whitespace_matches = list(
        whitespace_pattern.finditer(
            text,
            start,
            limit,
        )
    )

    if whitespace_matches:
        return whitespace_matches[-1].end()

    return limit


def split_text_ranges(
    text: str,
    max_chars: int = 1200,
) -> list[tuple[int, int]]:
    """Split text into contiguous source-preserving ranges.

    Character offsets remain relative to the original block.

    Whitespace is never discarded. Every character belongs
    to exactly one returned range.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError(
            "max_chars must be a positive integer."
        )

    if not text:
        return []

    ranges = []
    start = 0

    while start < len(text):

        hard_limit = min(
            start + max_chars,
            len(text),
        )

        if hard_limit == len(text):
            end = len(text)

        else:
            end = _find_chunk_boundary(
                text,
                start,
                hard_limit,
            )

            if end <= start:
                end = hard_limit

        ranges.append((start, end))
        start = end

    return ranges


class PassageBuilder:
    """Build provenance-verified passages from PDF blocks."""

    def build(
        self,
        document: Document,
        extraction: PDFExtractionResult,
        hierarchy: HierarchyBuildResult,
        max_chars: int = 1200,
    ) -> PassageBuildResult:

        if document.source_type != SourceType.PDF:
            raise ValueError(
                "PassageBuilder currently supports PDF documents only."
            )

        if (
            document.page_count is not None
            and document.page_count != extraction.page_count
        ):
            raise ValueError(
                "Document and extraction page counts differ."
            )

        if type(max_chars) is not int or max_chars <= 0:
            raise ValueError(
                "max_chars must be a positive integer."
            )

        nodes = {
            node.node_id: node
            for node in hierarchy.nodes
        }

        resolver = InMemorySourceTextResolver()

        # Register exact original source blocks.
        register_pdf_source_blocks(
            result=extraction,
            document_id=document.document_id,
            document_version=document.version,
            resolver=resolver,
        )

        passages = []
        passage_order = 0

        for block in extraction.text_blocks:

            if block.block_id not in hierarchy.block_to_leaf:
                raise ValueError(
                    f"No hierarchy leaf for block {block.block_id}."
                )

            leaf_id = hierarchy.block_to_leaf[
                block.block_id
            ]

            if leaf_id not in nodes:
                raise ValueError(
                    f"Hierarchy references missing node {leaf_id}."
                )

            leaf = nodes[leaf_id]

            if not leaf.is_leaf:
                raise ValueError(
                    f"Passage owner {leaf_id} is not a leaf."
                )

            original_text = block.original_text

            if not original_text.strip():
                continue

            ranges = split_text_ranges(
                original_text,
                max_chars=max_chars,
            )

            for chunk_index, (start, end) in enumerate(ranges):

                chunk_text = original_text[start:end]

                if not chunk_text.strip():
                    continue

                source_span = create_pdf_source_span(
                    block=block,
                    char_start=start,
                    char_end=end,
                )

                passage = Passage(
                    passage_id=(
                        f"{document.document_id}::"
                        f"{block.block_id}::"
                        f"{chunk_index:04d}"
                    ),

                    document_id=document.document_id,

                    node_id=leaf_id,

                    original_text=chunk_text,

                    section_path=list(leaf.title_path[:-1]),

                    source_spans=[source_span],

                    order_index=passage_order,

                    normalized_text=None,
                )

                # Verify exact evidence against original source.
                validate_passage_provenance(
                    passage,
                    document,
                    resolver,
                )

                passages.append(passage)
                passage_order += 1

        return PassageBuildResult(
            passages=tuple(passages),
            resolver=resolver,
        )


def build_passages(
    document: Document,
    extraction: PDFExtractionResult,
    hierarchy: HierarchyBuildResult,
    max_chars: int = 1200,
) -> PassageBuildResult:
    """Convenience function for PDF passage construction."""

    return PassageBuilder().build(
        document=document,
        extraction=extraction,
        hierarchy=hierarchy,
        max_chars=max_chars,
    )
