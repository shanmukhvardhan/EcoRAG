
"""Recursive, provenance-aware hierarchy and passage splitting."""

from dataclasses import dataclass, replace
import re

from ecorag.core.schemas import (
    Document,
    Node,
    NodeType,
    Passage,
    StructureOrigin,
)

from ecorag.core.validation import (
    validate_hierarchy,
    validate_passage_provenance,
    resolve_source_span,
)

from ecorag.offline.hierarchy_builder import HierarchyBuildResult
from ecorag.offline.passage_builder import PassageBuildResult


@dataclass(frozen=True)
class RecursiveSplitResult:
    """Result of recursive hierarchy expansion."""

    root_id: str
    nodes: tuple[Node, ...]
    passages: tuple[Passage, ...]
    resolver: object

    source_block_to_chunk_nodes: dict[str, tuple[str, ...]]

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def passage_count(self) -> int:
        return len(self.passages)

    @property
    def split_section_count(self) -> int:
        return sum(
            node.metadata.get("semantic_split_parent", False)
            for node in self.nodes
        )


def _find_boundary(
    text: str,
    start: int,
    limit: int,
) -> int:
    """Prefer paragraph, sentence and whitespace boundaries."""

    patterns = (
        r"\n[ \t]*\n+",
        r"""[.!?]["')\]]*\s+""",
        r"\s+",
    )

    for pattern in patterns:

        matches = list(
            re.compile(pattern).finditer(
                text,
                start,
                limit,
            )
        )

        if matches:
            return matches[-1].end()

    return limit


def _split_ranges(
    text: str,
    max_chars: int,
) -> list[tuple[int, int]]:
    """Create contiguous ranges over original text."""

    if not text:
        return []

    ranges = []
    start = 0

    while start < len(text):

        limit = min(
            start + max_chars,
            len(text),
        )

        end = (
            limit
            if limit == len(text)
            else _find_boundary(text, start, limit)
        )

        if end <= start:
            end = limit

        ranges.append((start, end))
        start = end

    return ranges


def _split_passage(
    passage: Passage,
    document: Document,
    resolver,
    max_chars: int,
) -> list[Passage]:
    """Split a passage and preserve exact source-span offsets."""

    source_parts = [
        resolve_source_span(
            document,
            span,
            resolver,
        )
        for span in passage.source_spans
    ]

    reconstructed = "".join(source_parts)

    if reconstructed != passage.original_text:
        raise ValueError(
            f"Original passage {passage.passage_id} "
            "does not match its source spans."
        )

    ranges = _split_ranges(
        reconstructed,
        max_chars,
    )

    span_ranges = []
    cursor = 0

    for span, part in zip(
        passage.source_spans,
        source_parts,
    ):
        span_ranges.append(
            (cursor, cursor + len(part), span)
        )
        cursor += len(part)

    results = []

    for chunk_index, (chunk_start, chunk_end) in enumerate(ranges):

        new_spans = []

        for span_start, span_end, original_span in span_ranges:

            overlap_start = max(
                chunk_start,
                span_start,
            )

            overlap_end = min(
                chunk_end,
                span_end,
            )

            if overlap_start >= overlap_end:
                continue

            new_spans.append(
                replace(
                    original_span,
                    char_start=(
                        original_span.char_start
                        + overlap_start
                        - span_start
                    ),
                    char_end=(
                        original_span.char_start
                        + overlap_end
                        - span_start
                    ),
                )
            )

        chunk_text = reconstructed[
            chunk_start:chunk_end
        ]

        results.append(
            replace(
                passage,
                passage_id=(
                    f"{passage.passage_id}"
                    f"::recursive::{chunk_index:04d}"
                ),
                original_text=chunk_text,
                source_spans=new_spans,
                normalized_text=None,
            )
        )

    return results


class RecursiveHierarchySplitter:
    """Expand long content nodes into ordered content children."""

    def split(
        self,
        document: Document,
        hierarchy: HierarchyBuildResult,
        passage_result: PassageBuildResult,
        max_chars: int = 1200,
    ) -> RecursiveSplitResult:

        if type(max_chars) is not int or max_chars <= 0:
            raise ValueError(
                "max_chars must be a positive integer."
            )

        nodes = {
            node.node_id: replace(
                node,
                children_ids=list(node.children_ids),
                title_path=list(node.title_path),
                key_points=list(node.key_points),
                metadata=dict(node.metadata),
            )
            for node in hierarchy.nodes
        }

        original_passages = list(
            passage_result.passages
        )

        resolver = passage_result.resolver

        for passage in original_passages:
            validate_passage_provenance(
                passage,
                document,
                resolver,
            )

        passages_by_owner = {}

        for passage in original_passages:

            if passage.node_id not in nodes:
                raise ValueError(
                    f"Missing passage owner: {passage.node_id}"
                )

            passages_by_owner.setdefault(
                passage.node_id,
                [],
            ).append(passage)

        split_owners = {
            owner_id
            for owner_id, passages in passages_by_owner.items()
            if any(
                len(passage.original_text) > max_chars
                for passage in passages
            )
        }

        next_order = max(
            (node.order_index for node in nodes.values()),
            default=-1,
        ) + 1

        new_passages = []
        block_mapping = {}

        for owner_id in sorted(
            split_owners,
            key=lambda item: nodes[item].order_index,
        ):

            parent = nodes[owner_id]

            if not parent.is_leaf:
                raise ValueError(
                    f"Cannot expand non-leaf node {owner_id}."
                )

            parent.node_type = NodeType.SECTION
            parent.structure_origin = StructureOrigin.SEMANTIC_SPLIT

            parent.metadata["semantic_split_parent"] = True
            parent.metadata["original_node_type"] = (
                NodeType.CONTENT_CHUNK.value
            )

            child_ids = []

            for passage in sorted(
                passages_by_owner[owner_id],
                key=lambda item: item.order_index,
            ):

                chunks = _split_passage(
                    passage,
                    document,
                    resolver,
                    max_chars,
                )

                for chunk_index, chunk in enumerate(chunks):

                    child_number = len(child_ids) + 1
                    child_title = f"Content segment {child_number}"

                    child_id = (
                        f"{owner_id}::semantic::"
                        f"{passage.passage_id}::"
                        f"{chunk_index:04d}"
                    )

                    if child_id in nodes:
                        raise ValueError(
                            f"Duplicate node ID: {child_id}"
                        )

                    child = Node(
                        node_id=child_id,
                        document_id=document.document_id,
                        parent_id=owner_id,
                        depth=parent.depth + 1,
                        heading_level=None,
                        local_title=child_title,
                        title_path=(
                            list(parent.title_path)
                            + [child_title]
                        ),
                        order_index=next_order,
                        node_type=NodeType.CONTENT_CHUNK,
                        structure_origin=StructureOrigin.SEMANTIC_SPLIT,
                        metadata={
                            "semantic_split": True,
                            "source_passage_id": passage.passage_id,
                            "source_span_count": len(chunk.source_spans),
                        },
                    )

                    next_order += 1

                    nodes[child_id] = child
                    child_ids.append(child_id)

                    updated_passage = replace(
                        chunk,
                        node_id=child_id,
                        section_path=list(child.title_path[:-1]),
                        order_index=len(new_passages),
                    )

                    validate_passage_provenance(
                        updated_passage,
                        document,
                        resolver,
                    )

                    new_passages.append(updated_passage)

                    for span in updated_passage.source_spans:

                        if hasattr(span, "block_id"):
                            block_mapping.setdefault(
                                span.block_id,
                                [],
                            ).append(child_id)

            parent.children_ids = child_ids

        # Preserve passages that were not expanded.
        for passage in original_passages:

            if passage.node_id in split_owners:
                continue

            new_passages.append(
                replace(
                    passage,
                    order_index=len(new_passages),
                )
            )

            for span in passage.source_spans:

                if hasattr(span, "block_id"):
                    block_mapping.setdefault(
                        span.block_id,
                        [],
                    ).append(passage.node_id)

        new_passages.sort(
            key=lambda item: (
                nodes[item.node_id].order_index,
                item.source_spans[0].page_index
                if hasattr(item.source_spans[0], "page_index")
                else 0,
                item.source_spans[0].char_start,
            )
        )

        new_passages = [
            replace(passage, order_index=index)
            for index, passage in enumerate(new_passages)
        ]

        ordered_nodes = tuple(
            sorted(
                nodes.values(),
                key=lambda item: item.order_index,
            )
        )

        validate_hierarchy(
            document,
            nodes,
        )

        for passage in new_passages:
            validate_passage_provenance(
                passage,
                document,
                resolver,
            )

        return RecursiveSplitResult(
            root_id=hierarchy.root_id,
            nodes=ordered_nodes,
            passages=tuple(new_passages),
            resolver=resolver,
            source_block_to_chunk_nodes={
                block_id: tuple(dict.fromkeys(node_ids))
                for block_id, node_ids in block_mapping.items()
            },
        )


def recursively_split_hierarchy(
    document: Document,
    hierarchy: HierarchyBuildResult,
    passage_result: PassageBuildResult,
    max_chars: int = 1200,
) -> RecursiveSplitResult:
    """Convenience function for recursive splitting."""

    return RecursiveHierarchySplitter().split(
        document,
        hierarchy,
        passage_result,
        max_chars,
    )
