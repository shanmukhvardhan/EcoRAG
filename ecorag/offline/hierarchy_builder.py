
"""Build hierarchical document nodes from detected PDF headings."""

from dataclasses import dataclass

from ecorag.core.schemas import (
    Document,
    Node,
    NodeType,
    StructureOrigin,
)

from ecorag.core.validation import validate_hierarchy

from ecorag.offline.pdf_extractor import PDFExtractionResult
from ecorag.offline.structure_detector import StructureAssessment


@dataclass(frozen=True)
class HierarchyBuildResult:
    """Result of PDF hierarchy construction."""

    root_id: str
    nodes: tuple[Node, ...]
    block_to_leaf: dict[str, str]

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def leaf_count(self) -> int:
        return sum(node.is_leaf for node in self.nodes)


class HierarchyBuilder:
    """Construct a document hierarchy from PDF extraction results."""

    def build(
        self,
        document: Document,
        extraction: PDFExtractionResult,
        assessment: StructureAssessment,
    ) -> HierarchyBuildResult:

        if not document.document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if (
            document.page_count is not None
            and document.page_count != extraction.page_count
        ):
            raise ValueError(
                "Document page_count does not match extraction."
            )

        heading_map = {}

        for heading in assessment.heading_candidates:

            if heading.block_id in heading_map:
                raise ValueError(
                    f"Duplicate heading block: {heading.block_id}"
                )

            heading_map[heading.block_id] = heading

        root_id = f"{document.document_id}::root"

        root = Node(
            node_id=root_id,
            document_id=document.document_id,
            parent_id=None,
            depth=0,
            heading_level=None,
            local_title=document.title,
            title_path=[document.title],
            order_index=0,
            node_type=NodeType.ROOT,
            structure_origin=StructureOrigin.SYNTHETIC,
        )

        nodes = [root]
        node_lookup = {root_id: root}
        block_to_leaf = {}

        heading_stack = []
        next_order = 1

        def add_node(node: Node) -> None:
            nonlocal next_order

            if node.node_id in node_lookup:
                raise ValueError(
                    f"Duplicate node ID: {node.node_id}"
                )

            node.order_index = next_order
            next_order += 1

            parent = node_lookup.get(node.parent_id)

            if parent is None:
                raise ValueError(
                    f"Missing parent: {node.parent_id}"
                )

            parent.children_ids.append(node.node_id)

            nodes.append(node)
            node_lookup[node.node_id] = node

        def add_content_block(block, parent: Node) -> None:
            """Represent original PDF content as a leaf node."""

            node_id = (
                f"{document.document_id}::content::"
                f"{block.block_id}"
            )

            title = " ".join(
                block.original_text.split()
            ).strip()

            if not title:
                title = "Empty content block"

            local_title = title[:100]

            content_node = Node(
                node_id=node_id,
                document_id=document.document_id,
                parent_id=parent.node_id,
                depth=parent.depth + 1,
                heading_level=None,
                local_title=local_title,

                # IMPORTANT:
                # Every node's title_path must end
                # with its own local_title.
                title_path=(
                    list(parent.title_path)
                    + [local_title]
                ),

                order_index=next_order,
                node_type=NodeType.CONTENT_CHUNK,
                structure_origin=StructureOrigin.SYNTHETIC,
                metadata={
                    "source_page_index": block.page_index,
                    "source_block_id": block.block_id,
                    "extraction_method": block.extraction_method,
                    "source_bbox": list(block.bbox),
                    "original_text_length": len(
                        block.original_text
                    ),
                },
            )

            add_node(content_node)

            block_to_leaf[block.block_id] = node_id

        for block in extraction.text_blocks:

            heading = heading_map.get(block.block_id)

            if heading is not None:

                level = heading.heading_level or 1

                if level < 1:
                    level = 1

                while (
                    heading_stack
                    and heading_stack[-1][0] >= level
                ):
                    heading_stack.pop()

                parent = (
                    heading_stack[-1][1]
                    if heading_stack
                    else root
                )

                heading_node_id = (
                    f"{document.document_id}::heading::"
                    f"{block.block_id}"
                )

                origin = (
                    StructureOrigin.EXPLICIT
                    if (
                        "explicit_numbering" in heading.reasons
                        or heading.matched_toc
                    )
                    else StructureOrigin.INFERRED
                )

                heading_node = Node(
                    node_id=heading_node_id,
                    document_id=document.document_id,
                    parent_id=parent.node_id,
                    depth=parent.depth + 1,
                    heading_level=level,
                    local_title=heading.text,
                    title_path=(
                        list(parent.title_path)
                        + [heading.text]
                    ),
                    order_index=next_order,
                    node_type=NodeType.HEADING,
                    structure_origin=origin,
                    metadata={
                        "source_page_index": block.page_index,
                        "source_block_id": block.block_id,
                        "heading_score": heading.score,
                        "heading_confidence": heading.confidence,
                        "matched_toc": heading.matched_toc,
                        "heading_reasons": list(
                            heading.reasons
                        ),
                    },
                )

                add_node(heading_node)

                heading_stack.append(
                    (level, heading_node)
                )

                add_content_block(
                    block,
                    heading_node,
                )

            else:

                parent = (
                    heading_stack[-1][1]
                    if heading_stack
                    else root
                )

                add_content_block(
                    block,
                    parent,
                )

        result = HierarchyBuildResult(
            root_id=root_id,
            nodes=tuple(nodes),
            block_to_leaf=block_to_leaf,
        )

        # Validate the hierarchy immediately after construction.
        validate_hierarchy(
            document,
            {
                node.node_id: node
                for node in result.nodes
            },
        )

        return result


def build_document_hierarchy(
    document: Document,
    extraction: PDFExtractionResult,
    assessment: StructureAssessment,
) -> HierarchyBuildResult:
    """Convenience function for hierarchy construction."""

    return HierarchyBuilder().build(
        document,
        extraction,
        assessment,
    )
