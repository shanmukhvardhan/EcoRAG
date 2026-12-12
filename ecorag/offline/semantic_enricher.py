
"""Bottom-up semantic enrichment of EcoRag document hierarchies."""

from copy import deepcopy
from dataclasses import dataclass
import json
import re

from ecorag.core.schemas import (
    Document,
    Node,
    NodeType,
    Passage,
)

from ecorag.core.validation import validate_hierarchy

from ecorag.models.llm_client import TextGenerator


@dataclass(frozen=True)
class SemanticEnrichmentResult:
    """Result of semantic hierarchy enrichment."""

    nodes: tuple[Node, ...]

    enriched_node_ids: tuple[str, ...]

    leaf_count: int
    internal_count: int

    @property
    def enriched_count(self) -> int:
        return len(self.enriched_node_ids)


def _extract_json(response: str) -> dict:
    """Extract a JSON object from an LLM response."""

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Empty LLM response.")

    cleaned = response.strip()

    # Remove optional Markdown code fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "LLM response does not contain valid JSON."
            )

        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(
                "LLM returned malformed JSON."
            ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "LLM response must be a JSON object."
        )

    return data


def _validate_enrichment(data: dict) -> tuple[str, list[str]]:
    """Validate summary and key-point output."""

    summary = data.get("summary")
    key_points = data.get("key_points")

    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(
            "LLM response must contain a nonempty summary."
        )

    if not isinstance(key_points, list):
        raise ValueError(
            "LLM response must contain a key_points list."
        )

    if not all(
        isinstance(point, str) and point.strip()
        for point in key_points
    ):
        raise ValueError(
            "Every key point must be a nonempty string."
        )

    return (
        summary.strip(),
        [point.strip() for point in key_points],
    )


def _leaf_prompt(
    node: Node,
    passages: list[Passage],
) -> str:
    """Create the leaf-level extraction prompt."""

    evidence = "\n\n".join(
        passage.original_text
        for passage in passages
    )

    return f"""
Analyze the following technical document content.

Section title: {node.local_title}

Section path: {" > ".join(node.title_path)}

SOURCE CONTENT:
{evidence}

Tasks:
1. Extract the important factual knowledge points.
2. Write a concise summary of the content.
3. Do not introduce facts that are absent from the source.
4. Preserve technical terminology and numerical values.
5. If the content is incomplete, do not guess missing information.

Return ONLY a valid JSON object in this format:

{{
    "summary": "Concise summary",
    "key_points": [
        "Knowledge point 1",
        "Knowledge point 2"
    ]
}}
""".strip()


def _parent_prompt(
    node: Node,
    children: list[Node],
) -> str:
    """Create the parent-level aggregation prompt."""

    child_data = []

    for child in children:
        child_data.append(
            {
                "title": child.local_title,
                "summary": child.summary,
                "key_points": child.key_points,
            }
        )

    return f"""
Create a higher-level semantic summary for this document section.

Parent title: {node.local_title}

Parent title path: {" > ".join(node.title_path)}

CHILD SECTION INFORMATION:

{json.dumps(child_data, ensure_ascii=False, indent=2)}

Tasks:
1. Aggregate the main knowledge from the children.
2. Identify relationships between their topics.
3. Produce a concise parent-level summary.
4. Preserve important technical facts and values.
5. Do not invent information.
6. Avoid simply concatenating the child summaries.

Return ONLY a valid JSON object:

{{
    "summary": "Aggregated parent summary",
    "key_points": [
        "Aggregated knowledge point 1",
        "Aggregated knowledge point 2"
    ]
}}
""".strip()


class SemanticEnricher:
    """Generate summaries and knowledge points bottom-up."""

    def __init__(
        self,
        llm: TextGenerator,
        max_tokens: int = 1200,
    ):
        if max_tokens <= 0:
            raise ValueError(
                "max_tokens must be positive."
            )

        self.llm = llm
        self.max_tokens = max_tokens

    def enrich(
        self,
        document: Document,
        nodes: list[Node] | tuple[Node, ...],
        passages: list[Passage] | tuple[Passage, ...],
    ) -> SemanticEnrichmentResult:
        """Enrich leaves first, then aggregate their parents."""

        node_lookup = {
            node.node_id: deepcopy(node)
            for node in nodes
        }

        if document.root_id not in node_lookup:
            raise ValueError(
                "Document root node is missing."
            )

        if len(node_lookup) != len(nodes):
            raise ValueError(
                "Duplicate node identifiers."
            )

        passages_by_node = {}

        for passage in passages:

            if passage.document_id != document.document_id:
                raise ValueError(
                    f"Passage {passage.passage_id} "
                    "belongs to another document."
                )

            if passage.node_id not in node_lookup:
                raise ValueError(
                    f"Missing passage owner: {passage.node_id}"
                )

            passages_by_node.setdefault(
                passage.node_id,
                [],
            ).append(passage)

        for owned in passages_by_node.values():
            owned.sort(
                key=lambda passage: passage.order_index
            )

        enriched_ids = []
        visited = set()
        active = set()

        def visit(node_id: str) -> None:
            """Postorder traversal: children before parent."""

            if node_id in active:
                raise ValueError(
                    f"Hierarchy cycle detected at {node_id}."
                )

            if node_id in visited:
                raise ValueError(
                    f"Node appears more than once: {node_id}."
                )

            active.add(node_id)

            node = node_lookup[node_id]

            children = []

            for child_id in node.children_ids:

                if child_id not in node_lookup:
                    raise ValueError(
                        f"Missing child node: {child_id}"
                    )

                child = node_lookup[child_id]

                if child.parent_id != node_id:
                    raise ValueError(
                        f"Invalid parent relationship: {child_id}"
                    )

                visit(child_id)
                children.append(node_lookup[child_id])

            owned_passages = passages_by_node.get(
                node_id,
                [],
            )

            # Leaf enrichment uses original evidence.
            if owned_passages:

                response = self.llm.generate(
                    _leaf_prompt(
                        node,
                        owned_passages,
                    ),
                    max_tokens=self.max_tokens,
                )

                summary, key_points = _validate_enrichment(
                    _extract_json(response)
                )

                node.summary = summary
                node.key_points = key_points

                enriched_ids.append(node_id)

            # Internal node enrichment aggregates children.
            elif children:

                enriched_children = [
                    child
                    for child in children
                    if child.summary.strip()
                ]

                if enriched_children:

                    response = self.llm.generate(
                        _parent_prompt(
                            node,
                            enriched_children,
                        ),
                        max_tokens=self.max_tokens,
                    )

                    summary, key_points = _validate_enrichment(
                        _extract_json(response)
                    )

                    node.summary = summary
                    node.key_points = key_points

                    enriched_ids.append(node_id)

            active.remove(node_id)
            visited.add(node_id)

        visit(document.root_id)

        if visited != set(node_lookup):
            missing = set(node_lookup) - visited

            raise ValueError(
                f"Disconnected hierarchy nodes: {sorted(missing)}"
            )

        # Check the enriched hierarchy against the shared contract.
        validate_hierarchy(
            document,
            node_lookup,
        )

        ordered_nodes = tuple(
            sorted(
                node_lookup.values(),
                key=lambda node: node.order_index,
            )
        )

        leaf_count = sum(
            node.is_leaf
            for node in ordered_nodes
        )

        internal_count = len(ordered_nodes) - leaf_count

        return SemanticEnrichmentResult(
            nodes=ordered_nodes,
            enriched_node_ids=tuple(enriched_ids),
            leaf_count=leaf_count,
            internal_count=internal_count,
        )


def enrich_document_hierarchy(
    document: Document,
    nodes: list[Node] | tuple[Node, ...],
    passages: list[Passage] | tuple[Passage, ...],
    llm: TextGenerator,
) -> SemanticEnrichmentResult:
    """Convenience function for semantic enrichment."""

    return SemanticEnricher(llm).enrich(
        document,
        nodes,
        passages,
    )
