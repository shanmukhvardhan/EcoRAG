"""Bottom-up semantic enrichment of EcoRag document hierarchies.

Features:
- Evidence-grounded leaf summaries.
- Bottom-up parent aggregation.
- Robust JSON parsing for technical and mathematical text.
- Controlled retry for malformed LLM responses.
- Enrichment progress reporting.
- Configurable prompt character budgeting.
- Bounded leaf evidence batching.
- Multi-stage parent semantic aggregation.
- Aggregation termination safeguards.
- No fabricated fallback summaries.
"""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
import json
import re

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
)

from ecorag.core.validation import validate_hierarchy

from ecorag.models.llm_client import TextGenerator

from ecorag.offline.prompt_budget import (
    DEFAULT_PROMPT_CHAR_BUDGET,
    partition_by_prompt_budget,
    split_source_text,
)


@dataclass(frozen=True)
class SemanticEnrichmentResult:
    """Result of semantic hierarchy enrichment."""

    nodes: tuple[Node, ...]

    enriched_node_ids: tuple[str, ...]

    leaf_count: int
    internal_count: int

    llm_call_count: int = 0
    retry_count: int = 0

    @property
    def enriched_count(self) -> int:
        return len(self.enriched_node_ids)


def _repair_invalid_json_backslashes(text: str) -> str:
    """Safely escape invalid JSON and common LaTeX backslashes."""

    latex_commands = {
        "alpha", "beta", "gamma", "delta", "epsilon",
        "theta", "lambda", "mu", "nu", "xi", "pi",
        "rho", "sigma", "tau", "phi", "psi", "omega",
        "frac", "sqrt", "sum", "prod", "int",
        "partial", "infty", "times", "cdot",
        "text", "textbf", "textit", "mathrm",
        "mathbf", "mathbb", "operatorname",
        "begin", "end", "left", "right",
        "usepackage", "section", "subsection",
        "cite", "ref", "label",
    }

    result = []
    index = 0

    while index < len(text):

        if text[index] != "\\":
            result.append(text[index])
            index += 1
            continue

        command_match = re.match(
            r"\\([A-Za-z]+)",
            text[index:],
        )

        if command_match:
            command = command_match.group(1)

            if command in latex_commands:
                result.append("\\\\")
                result.append(command)
                index += len(command) + 1
                continue

        if index + 1 >= len(text):
            result.append("\\\\")
            index += 1
            continue

        following = text[index + 1]

        if following in {
            '"', "\\", "/", "b", "f", "n", "r", "t"
        }:
            result.append(text[index:index + 2])
            index += 2
            continue

        if following == "u":
            digits = text[index + 2:index + 6]

            if (
                len(digits) == 4
                and all(
                    character in "0123456789abcdefABCDEF"
                    for character in digits
                )
            ):
                result.append(text[index:index + 6])
                index += 6
                continue

        result.append("\\\\")
        index += 1

    return "".join(result)


def _extract_json(response: str) -> dict:
    """Extract a JSON object from an LLM response.

    Handles Markdown fences and invalid literal backslashes
    without modifying valid JSON escapes.
    """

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
    ).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end <= start:
        raise ValueError(
            "LLM response does not contain a JSON object."
        )

    candidates = [cleaned]

    extracted = cleaned[start:end + 1]

    if extracted != cleaned:
        candidates.append(extracted)

    errors = []

    for candidate in candidates:

        # First attempt: strict JSON parsing.
        try:
            data = json.loads(candidate)

        except json.JSONDecodeError as first_error:

            errors.append(first_error)

            # Second attempt: repair invalid literal backslashes.
            repaired = _repair_invalid_json_backslashes(
                candidate
            )

            try:
                data = json.loads(repaired)

            except json.JSONDecodeError as second_error:
                errors.append(second_error)
                continue

        if not isinstance(data, dict):
            raise ValueError(
                "LLM response must be a JSON object."
            )

        return data

    raise ValueError(
        "LLM returned malformed JSON after safe "
        "backslash repair: "
        f"{errors[-1]}"
    ) from errors[-1]


def _validate_enrichment(
    data: dict,
) -> tuple[str, list[str]]:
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
    """Create the evidence-grounded leaf extraction prompt."""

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
3. Do not introduce facts absent from the source.
4. Preserve technical terminology and numerical values.
5. Preserve mathematical and LaTeX notation accurately.
6. If the content is incomplete, do not guess missing information.

JSON OUTPUT REQUIREMENTS:
1. Return exactly one valid JSON object.
2. Do not include Markdown code fences.
3. Do not include explanations outside the JSON.
4. Escape every literal backslash inside JSON strings.
5. Represent a literal backslash as \\ in JSON.
6. Use valid Unicode characters where appropriate.
7. Do not truncate the JSON response.

Return this structure:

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
5. Preserve mathematical and technical notation.
6. Do not invent information.
7. Avoid simply concatenating child summaries.

JSON OUTPUT REQUIREMENTS:
1. Return exactly one valid JSON object.
2. Do not include Markdown code fences.
3. Do not include explanations outside the JSON.
4. Escape every literal backslash inside JSON strings.
5. Represent a literal backslash as \\ in JSON.
6. Do not truncate the response.

Return this structure:

{{
    "summary": "Aggregated parent summary",
    "key_points": [
        "Aggregated knowledge point 1",
        "Aggregated knowledge point 2"
    ]
}}
""".strip()


def _correction_prompt(
    original_prompt: str,
    invalid_response: str,
    error: str,
) -> str:
    """Ask the LLM to correct only the response format.

    The original source analysis remains the authoritative task.
    """

    return f"""
Your previous response could not be parsed as valid JSON.

Parsing error:
{error}

Your previous response:
{invalid_response}

Original task and source information:
{original_prompt}

Please regenerate the answer.

IMPORTANT:
1. Follow the original task.
2. Use only the supplied source information.
3. Preserve the factual meaning of the original task.
4. Return exactly one valid JSON object.
5. Do not include Markdown code fences.
6. Escape all literal backslashes inside JSON strings.
7. Ensure every string is correctly quoted.
8. Do not add unsupported information.

Required structure:

{{
    "summary": "Concise summary",
    "key_points": [
        "Knowledge point 1",
        "Knowledge point 2"
    ]
}}
""".strip()


class SemanticEnricher:
    """Generate summaries and knowledge points bottom-up."""

    def __init__(
        self,
        llm: TextGenerator,
        max_tokens: int = 1200,
        max_retries: int = 1,
        progress_interval: int = 10,
        prompt_char_budget: int = DEFAULT_PROMPT_CHAR_BUDGET,
        max_aggregation_rounds: int = 16,
        enable_compression_recovery: bool = True,
    ):
        if llm is None:
            raise ValueError("An LLM is required.")

        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError(
                "max_tokens must be positive."
            )

        if type(max_retries) is not int or max_retries < 0:
            raise ValueError(
                "max_retries must be a nonnegative integer."
            )

        if (
            type(progress_interval) is not int
            or progress_interval <= 0
        ):
            raise ValueError(
                "progress_interval must be positive."
            )

        if (
            type(prompt_char_budget) is not int
            or prompt_char_budget <= 0
        ):
            raise ValueError(
                "prompt_char_budget must be positive."
            )

        if (
            type(max_aggregation_rounds) is not int
            or max_aggregation_rounds <= 0
        ):
            raise ValueError(
                "max_aggregation_rounds must be positive."
            )

        if type(enable_compression_recovery) is not bool:
            raise ValueError("enable_compression_recovery must be boolean.")

        self.enable_compression_recovery = enable_compression_recovery
        self.llm = llm
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.progress_interval = progress_interval

        self.prompt_char_budget = prompt_char_budget
        self.max_aggregation_rounds = max_aggregation_rounds

        self._llm_call_count = 0
        self._retry_count = 0

    def _generate_enrichment(
        self,
        prompt: str,
        node_id: str,
    ) -> tuple[str, list[str]]:
        """Generate, parse, validate and retry one bounded task."""

        current_prompt = prompt

        for attempt in range(self.max_retries + 1):

            # Enforce the budget before every model call.
            if len(current_prompt) > self.prompt_char_budget:

                if attempt == 0:
                    raise ValueError(
                        f"Prompt budget exceeded for node "
                        f"{node_id}."
                    )

                # The correction prompt may be too large.
                # Retry the original bounded task instead.
                current_prompt = prompt

            self._llm_call_count += 1

            response = self.llm.generate(
                current_prompt,
                max_tokens=self.max_tokens,
            )

            try:
                data = _extract_json(response)

                return _validate_enrichment(data)

            except ValueError as exc:

                if attempt >= self.max_retries:
                    raise ValueError(
                        f"Semantic enrichment failed for node "
                        f"{node_id} after {attempt + 1} attempt(s): "
                        f"{exc}"
                    ) from exc

                self._retry_count += 1

                print(
                    f"\n[Semantic retry] Node {node_id}: "
                    f"attempt {attempt + 2}/"
                    f"{self.max_retries + 1}"
                )

                current_prompt = _correction_prompt(
                    original_prompt=prompt,
                    invalid_response=response,
                    error=str(exc),
                )

        raise RuntimeError(
            f"Unexpected enrichment failure for node {node_id}."
        )

    def _compress_intermediates(self, node, children):
        """Recover stalled aggregation without altering stored evidence.

        Each accepted temporary representation must fit twice in the
        ordinary parent prompt. Equal titles and additive JSON rendering
        then ensure that any two accepted representations fit together.
        """
        def representation(summary, key_points):
            return SimpleNamespace(
                local_title="Compressed representation",
                summary=summary,
                key_points=key_points,
            )

        empty = representation("", [])
        target = (self.prompt_char_budget - len(
            _parent_prompt(node, [empty, empty])
        )) // 2
        if target < 64:
            raise ValueError(
                f"Semantic aggregation cannot reduce node {node.node_id}: "
                "insufficient compression budget."
            )

        compressed = []
        for child in children:
            candidate = representation(child.summary, list(child.key_points))
            if len(_parent_prompt(node, [candidate, candidate])) <= self.prompt_char_budget:
                compressed.append(candidate)
                continue

            # Replace an existing instruction rather than append to a
            # potentially full prompt. Validate the complete rendered input.
            for attempt in range(self.max_retries + 1):
                goal = max(32, target // (attempt + 1))
                instruction = (
                    f"Compress to at most {goal} characters total across "
                    "summary and key points. Remove repetition; preserve "
                    "distinct facts and values. Use short phrases."
                )
                prompt = _parent_prompt(node, [child]).replace(
                    "3. Produce a concise parent-level summary.",
                    "3. " + instruction,
                    1,
                )
                if len(prompt) > self.prompt_char_budget:
                    # Compact only the JSON formatting, never its contents.
                    payload = [{"title": child.local_title,
                                "summary": child.summary,
                                "key_points": child.key_points}]
                    prompt = prompt.replace(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                        1,
                    )
                if len(prompt) > self.prompt_char_budget:
                    raise ValueError(
                        f"Semantic aggregation cannot reduce node {node.node_id}: "
                        "compression input exceeds prompt budget."
                    )
                summary, points = self._generate_enrichment(prompt, node.node_id)
                candidate = representation(summary, points)
                if len(_parent_prompt(node, [candidate, candidate])) <= self.prompt_char_budget:
                    compressed.append(candidate)
                    break
            else:
                raise ValueError(
                    f"Semantic aggregation cannot reduce node {node.node_id}: "
                    "compression output exceeds representation budget."
                )
        return compressed

    def _aggregate_bounded(
        self,
        node,
        children,
    ) -> tuple[str, list[str]]:
        """Aggregate child summaries using bounded prompts.

        Small inputs retain the original single-call behavior.

        Large inputs are partitioned into ordered groups,
        summarized independently and reduced until the final
        aggregation prompt fits within the configured budget.

        Intermediate results are temporary objects and are
        never inserted into the document hierarchy.
        """

        current = list(children)

        if not current:
            raise ValueError(
                f"No child information available for "
                f"node {node.node_id}."
            )

        recovery_used = False

        for round_index in range(
            self.max_aggregation_rounds
        ):

            prompt = _parent_prompt(
                node,
                current,
            )

            # The current aggregation fits the budget.
            if len(prompt) <= self.prompt_char_budget:
                return self._generate_enrichment(
                    prompt,
                    node.node_id,
                )

            # Partition child information without dropping items.
            batches = partition_by_prompt_budget(
                current,
                lambda batch: _parent_prompt(
                    node,
                    batch,
                ),
                self.prompt_char_budget,
            )

            reduced = []

            for batch_index, batch in enumerate(batches):

                summary, key_points = (
                    self._generate_enrichment(
                        _parent_prompt(
                            node,
                            batch,
                        ),
                        node.node_id,
                    )
                )

                reduced.append(
                    SimpleNamespace(
                        local_title=(
                            f"Aggregation round "
                            f"{round_index + 1}, "
                            f"group {batch_index + 1}"
                        ),
                        summary=summary,
                        key_points=key_points,
                    )
                )

            old_size = len(
                _parent_prompt(
                    node,
                    current,
                )
            )

            new_size = len(
                _parent_prompt(
                    node,
                    reduced,
                )
            )

            # Stop explicitly if aggregation makes no progress.
            if (
                len(reduced) >= len(current)
                and new_size >= old_size
            ):
                if self.enable_compression_recovery and not recovery_used:
                    # Recover from the pre-expansion representations.
                    current = self._compress_intermediates(node, current)
                    recovery_used = True
                    continue
                raise ValueError(
                    "Semantic aggregation cannot "
                    f"reduce node {node.node_id} "
                    "within the prompt budget."
                )

            current = reduced

        # Allow the final reduction round to succeed if its
        # resulting aggregation prompt now fits the budget.
        final_prompt = _parent_prompt(
            node,
            current,
        )

        if len(final_prompt) <= self.prompt_char_budget:
            return self._generate_enrichment(
                final_prompt,
                node.node_id,
            )

        raise ValueError(
            "Maximum semantic aggregation rounds "
            f"exceeded for node {node.node_id}."
        )

    def _enrich_leaf_bounded(
        self,
        node,
        passages,
    ) -> tuple[str, list[str]]:
        """Enrich original evidence using bounded source batches.

        Original passages and their source spans remain unchanged.
        Only temporary model-input fragments are created.
        """

        prompt = _leaf_prompt(
            node,
            passages,
        )

        # Preserve the original behavior for small leaves.
        if len(prompt) <= self.prompt_char_budget:
            return self._generate_enrichment(
                prompt,
                node.node_id,
            )

        # Calculate how much space remains after the prompt
        # instructions, section title and title path.
        overhead = len(
            _leaf_prompt(
                node,
                [],
            )
        )

        available = (
            self.prompt_char_budget - overhead
        )

        if available <= 0:
            raise ValueError(
                f"Leaf prompt overhead exceeds budget "
                f"for node {node.node_id}."
            )

        fragments = []

        # Split only temporary prompt input, not stored passages.
        for passage in passages:

            for fragment in split_source_text(
                passage.original_text,
                available,
            ):
                fragments.append(
                    SimpleNamespace(
                        original_text=fragment,
                    )
                )

        if not fragments:
            raise ValueError(
                f"No source fragments available for "
                f"node {node.node_id}."
            )

        # Build batches using the complete rendered prompt length.
        batches = partition_by_prompt_budget(
            fragments,
            lambda batch: _leaf_prompt(
                node,
                batch,
            ),
            self.prompt_char_budget,
        )

        partial_results = []

        for batch_index, batch in enumerate(batches):

            summary, key_points = (
                self._generate_enrichment(
                    _leaf_prompt(
                        node,
                        batch,
                    ),
                    node.node_id,
                )
            )

            partial_results.append(
                SimpleNamespace(
                    local_title=(
                        f"Evidence batch {batch_index + 1}"
                    ),
                    summary=summary,
                    key_points=key_points,
                )
            )

        # Combine the partial evidence summaries.
        return self._aggregate_bounded(
            node,
            partial_results,
        )

    def _enrich_parent_bounded(
        self,
        node,
        children,
    ) -> tuple[str, list[str]]:
        """Enrich an internal hierarchy node."""

        return self._aggregate_bounded(
            node,
            children,
        )

    def enrich(
        self,
        document: Document,
        nodes: list[Node] | tuple[Node, ...],
        passages: list[Passage] | tuple[Passage, ...],
    ) -> SemanticEnrichmentResult:
        """Enrich leaves first, then aggregate their parents."""

        if not nodes:
            raise ValueError(
                "Cannot enrich an empty hierarchy."
            )

        self._llm_call_count = 0
        self._retry_count = 0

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

        total_nodes = len(node_lookup)

        def report_progress() -> None:
            completed = len(enriched_ids)

            if (
                completed % self.progress_interval == 0
                or completed == total_nodes
            ):
                print(
                    f"\rSemantic enrichment: "
                    f"{completed}/{total_nodes} nodes | "
                    f"LLM calls: {self._llm_call_count} | "
                    f"Retries: {self._retry_count}",
                    end="\n" if completed == total_nodes else "",
                    flush=True,
                )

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

                summary, key_points = (
                    self._enrich_leaf_bounded(
                        node,
                        owned_passages,
                    )
                )

                node.summary = summary
                node.key_points = key_points

                enriched_ids.append(node_id)
                report_progress()

            # Internal node enrichment aggregates children.
            elif children:

                enriched_children = [
                    child
                    for child in children
                    if child.summary.strip()
                ]

                if enriched_children:

                    summary, key_points = (
                        self._enrich_parent_bounded(
                            node,
                            enriched_children,
                        )
                    )

                    node.summary = summary
                    node.key_points = key_points

                    enriched_ids.append(node_id)
                    report_progress()

            active.remove(node_id)
            visited.add(node_id)

        visit(document.root_id)

        if visited != set(node_lookup):
            missing = set(node_lookup) - visited

            raise ValueError(
                f"Disconnected hierarchy nodes: {sorted(missing)}"
            )

        # Validate the enriched hierarchy.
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
            llm_call_count=self._llm_call_count,
            retry_count=self._retry_count,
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
