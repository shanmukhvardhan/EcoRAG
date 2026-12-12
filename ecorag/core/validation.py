"""Data integrity validation for EcoRAG.

Hierarchy validation is an EcoRAG engineering extension
of the HiSem-RAG methodological foundation.
"""

import math

from collections.abc import Mapping, Sequence
from ecorag.core.interfaces import SourceTextResolver
from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    PDFSourceSpan,
    BenchmarkSourceSpan,
    SourceSpan,
    EmbeddingConfig,
    IndexManifest,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)


SUPPORTED_SCHEMA_VERSION = "1.0.0"

SUPPORTED_DTYPES = {
    "float16",
    "float32",
    "float64",
}

NORMALIZATION_TOLERANCE = 1e-6


# ==================================================
# Exceptions
# ==================================================

class ValidationError(ValueError):
    """Base exception for EcoRAG validation failures."""


class DocumentValidationError(ValidationError):
    """Invalid document metadata."""


class HierarchyValidationError(ValidationError):
    """Invalid hierarchy structure."""


class PassageValidationError(ValidationError):
    """Invalid evidence passage."""


class SourceSpanValidationError(ValidationError):
    """Invalid source provenance."""


class EmbeddingValidationError(ValidationError):
    """Invalid embedding or configuration."""


class ManifestValidationError(ValidationError):
    """Invalid index manifest."""


# ==================================================
# Shared validation helpers
# ==================================================

def _require(
    condition: bool,
    message: str,
    error_class: type[ValidationError],
) -> None:
    if not condition:
        raise error_class(message)


def _nonempty_string(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _nonnegative_integer(value) -> bool:
    return type(value) is int and value >= 0


def _positive_integer(value) -> bool:
    return type(value) is int and value > 0


def _string_list(value) -> bool:
    return (
        isinstance(value, list)
        and all(_nonempty_string(item) for item in value)
    )


def _finite_number(value) -> bool:
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


# ==================================================
# Document validation
# ==================================================

def validate_document(document: Document) -> None:
    error = DocumentValidationError

    _require(
        isinstance(document, Document),
        "Expected a Document object.",
        error,
    )

    for name in (
        "document_id",
        "version",
        "content_hash",
        "root_id",
        "title",
        "source_name",
    ):
        _require(
            _nonempty_string(getattr(document, name)),
            f"Document {name} must be a nonempty string.",
            error,
        )

    _require(
        isinstance(document.source_type, SourceType),
        "Invalid document source type.",
        error,
    )

    _require(
        isinstance(document.structure_case, StructureCase),
        "Invalid document structure case.",
        error,
    )

    if document.page_count is not None:
        _require(
            _positive_integer(document.page_count),
            "Document page_count must be positive.",
            error,
        )

    if document.source_type is SourceType.PDF:
        _require(
            _positive_integer(document.page_count),
            "PDF documents require a positive page_count.",
            error,
        )

    _require(
        isinstance(document.source_metadata, dict),
        "Document source_metadata must be a dictionary.",
        error,
    )


# ==================================================
# Node validation
# ==================================================

def validate_node(node: Node) -> None:
    error = HierarchyValidationError

    _require(
        isinstance(node, Node),
        "Expected a Node object.",
        error,
    )

    for name in (
        "node_id",
        "document_id",
        "local_title",
    ):
        _require(
            _nonempty_string(getattr(node, name)),
            f"Node {name} must be a nonempty string.",
            error,
        )

    _require(
        node.parent_id is None
        or _nonempty_string(node.parent_id),
        f"Node {node.node_id} has invalid parent_id.",
        error,
    )

    _require(
        _nonnegative_integer(node.depth),
        f"Node {node.node_id} has invalid depth.",
        error,
    )

    _require(
        _nonnegative_integer(node.order_index),
        f"Node {node.node_id} has invalid order_index.",
        error,
    )

    if node.heading_level is not None:
        _require(
            _positive_integer(node.heading_level),
            f"Node {node.node_id} has invalid heading_level.",
            error,
        )

    _require(
        isinstance(node.node_type, NodeType),
        f"Node {node.node_id} has invalid node_type.",
        error,
    )

    _require(
        isinstance(node.structure_origin, StructureOrigin),
        f"Node {node.node_id} has invalid structure_origin.",
        error,
    )

    _require(
        _string_list(node.title_path)
        and bool(node.title_path),
        f"Node {node.node_id} has invalid title_path.",
        error,
    )

    _require(
        node.title_path[-1] == node.local_title,
        f"Node {node.node_id} title_path does not end "
        "with local_title.",
        error,
    )

    _require(
        _string_list(node.children_ids),
        f"Node {node.node_id} has invalid children_ids.",
        error,
    )

    _require(
        len(node.children_ids) == len(set(node.children_ids)),
        f"Node {node.node_id} contains duplicate children.",
        error,
    )

    _require(
        node.node_id not in node.children_ids,
        f"Node {node.node_id} references itself as a child.",
        error,
    )

    _require(
        isinstance(node.summary, str),
        f"Node {node.node_id} summary must be a string.",
        error,
    )

    _require(
        _string_list(node.key_points),
        f"Node {node.node_id} has invalid key_points.",
        error,
    )

    _require(
        isinstance(node.metadata, dict),
        f"Node {node.node_id} metadata must be a dictionary.",
        error,
    )

    if node.node_type is NodeType.ROOT:
        _require(
            node.parent_id is None
            and node.depth == 0,
            "Root node must have no parent and depth zero.",
            error,
        )

        _require(
            node.title_path == [node.local_title],
            "Root title_path must contain only its title.",
            error,
        )

    else:
        _require(
            node.parent_id is not None
            and node.depth > 0,
            f"Non-root node {node.node_id} requires a parent "
            "and positive depth.",
            error,
        )

    if node.node_type is NodeType.CONTENT_CHUNK:
        _require(
            node.is_leaf,
            f"Content chunk {node.node_id} cannot have children.",
            error,
        )


# ==================================================
# Hierarchy validation
# ==================================================

def validate_hierarchy(
    document: Document,
    nodes: Mapping[str, Node],
) -> None:
    validate_document(document)

    error = HierarchyValidationError

    _require(
        isinstance(nodes, Mapping) and bool(nodes),
        "Hierarchy must contain nodes.",
        error,
    )

    for node_id, node in nodes.items():
        validate_node(node)

        _require(
            node_id == node.node_id,
            f"Node mapping key {node_id} does not match node_id.",
            error,
        )

        _require(
            node.document_id == document.document_id,
            f"Node {node_id} belongs to another document.",
            error,
        )

    roots = [
        node.node_id
        for node in nodes.values()
        if node.parent_id is None
    ]

    _require(
        len(roots) == 1,
        "Hierarchy must contain exactly one root.",
        error,
    )

    _require(
        document.root_id in nodes,
        "Document root_id does not exist.",
        error,
    )

    _require(
        roots[0] == document.root_id,
        "Document root_id does not match hierarchy root.",
        error,
    )

    _require(
        nodes[document.root_id].node_type is NodeType.ROOT,
        "Document root must have ROOT node type.",
        error,
    )

    # Validate every declared child and parent reference.

    for node in nodes.values():
        sibling_orders = set()

        for child_id in node.children_ids:
            _require(
                child_id in nodes,
                f"Node {node.node_id} references missing "
                f"child {child_id}.",
                error,
            )

            child = nodes[child_id]

            _require(
                child.parent_id == node.node_id,
                f"Parent-child mismatch: "
                f"{node.node_id} -> {child_id}.",
                error,
            )

            _require(
                child.order_index not in sibling_orders,
                f"Duplicate sibling order under {node.node_id}.",
                error,
            )

            sibling_orders.add(child.order_index)

        if node.parent_id is not None:
            _require(
                node.parent_id in nodes,
                f"Node {node.node_id} references missing parent.",
                error,
            )

            parent = nodes[node.parent_id]

            _require(
                node.node_id in parent.children_ids,
                f"Parent {parent.node_id} does not reference "
                f"child {node.node_id}.",
                error,
            )

    # Iterative depth-first search across all components.
    # State: 0 = unvisited, 1 = active, 2 = completed.

    state = {
        node_id: 0
        for node_id in nodes
    }

    for start_id in nodes:
        if state[start_id] != 0:
            continue

        stack = [(start_id, False)]

        while stack:
            node_id, exiting = stack.pop()

            if exiting:
                state[node_id] = 2
                continue

            if state[node_id] == 1:
                raise HierarchyValidationError(
                    f"Cycle detected at node {node_id}."
                )

            if state[node_id] == 2:
                continue

            state[node_id] = 1
            stack.append((node_id, True))

            for child_id in reversed(
                nodes[node_id].children_ids
            ):
                stack.append((child_id, False))

    # Verify reachability from the actual document root.

    visited = set()
    stack = [document.root_id]

    while stack:
        node_id = stack.pop()

        if node_id in visited:
            continue

        visited.add(node_id)

        stack.extend(
            nodes[node_id].children_ids
        )

    _require(
        visited == set(nodes),
        f"Unreachable nodes: {sorted(set(nodes) - visited)}.",
        error,
    )

    # Validate depth and title-path propagation.

    for node in nodes.values():
        if node.parent_id is None:
            continue

        parent = nodes[node.parent_id]

        _require(
            node.depth == parent.depth + 1,
            f"Invalid depth for node {node.node_id}.",
            error,
        )

        _require(
            node.title_path
            == parent.title_path + [node.local_title],
            f"Invalid title path for node {node.node_id}.",
            error,
        )


# ==================================================
# SourceSpan validation
# ==================================================

def validate_source_span(
    span: SourceSpan,
    document: Document | None = None,
) -> None:
    error = SourceSpanValidationError

    _require(
        isinstance(
            span,
            (PDFSourceSpan, BenchmarkSourceSpan),
        ),
        "Unsupported source span type.",
        error,
    )

    _require(
        _nonnegative_integer(span.char_start),
        "Source span char_start must be nonnegative.",
        error,
    )

    _require(
        _nonnegative_integer(span.char_end),
        "Source span char_end must be nonnegative.",
        error,
    )

    _require(
        span.char_end > span.char_start,
        "Source span char_end must exceed char_start.",
        error,
    )

    if isinstance(span, PDFSourceSpan):
        _require(
            span.extraction_method is None
            or (
                isinstance(span.extraction_method, str)
                and span.extraction_method in ("native", "ocr")
            ),
            "PDF extraction_method must be native, ocr, or None.",
            error,
        )
        _require(
            span.source_type is SourceType.PDF,
            "Invalid PDF source discriminator.",
            error,
        )

        _require(
            _nonnegative_integer(span.page_index),
            "PDF page_index must be nonnegative.",
            error,
        )

        _require(
            _nonempty_string(span.block_id),
            "PDF block_id must be nonempty.",
            error,
        )

        if span.bbox is not None:
            _require(
                isinstance(span.bbox, tuple)
                and len(span.bbox) == 4,
                "PDF bounding box must contain four coordinates.",
                error,
            )

            _require(
                all(_finite_number(v) for v in span.bbox),
                "PDF bounding box coordinates must be finite.",
                error,
            )

            x0, y0, x1, y1 = span.bbox

            _require(
                x0 <= x1 and y0 <= y1,
                "Invalid PDF bounding box coordinate order.",
                error,
            )

        if document is not None:
            _require(
                document.source_type
                in (SourceType.PDF, SourceType.SYNTHETIC),
                "PDF span is incompatible with document source.",
                error,
            )

            if document.page_count is not None:
                _require(
                    span.page_index < document.page_count,
                    "PDF page_index exceeds document bounds.",
                    error,
                )

    else:
        _require(
            span.source_type is SourceType.BENCHMARK,
            "Invalid benchmark source discriminator.",
            error,
        )

        _require(
            _nonempty_string(span.source_unit_id),
            "Benchmark source_unit_id must be nonempty.",
            error,
        )

        for value in (
            span.paragraph_id,
            span.section_id,
        ):
            _require(
                value is None or _nonempty_string(value),
                "Invalid optional benchmark source identifier.",
                error,
            )

        if document is not None:
            _require(
                document.source_type
                in (SourceType.BENCHMARK, SourceType.SYNTHETIC),
                "Benchmark span is incompatible "
                "with document source.",
                error,
            )


# ==================================================
# Passage validation
# ==================================================

def validate_passage(
    passage: Passage,
    document: Document,
    nodes: Mapping[str, Node],
) -> None:
    error = PassageValidationError

    _require(
        isinstance(passage, Passage),
        "Expected a Passage object.",
        error,
    )

    for name in (
        "passage_id",
        "document_id",
        "node_id",
        "original_text",
    ):
        _require(
            _nonempty_string(getattr(passage, name)),
            f"Passage {name} must be nonempty.",
            error,
        )

    _require(
        passage.document_id == document.document_id,
        f"Passage {passage.passage_id} belongs "
        "to another document.",
        error,
    )

    _require(
        passage.node_id in nodes,
        f"Passage {passage.passage_id} has a missing owner.",
        error,
    )

    owner = nodes[passage.node_id]

    _require(
        owner.document_id == passage.document_id,
        f"Passage {passage.passage_id} has a cross-document owner.",
        error,
    )

    _require(
        owner.is_leaf,
        f"Passage {passage.passage_id} must belong to a leaf.",
        error,
    )

    _require(
        _string_list(passage.section_path)
        and bool(passage.section_path),
        f"Passage {passage.passage_id} has invalid section_path.",
        error,
    )

    _require(
        owner.title_path[:len(passage.section_path)]
        == passage.section_path,
        f"Passage {passage.passage_id} section path "
        "does not match its owner.",
        error,
    )

    _require(
        _nonnegative_integer(passage.order_index),
        f"Passage {passage.passage_id} has invalid order_index.",
        error,
    )

    _require(
        passage.normalized_text is None
        or _nonempty_string(passage.normalized_text),
        f"Passage {passage.passage_id} has invalid normalized_text.",
        error,
    )

    _require(
        isinstance(passage.source_spans, list)
        and bool(passage.source_spans),
        f"Passage {passage.passage_id} requires source spans.",
        error,
    )

    for span in passage.source_spans:
        validate_source_span(span, document)


def validate_passages(
    document: Document,
    nodes: Mapping[str, Node],
    passages: Mapping[str, Passage],
) -> None:
    error = PassageValidationError

    _require(
        isinstance(passages, Mapping),
        "Passages must be provided as a mapping.",
        error,
    )

    owner_orders = {}

    for passage_id, passage in passages.items():
        validate_passage(passage, document, nodes)

        _require(
            passage_id == passage.passage_id,
            f"Passage mapping key {passage_id} "
            "does not match passage_id.",
            error,
        )

        orders = owner_orders.setdefault(
            passage.node_id,
            set(),
        )

        _require(
            passage.order_index not in orders,
            f"Duplicate passage order under {passage.node_id}.",
            error,
        )

        orders.add(passage.order_index)

    # Every finalized leaf must own original evidence.

    for node in nodes.values():
        if node.is_leaf:
            _require(
                node.node_id in owner_orders,
                f"Leaf {node.node_id} has no evidence passages.",
                error,
            )


# ==================================================
# Embedding validation
# ==================================================

def validate_embedding_config(
    config: EmbeddingConfig,
) -> None:
    error = EmbeddingValidationError

    _require(
        isinstance(config, EmbeddingConfig),
        "Expected an EmbeddingConfig object.",
        error,
    )

    for name in (
        "model_name",
        "model_revision",
        "representation_version",
    ):
        _require(
            _nonempty_string(getattr(config, name)),
            f"Embedding {name} must be nonempty.",
            error,
        )

    _require(
        _positive_integer(config.dimension),
        "Embedding dimension must be a positive integer.",
        error,
    )

    _require(
        type(config.normalized) is bool,
        "Embedding normalized must be a Boolean.",
        error,
    )

    _require(
        isinstance(config.dtype, str)
        and config.dtype in SUPPORTED_DTYPES,
        f"Unsupported embedding dtype: {config.dtype}.",
        error,
    )


def validate_embedding(
    embedding: Sequence[float],
    config: EmbeddingConfig,
) -> None:
    validate_embedding_config(config)

    error = EmbeddingValidationError

    _require(
        isinstance(embedding, (list, tuple)),
        "Embedding must be a list or tuple.",
        error,
    )

    _require(
        len(embedding) == config.dimension,
        f"Embedding dimension mismatch: expected "
        f"{config.dimension}, received {len(embedding)}.",
        error,
    )

    _require(
        all(_finite_number(value) for value in embedding),
        "Embedding values must be finite numbers.",
        error,
    )

    norm = math.hypot(*embedding)

    _require(
        math.isfinite(norm) and norm > 0.0,
        "Embedding must have a finite, nonzero magnitude.",
        error,
    )

    if config.normalized:
        _require(
            math.isclose(
                norm,
                1.0,
                rel_tol=0.0,
                abs_tol=NORMALIZATION_TOLERANCE,
            ),
            f"Embedding is not L2-normalized: norm={norm}.",
            error,
        )


def validate_embeddings(
    nodes: Mapping[str, Node],
    embeddings: Mapping[str, Sequence[float]],
    config: EmbeddingConfig,
) -> None:
    validate_embedding_config(config)

    error = EmbeddingValidationError

    _require(
        isinstance(embeddings, Mapping),
        "Embeddings must be provided as a mapping.",
        error,
    )

    node_ids = set(nodes)
    embedding_ids = set(embeddings)

    _require(
        node_ids == embedding_ids,
        f"Embedding coverage mismatch. "
        f"Missing: {node_ids - embedding_ids}; "
        f"unexpected: {embedding_ids - node_ids}.",
        error,
    )

    for node_id, vector in embeddings.items():
        try:
            validate_embedding(vector, config)
        except EmbeddingValidationError as exc:
            raise EmbeddingValidationError(
                f"Node {node_id}: {exc}"
            ) from exc


def validate_embedding_compatibility(
    stored: EmbeddingConfig,
    active: EmbeddingConfig,
) -> None:
    validate_embedding_config(stored)
    validate_embedding_config(active)

    fields = (
        "model_name",
        "model_revision",
        "dimension",
        "normalized",
        "representation_version",
        "dtype",
    )

    for name in fields:
        _require(
            getattr(stored, name) == getattr(active, name),
            f"Embedding configuration mismatch: {name}.",
            EmbeddingValidationError,
        )


# ==================================================
# Manifest validation
# ==================================================

def validate_manifest(
    manifest: IndexManifest,
    document: Document,
    config: EmbeddingConfig | None = None,
) -> None:
    error = ManifestValidationError

    _require(
        isinstance(manifest, IndexManifest),
        "Expected an IndexManifest object.",
        error,
    )

    _require(
        manifest.schema_version == SUPPORTED_SCHEMA_VERSION,
        f"Unsupported schema version: "
        f"{manifest.schema_version}.",
        error,
    )

    _require(
        manifest.document_id == document.document_id,
        "Manifest document identity mismatch.",
        error,
    )

    _require(
        manifest.document_version == document.version,
        "Manifest document revision mismatch.",
        error,
    )

    try:
        validate_embedding_config(
            manifest.embedding_config
        )

        if config is not None:
            validate_embedding_compatibility(
                manifest.embedding_config,
                config,
            )

    except EmbeddingValidationError as exc:
        raise ManifestValidationError(
            f"Invalid manifest embedding configuration: {exc}"
        ) from exc


# ==================================================
# Complete index validation
# ==================================================

def validate_document_index(
    document: Document,
    nodes: Mapping[str, Node],
    passages: Mapping[str, Passage],
    embeddings: Mapping[str, Sequence[float]],
    manifest: IndexManifest,
) -> None:
    """Validate a finalized document index.

    Raises ValidationError or a specific subclass on failure.
    Does not modify any supplied data.
    """

    validate_document(document)

    validate_hierarchy(
        document,
        nodes,
    )

    validate_passages(
        document,
        nodes,
        passages,
    )

    validate_manifest(
        manifest,
        document,
    )

    validate_embeddings(
        nodes,
        embeddings,
        manifest.embedding_config,
    )



# ==================================================
# Source-text resolution and evidence reconstruction
# ==================================================

def resolve_source_span(
    document: Document,
    span: SourceSpan,
    resolver: SourceTextResolver,
) -> str:
    """Resolve an exact source substring using its recorded offsets."""

    validate_document(document)
    validate_source_span(span, document)

    try:
        if isinstance(span, PDFSourceSpan):
            source_text = resolver.get_pdf_block_text(
                document.document_id,
                document.version,
                span.page_index,
                span.block_id,
            )

        elif isinstance(span, BenchmarkSourceSpan):
            source_text = resolver.get_benchmark_unit_text(
                document.document_id,
                document.version,
                span.source_unit_id,
            )

        else:
            raise SourceSpanValidationError(
                "Unsupported source span type."
            )

    except KeyError as exc:
        raise SourceSpanValidationError(
            f"Unable to resolve source for document "
            f"{document.document_id}, "
            f"revision {document.version}: {exc}"
        ) from exc

    _require(
        isinstance(source_text, str),
        "Source resolver must return a string.",
        SourceSpanValidationError,
    )

    _require(
        span.char_end <= len(source_text),
        f"Source span exceeds original text bounds: "
        f"end={span.char_end}, length={len(source_text)}.",
        SourceSpanValidationError,
    )

    return source_text[
        span.char_start:span.char_end
    ]


def reconstruct_passage_text(
    passage: Passage,
    document: Document,
    resolver: SourceTextResolver,
) -> str:
    """Reconstruct evidence from source spans in recorded order.

    No implicit separators, normalization or whitespace changes
    are applied.
    """

    validate_document(document)

    _require(
        isinstance(passage, Passage),
        "Expected a Passage object.",
        PassageValidationError,
    )

    _require(
        passage.document_id == document.document_id,
        "Passage and source document identities differ.",
        PassageValidationError,
    )

    _require(
        isinstance(passage.source_spans, list)
        and bool(passage.source_spans),
        "Passage must contain source spans.",
        PassageValidationError,
    )

    parts = [
        resolve_source_span(
            document,
            span,
            resolver,
        )
        for span in passage.source_spans
    ]

    return "".join(parts)


def validate_passage_provenance(
    passage: Passage,
    document: Document,
    resolver: SourceTextResolver,
) -> None:
    """Verify that original evidence matches its source text."""

    reconstructed = reconstruct_passage_text(
        passage,
        document,
        resolver,
    )

    _require(
        reconstructed == passage.original_text,
        f"Source reconstruction mismatch for passage "
        f"{passage.passage_id}.",
        PassageValidationError,
    )


def validate_index_provenance(
    document: Document,
    passages: Mapping[str, Passage],
    resolver: SourceTextResolver,
) -> None:
    """Verify source reconstruction for every evidence passage."""

    validate_document(document)

    _require(
        isinstance(passages, Mapping),
        "Passages must be provided as a mapping.",
        PassageValidationError,
    )

    for passage_id, passage in passages.items():
        _require(
            isinstance(passage, Passage),
            "Expected a Passage object.",
            PassageValidationError,
        )

        _require(
            passage_id == passage.passage_id,
            f"Passage mapping key mismatch: {passage_id}.",
            PassageValidationError,
        )

        validate_passage_provenance(
            passage,
            document,
            resolver,
        )
