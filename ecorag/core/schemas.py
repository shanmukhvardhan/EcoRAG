"""Shared data schemas for the EcoRAG system.

The hierarchical node representation is conceptually adapted
from HiSem-RAG, with additional document and evidence
provenance requirements for EcoRAG.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class SourceType(str, Enum):
    """Supported document source types."""

    PDF = "pdf"
    BENCHMARK = "benchmark"
    SYNTHETIC = "synthetic"


class StructureCase(str, Enum):
    """Document structure classification."""

    A = "A"
    B = "B"
    C = "C"


class NodeType(str, Enum):
    """Role of a node in the document hierarchy."""

    ROOT = "root"
    HEADING = "heading"
    SECTION = "section"
    CONTENT_CHUNK = "content_chunk"


class StructureOrigin(str, Enum):
    """Method by which a hierarchy node was created."""

    EXPLICIT = "explicit"
    INFERRED = "inferred"
    SEMANTIC_SPLIT = "semantic_split"
    SYNTHETIC = "synthetic"

@dataclass
class Document:
    """Identity and source information for an indexed document.

    The document version describes the source revision,
    independently of the index schema and embedding versions.
    """

    document_id: str
    version: str
    content_hash: str
    root_id: str

    title: str
    source_name: str

    source_type: SourceType
    structure_case: StructureCase

    page_count: int | None = None

    source_metadata: dict[str, Any] = field(
        default_factory=dict
    )

@dataclass
class Node:
    """Hierarchical retrieval node in an indexed document.

    Adapted conceptually from HiSem-RAG's MyNode.

    Original evidence is stored separately in Passage objects.
    Node embeddings are accessed through the index interface.
    """

    node_id: str
    document_id: str
    parent_id: str | None

    depth: int
    heading_level: int | None

    local_title: str
    title_path: list[str]

    order_index: int

    node_type: NodeType
    structure_origin: StructureOrigin

    children_ids: list[str] = field(
        default_factory=list
    )

    summary: str = ""

    key_points: list[str] = field(
        default_factory=list
    )

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def is_leaf(self) -> bool:
        """Return whether the node declares no children."""

        return len(self.children_ids) == 0

@dataclass
class PDFSourceSpan:
    """Location of original evidence within a PDF source block.

    Page indices are zero-based.
    Character offsets are zero-based and end-exclusive.
    Offsets refer to the original extracted block text.
    """

    page_index: int
    block_id: str

    char_start: int
    char_end: int

    bbox: tuple[float, float, float, float] | None = None

    extraction_method: str | None = None
    source_type: SourceType = field(
        default=SourceType.PDF,
        init=False
    )

    @property
    def page_number(self) -> int:
        """Return the one-based physical PDF page number."""

        return self.page_index + 1


@dataclass
class BenchmarkSourceSpan:
    """Location of original evidence within a benchmark source unit.

    Character offsets are relative to the original source-unit text.
    Paragraph and section identifiers are optional.
    """

    source_unit_id: str

    char_start: int
    char_end: int

    paragraph_id: str | None = None
    section_id: str | None = None

    source_type: SourceType = field(
        default=SourceType.BENCHMARK,
        init=False
    )


SourceSpan = PDFSourceSpan | BenchmarkSourceSpan

@dataclass
class Passage:
    """Original evidence associated with a hierarchy leaf node.

    Passage.node_id is the authoritative ownership relationship.

    Original evidence is preserved independently of generated
    node summaries and normalized text.
    """

    passage_id: str
    document_id: str
    node_id: str

    original_text: str

    section_path: list[str]
    source_spans: list[SourceSpan]

    order_index: int

    normalized_text: str | None = None

@dataclass
class EmbeddingConfig:
    """Configuration describing stored embedding vectors.

    Records the model identity, model revision, expected
    dimensions, normalization policy and semantic
    representation version.

    This configuration supports compatibility checking
    between offline indexing and online retrieval.
    """

    model_name: str
    model_revision: str

    dimension: int
    normalized: bool

    representation_version: str

    dtype: str = "float32"

@dataclass
class IndexManifest:
    """Version and embedding metadata for a document index.

    Associates an index schema version with a specific
    document revision and embedding configuration.

    Supports compatibility checking and reproducibility
    across offline indexing and online retrieval.
    """

    schema_version: str

    document_id: str
    document_version: str

    embedding_config: EmbeddingConfig
