"""Shared interfaces for the EcoRAG system.

These protocols separate document access, index construction
and embedding generation from their concrete implementations.
"""

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    EmbeddingConfig,
    IndexManifest,
)


@runtime_checkable
class DocumentIndex(Protocol):
    """Read interface for a validated document index.

    Implementations may use in-memory or persistent storage.

    Missing identifiers raise KeyError. Returned objects and
    collections must not expose mutable internal index state.
    """

    def get_document(
        self,
        document_id: str,
    ) -> Document:
        """Return the requested document."""
        ...

    def get_root(
        self,
        document_id: str,
    ) -> Node:
        """Return the root node of the requested document."""
        ...

    def get_node(
        self,
        node_id: str,
    ) -> Node:
        """Return a node by its unique identifier."""
        ...

    def get_children(
        self,
        node_id: str,
    ) -> list[Node]:
        """Return immediate children in sibling order.

        Return an empty list for a valid leaf node.
        """
        ...

    def get_embedding(
        self,
        node_id: str,
    ) -> list[float]:
        """Return the stored embedding of a node."""
        ...

    def get_passage(
        self,
        passage_id: str,
    ) -> Passage:
        """Return a passage by its unique identifier."""
        ...

    def get_passages_for_node(
        self,
        node_id: str,
    ) -> list[Passage]:
        """Return directly owned passages in passage order.

        This method does not recursively search descendants.
        """
        ...

    def iter_nodes(
        self,
        document_id: str,
    ) -> Iterable[Node]:
        """Iterate over document nodes in preorder."""
        ...

    def get_embedding_config(
        self,
        document_id: str,
    ) -> EmbeddingConfig:
        """Return the document's embedding configuration."""
        ...

    def get_manifest(
        self,
        document_id: str,
    ) -> IndexManifest:
        """Return the document's index manifest."""
        ...

@runtime_checkable
class DocumentIndexWriter(Protocol):
    """Write interface for constructing a document index.

    Implementations stage index data, validate relationships
    and publish only valid index states.

    Duplicate identifiers must not silently overwrite existing
    records.
    """

    def add_document(
        self,
        document: Document,
    ) -> None:
        """Stage a document and its source metadata."""
        ...

    def add_node(
        self,
        node: Node,
    ) -> None:
        """Stage a hierarchical document node."""
        ...

    def add_passage(
        self,
        passage: Passage,
    ) -> None:
        """Stage an original evidence passage."""
        ...

    def add_embedding(
        self,
        node_id: str,
        embedding: list[float],
    ) -> None:
        """Stage an embedding associated with a node."""
        ...

    def set_embedding_config(
        self,
        document_id: str,
        config: EmbeddingConfig,
    ) -> None:
        """Set the document's embedding configuration."""
        ...

    def set_manifest(
        self,
        manifest: IndexManifest,
    ) -> None:
        """Set index version and configuration metadata."""
        ...

    def validate(
        self,
        document_id: str,
    ) -> None:
        """Validate a document and its staged index data.

        Raise an exception when validation fails.
        """
        ...

    def commit(self) -> None:
        """Validate and publish all staged index changes.

        Invalid changes must not become available to readers.
        """
        ...

@runtime_checkable
class EmbeddingModel(Protocol):
    """Shared interface for generating embedding vectors.

    Implementations must produce vectors compatible with
    their declared model configuration.

    Document embedding results must preserve input order.
    Inference failures must be reported explicitly.
    """

    @property
    def config(self) -> EmbeddingConfig:
        """Return the model's embedding configuration."""
        ...

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a query."""
        ...

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate document embeddings in input order.

        Return one vector per input text.
        Return an empty list for an empty input batch.
        """
        ...

@runtime_checkable
class SourceTextResolver(Protocol):

    def get_pdf_block_text(
        self,
        document_id: str,
        document_version: str,
        page_index: int,
        block_id: str,
    ) -> str:
        ...

    def get_benchmark_unit_text(
        self,
        document_id: str,
        document_version: str,
        source_unit_id: str,
    ) -> str:
        ...