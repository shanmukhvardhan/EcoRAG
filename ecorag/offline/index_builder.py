
"""Validated transactional index construction for EcoRag."""

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    IndexManifest,
    EmbeddingConfig,
)

from ecorag.core.interfaces import SourceTextResolver

from ecorag.core.validation import (
    SUPPORTED_SCHEMA_VERSION,
    validate_document_index,
    validate_index_provenance,
    validate_embedding_compatibility,
)

from ecorag.offline.embedding_builder import (
    EmbeddingBuildResult,
)

from ecorag.storage.in_memory import (
    InMemoryDocumentIndex,
)


@dataclass(frozen=True)
class IndexBuildResult:
    """Result of successful transactional index construction."""

    index: InMemoryDocumentIndex
    document_id: str
    manifest: IndexManifest

    node_count: int
    passage_count: int
    embedding_count: int

    @property
    def root(self) -> Node:
        return self.index.get_root(self.document_id)


class IndexBuilder:
    """Construct, validate and publish a complete document index."""

    def build(
        self,
        document: Document,
        nodes: Sequence[Node],
        passages: Sequence[Passage],
        embedding_result: EmbeddingBuildResult,
        embedding_model,
        resolver: SourceTextResolver,
    ) -> IndexBuildResult:
        """Build and transactionally publish a document index.

        Both shared index validation and exact source-provenance
        validation must succeed before the index is committed.
        """

        if not isinstance(document, Document):
            raise TypeError("document must be a Document.")

        if not isinstance(nodes, (list, tuple)) or not nodes:
            raise ValueError("Index requires at least one node.")

        if not isinstance(passages, (list, tuple)) or not passages:
            raise ValueError("Index requires evidence passages.")

        if not isinstance(embedding_result, EmbeddingBuildResult):
            raise TypeError(
                "embedding_result must be an EmbeddingBuildResult."
            )

        if embedding_model is None:
            raise ValueError("An embedding model is required.")

        if resolver is None:
            raise ValueError("A source-text resolver is required.")

        config: EmbeddingConfig = embedding_model.config

        # --------------------------------------------------
        # 1. Verify embedding configuration compatibility
        # --------------------------------------------------

        validate_embedding_compatibility(
            embedding_result.model_config,
            config,
        )

        # --------------------------------------------------
        # 2. Construct unique node mapping
        # --------------------------------------------------

        node_map: dict[str, Node] = {}

        for node in nodes:

            if not isinstance(node, Node):
                raise TypeError("Every hierarchy entry must be a Node.")

            if node.node_id in node_map:
                raise ValueError(
                    f"Duplicate node ID: {node.node_id}."
                )

            if node.document_id != document.document_id:
                raise ValueError(
                    f"Node {node.node_id} belongs to another document."
                )

            node_map[node.node_id] = node

        # --------------------------------------------------
        # 3. Construct unique passage mapping
        # --------------------------------------------------

        passage_map: dict[str, Passage] = {}

        for passage in passages:

            if not isinstance(passage, Passage):
                raise TypeError(
                    "Every evidence entry must be a Passage."
                )

            if passage.passage_id in passage_map:
                raise ValueError(
                    f"Duplicate passage ID: {passage.passage_id}."
                )

            if passage.document_id != document.document_id:
                raise ValueError(
                    f"Passage {passage.passage_id} "
                    "belongs to another document."
                )

            passage_map[passage.passage_id] = passage

        # --------------------------------------------------
        # 4. Verify embedding coverage
        # --------------------------------------------------

        embeddings = {
            node_id: list(vector)
            for node_id, vector
            in embedding_result.embeddings.items()
        }

        if set(embeddings) != set(node_map):
            missing = set(node_map) - set(embeddings)
            unexpected = set(embeddings) - set(node_map)

            raise ValueError(
                "Embedding coverage mismatch. "
                f"Missing: {missing}; unexpected: {unexpected}."
            )

        # --------------------------------------------------
        # 5. Verify finalized leaf evidence ownership
        # --------------------------------------------------

        passage_owners = {
            passage.node_id
            for passage in passage_map.values()
        }

        for node in node_map.values():

            if node.is_leaf and node.node_id not in passage_owners:
                raise ValueError(
                    f"Finalized leaf has no evidence: {node.node_id}."
                )

        for passage in passage_map.values():

            owner = node_map.get(passage.node_id)

            if owner is None:
                raise ValueError(
                    f"Missing passage owner: {passage.node_id}."
                )

            if not owner.is_leaf:
                raise ValueError(
                    f"Passage {passage.passage_id} "
                    "belongs to an internal node."
                )

            # EcoRag passage section-path convention.
            if passage.section_path != owner.title_path[:-1]:
                raise ValueError(
                    f"Invalid section path for passage "
                    f"{passage.passage_id}."
                )

        # --------------------------------------------------
        # 6. Construct index manifest
        # --------------------------------------------------

        manifest = IndexManifest(
            schema_version=SUPPORTED_SCHEMA_VERSION,
            document_id=document.document_id,
            document_version=document.version,
            embedding_config=config,
        )

        # --------------------------------------------------
        # 7. Validate complete candidate before publication
        # --------------------------------------------------

        validate_document_index(
            document=document,
            nodes=node_map,
            passages=passage_map,
            embeddings=embeddings,
            manifest=manifest,
        )

        validate_index_provenance(
            document=document,
            passages=passage_map,
            resolver=resolver,
        )

        # --------------------------------------------------
        # 8. Stage records in a fresh transactional index
        # --------------------------------------------------

        index = InMemoryDocumentIndex()

        try:

            index.add_document(document)

            for node in nodes:
                index.add_node(node)

            for passage in passages:
                index.add_passage(passage)

            for node_id, vector in embeddings.items():
                index.add_embedding(
                    node_id,
                    vector,
                )

            index.set_embedding_config(
                document.document_id,
                config,
            )

            index.set_manifest(manifest)

            # Validate staged records.
            index.validate(document.document_id)

            # Publish only after successful validation.
            index.commit()

        except Exception:
            index.rollback()
            raise

        # --------------------------------------------------
        # 9. Return completed index
        # --------------------------------------------------

        return IndexBuildResult(
            index=index,
            document_id=document.document_id,
            manifest=manifest,
            node_count=len(node_map),
            passage_count=len(passage_map),
            embedding_count=len(embeddings),
        )


def build_document_index(
    document: Document,
    nodes: Sequence[Node],
    passages: Sequence[Passage],
    embedding_result: EmbeddingBuildResult,
    embedding_model,
    resolver: SourceTextResolver,
) -> IndexBuildResult:
    """Convenience function for document index construction."""

    return IndexBuilder().build(
        document=document,
        nodes=nodes,
        passages=passages,
        embedding_result=embedding_result,
        embedding_model=embedding_model,
        resolver=resolver,
    )
