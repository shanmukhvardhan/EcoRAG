"""In-memory document index for EcoRAG.

Implements the shared DocumentIndex and DocumentIndexWriter
contracts with staged construction and validated publication.
"""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    EmbeddingConfig,
    IndexManifest,
)

from ecorag.core.validation import (
    ManifestValidationError,
    validate_document_index,
    validate_embedding_compatibility,
)

from ecorag.core.serialization import (
    save_index_json,
    load_index_json,
)


@dataclass
class _IndexState:
    """Internal storage for index records."""

    documents: dict[str, Document] = field(
        default_factory=dict
    )

    nodes: dict[str, Node] = field(
        default_factory=dict
    )

    passages: dict[str, Passage] = field(
        default_factory=dict
    )

    embeddings: dict[str, list[float]] = field(
        default_factory=dict
    )

    configs: dict[str, EmbeddingConfig] = field(
        default_factory=dict
    )

    manifests: dict[str, IndexManifest] = field(
        default_factory=dict
    )


class InMemoryDocumentIndex:
    """Combined in-memory reader and writer implementation.

    Reader methods expose committed records only.
    Writer methods operate on staged records.

    A failed commit leaves the committed state unchanged.
    Returned objects are detached from internal storage.

    This implementation supports one active document revision
    per logical document ID.
    """

    def __init__(self):
        self._committed = _IndexState()
        self._staged = _IndexState()

    # ==============================================
    # Internal helpers
    # ==============================================

    @staticmethod
    def _check_duplicate(
        record_id: str,
        staged: dict,
        committed: dict,
        record_type: str,
    ) -> None:
        if (
            record_id in staged
            or record_id in committed
        ):
            raise ValueError(
                f"Duplicate {record_type}: {record_id}."
            )

    def _require_staged_document(
        self,
        document_id: str,
    ) -> Document:
        if document_id not in self._staged.documents:
            raise KeyError(
                f"Unknown staged document: {document_id}."
            )

        return self._staged.documents[document_id]

    def _require_staged_node(
        self,
        node_id: str,
    ) -> Node:
        if node_id not in self._staged.nodes:
            raise KeyError(
                f"Unknown staged node: {node_id}."
            )

        return self._staged.nodes[node_id]

    @staticmethod
    def _document_data(
        state: _IndexState,
        document_id: str,
    ) -> dict:
        document = state.documents[document_id]

        nodes = {
            node_id: node
            for node_id, node in state.nodes.items()
            if node.document_id == document_id
        }

        passages = {
            passage_id: passage
            for passage_id, passage
            in state.passages.items()
            if passage.document_id == document_id
        }

        embeddings = {
            node_id: state.embeddings[node_id]
            for node_id in nodes
            if node_id in state.embeddings
        }

        manifest = state.manifests[document_id]

        return {
            "document": document,
            "nodes": nodes,
            "passages": passages,
            "embeddings": embeddings,
            "manifest": manifest,
        }

    # ==============================================
    # DocumentIndex read interface
    # ==============================================

    def get_document(
        self,
        document_id: str,
    ) -> Document:
        return deepcopy(
            self._committed.documents[document_id]
        )

    def get_root(
        self,
        document_id: str,
    ) -> Node:
        document = self._committed.documents[
            document_id
        ]

        return self.get_node(document.root_id)

    def get_node(
        self,
        node_id: str,
    ) -> Node:
        return deepcopy(
            self._committed.nodes[node_id]
        )

    def get_children(
        self,
        node_id: str,
    ) -> list[Node]:
        node = self._committed.nodes[node_id]

        children = [
            self._committed.nodes[child_id]
            for child_id in node.children_ids
        ]

        children.sort(
            key=lambda child: child.order_index
        )

        return deepcopy(children)

    def get_embedding(
        self,
        node_id: str,
    ) -> list[float]:
        return deepcopy(
            self._committed.embeddings[node_id]
        )

    def get_passage(
        self,
        passage_id: str,
    ) -> Passage:
        return deepcopy(
            self._committed.passages[passage_id]
        )

    def get_passages_for_node(
        self,
        node_id: str,
    ) -> list[Passage]:
        if node_id not in self._committed.nodes:
            raise KeyError(node_id)

        passages = [
            passage
            for passage
            in self._committed.passages.values()
            if passage.node_id == node_id
        ]

        passages.sort(
            key=lambda passage: passage.order_index
        )

        return deepcopy(passages)

    def iter_nodes(
        self,
        document_id: str,
    ) -> Iterable[Node]:
        root = self.get_root(document_id)

        stack = [root]

        while stack:
            node = stack.pop()

            children = self.get_children(
                node.node_id
            )

            stack.extend(reversed(children))

            yield node

    def get_embedding_config(
        self,
        document_id: str,
    ) -> EmbeddingConfig:
        return deepcopy(
            self._committed
            .manifests[document_id]
            .embedding_config
        )

    def get_manifest(
        self,
        document_id: str,
    ) -> IndexManifest:
        return deepcopy(
            self._committed.manifests[document_id]
        )

    # ==============================================
    # DocumentIndexWriter write interface
    # ==============================================

    def add_document(
        self,
        document: Document,
    ) -> None:
        self._check_duplicate(
            document.document_id,
            self._staged.documents,
            self._committed.documents,
            "document",
        )

        self._staged.documents[
            document.document_id
        ] = deepcopy(document)

    def add_node(
        self,
        node: Node,
    ) -> None:
        self._require_staged_document(
            node.document_id
        )

        self._check_duplicate(
            node.node_id,
            self._staged.nodes,
            self._committed.nodes,
            "node",
        )

        self._staged.nodes[
            node.node_id
        ] = deepcopy(node)

    def add_passage(
        self,
        passage: Passage,
    ) -> None:
        self._require_staged_document(
            passage.document_id
        )

        self._check_duplicate(
            passage.passage_id,
            self._staged.passages,
            self._committed.passages,
            "passage",
        )

        self._staged.passages[
            passage.passage_id
        ] = deepcopy(passage)

    def add_embedding(
        self,
        node_id: str,
        embedding: list[float],
    ) -> None:
        self._require_staged_node(node_id)

        self._check_duplicate(
            node_id,
            self._staged.embeddings,
            self._committed.embeddings,
            "embedding",
        )

        self._staged.embeddings[
            node_id
        ] = deepcopy(embedding)

    def set_embedding_config(
        self,
        document_id: str,
        config: EmbeddingConfig,
    ) -> None:
        self._require_staged_document(document_id)

        manifest = self._staged.manifests.get(
            document_id
        )

        if manifest is not None:
            validate_embedding_compatibility(
                manifest.embedding_config,
                config,
            )

        self._staged.configs[
            document_id
        ] = deepcopy(config)

    def set_manifest(
        self,
        manifest: IndexManifest,
    ) -> None:
        self._require_staged_document(
            manifest.document_id
        )

        config = self._staged.configs.get(
            manifest.document_id
        )

        if config is not None:
            validate_embedding_compatibility(
                config,
                manifest.embedding_config,
            )

        self._staged.manifests[
            manifest.document_id
        ] = deepcopy(manifest)

    def validate(
        self,
        document_id: str,
    ) -> None:
        self._require_staged_document(document_id)

        if document_id not in self._staged.manifests:
            raise ManifestValidationError(
                f"Missing manifest for {document_id}."
            )

        data = self._document_data(
            self._staged,
            document_id,
        )

        manifest = data["manifest"]

        config = self._staged.configs.get(
            document_id
        )

        if config is not None:
            validate_embedding_compatibility(
                config,
                manifest.embedding_config,
            )

        validate_document_index(**data)

    def commit(self) -> None:
        """Validate all staged documents before publication."""

        if not self._staged.documents:
            return

        # Validate every staged document before
        # modifying the committed state.

        for document_id in self._staged.documents:
            self.validate(document_id)

        # Construct a separate candidate state.

        candidate = deepcopy(self._committed)

        candidate.documents.update(
            deepcopy(self._staged.documents)
        )

        candidate.nodes.update(
            deepcopy(self._staged.nodes)
        )

        candidate.passages.update(
            deepcopy(self._staged.passages)
        )

        candidate.embeddings.update(
            deepcopy(self._staged.embeddings)
        )

        candidate.manifests.update(
            deepcopy(self._staged.manifests)
        )

        # Manifest is the canonical configuration
        # source. Separate staged configs are discarded.

        # Publish the candidate only after success.

        empty_stage = _IndexState()

        self._committed = candidate
        self._staged = empty_stage

    # ==============================================
    # Additional construction helpers
    # ==============================================

    def rollback(self) -> None:
        """Discard all uncommitted changes."""

        self._staged = _IndexState()

    def list_document_ids(self) -> list[str]:
        """Return committed document identifiers."""

        return sorted(
            self._committed.documents
        )

    def export_document(
        self,
        document_id: str,
    ) -> dict:
        """Return a detached complete document index."""

        return deepcopy(
            self._document_data(
                self._committed,
                document_id,
            )
        )

    # ==============================================
    # JSON persistence integration
    # ==============================================

    def save_json(
        self,
        document_id: str,
        path: str | Path,
    ) -> None:
        data = self.export_document(
            document_id
        )

        save_index_json(
            path,
            **data,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
    ) -> "InMemoryDocumentIndex":
        """Load a validated JSON index."""

        data = load_index_json(path)

        index = cls()

        index.add_document(
            data["document"]
        )

        for node in data["nodes"].values():
            index.add_node(node)

        for passage in data["passages"].values():
            index.add_passage(passage)

        for node_id, embedding in (
            data["embeddings"].items()
        ):
            index.add_embedding(
                node_id,
                embedding,
            )

        index.set_manifest(
            data["manifest"]
        )

        index.commit()

        return index
