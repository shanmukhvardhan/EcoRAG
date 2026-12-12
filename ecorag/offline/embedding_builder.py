
"""Generate embeddings for enriched EcoRag hierarchy nodes.

Representation v2 includes the complete hierarchical title path,
knowledge points and semantic summary.
"""

from dataclasses import dataclass
import math

from ecorag.core.schemas import Node
from ecorag.core.interfaces import EmbeddingModel


NODE_REPRESENTATION_VERSION = (
    "ecorag-node-semantic-v2-title-path"
)


@dataclass(frozen=True)
class EmbeddingBuildResult:
    """Node embedding generation result."""

    embeddings: dict[str, list[float]]
    model_config: object

    @property
    def count(self) -> int:
        return len(self.embeddings)


def node_semantic_representation(
    node: Node,
) -> str:
    """Build a semantic representation using the full title path."""

    if not isinstance(node, Node):
        raise TypeError("Expected a Node object.")

    title_path = [
        title.strip()
        for title in node.title_path
        if isinstance(title, str) and title.strip()
    ]

    if not title_path:
        raise ValueError(
            f"Node {node.node_id} has no valid title path."
        )

    parts = [
        "Title path: " + " > ".join(title_path)
    ]

    if node.key_points:
        parts.append(
            "Key points: "
            + "; ".join(node.key_points)
        )

    if node.summary.strip():
        parts.append(
            "Summary: " + node.summary
        )

    return "\n".join(parts).strip()


class NodeEmbeddingBuilder:
    """Generate embeddings for document hierarchy nodes."""

    def __init__(
        self,
        model: EmbeddingModel,
        batch_size: int = 8,
    ):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        self.model = model
        self.batch_size = batch_size

        if (
            self.model.config.representation_version
            != NODE_REPRESENTATION_VERSION
        ):
            raise ValueError(
                "Embedding configuration representation_version "
                f"must be {NODE_REPRESENTATION_VERSION!r}; "
                f"received "
                f"{self.model.config.representation_version!r}. "
                "Update the model configuration before building."
            )

    def build(
        self,
        nodes: list[Node] | tuple[Node, ...],
    ) -> EmbeddingBuildResult:

        if not nodes:
            raise ValueError(
                "Cannot embed an empty node collection."
            )

        node_ids = [
            node.node_id
            for node in nodes
        ]

        if len(node_ids) != len(set(node_ids)):
            raise ValueError(
                "Duplicate node identifiers."
            )

        texts = [
            node_semantic_representation(node)
            for node in nodes
        ]

        if not all(text.strip() for text in texts):
            raise ValueError(
                "Every node needs a semantic representation."
            )

        embeddings = []

        for start in range(
            0,
            len(texts),
            self.batch_size,
        ):

            batch = texts[
                start:start + self.batch_size
            ]

            vectors = self.model.embed_documents(batch)

            if not isinstance(vectors, list):
                raise TypeError(
                    "Embedding model must return a list of vectors."
                )

            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Embedding model returned an incorrect "
                    "number of vectors."
                )

            embeddings.extend(vectors)

        result = {}

        for node, vector in zip(nodes, embeddings):

            if not isinstance(vector, (list, tuple)):
                raise TypeError(
                    f"Invalid embedding vector for {node.node_id}."
                )

            if len(vector) != self.model.config.dimension:
                raise ValueError(
                    f"Invalid embedding dimension for {node.node_id}."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                for value in vector
            ):
                raise ValueError(
                    f"Invalid or non-finite embedding "
                    f"for {node.node_id}."
                )

            values = [
                float(value)
                for value in vector
            ]

            if self.model.config.normalized:

                norm = math.sqrt(
                    sum(value ** 2 for value in values)
                )

                if not math.isclose(
                    norm,
                    1.0,
                    rel_tol=0.0,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        f"Embedding for {node.node_id} "
                        "is not normalized."
                    )

            result[node.node_id] = values

        return EmbeddingBuildResult(
            embeddings=result,
            model_config=self.model.config,
        )


def build_node_embeddings(
    nodes,
    model: EmbeddingModel,
    batch_size: int = 8,
) -> EmbeddingBuildResult:
    """Convenience function for embedding generation."""

    return NodeEmbeddingBuilder(
        model,
        batch_size,
    ).build(nodes)
