
"""Generate embeddings for enriched EcoRag hierarchy nodes."""

from dataclasses import dataclass
import math

from ecorag.core.schemas import Node
from ecorag.core.interfaces import EmbeddingModel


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
    """Build a versioned semantic representation for a node."""

    parts = [
        node.local_title,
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

            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Embedding model returned an incorrect "
                    "number of vectors."
                )

            embeddings.extend(vectors)

        result = {}

        for node, vector in zip(nodes, embeddings):

            if len(vector) != self.model.config.dimension:
                raise ValueError(
                    f"Invalid embedding dimension for {node.node_id}."
                )

            if not all(
                math.isfinite(float(value))
                for value in vector
            ):
                raise ValueError(
                    f"Non-finite embedding for {node.node_id}."
                )

            if self.model.config.normalized:

                norm = math.sqrt(
                    sum(float(value) ** 2 for value in vector)
                )

                if not math.isclose(
                    norm,
                    1.0,
                    rel_tol=1e-4,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        f"Embedding for {node.node_id} "
                        "is not normalized."
                    )

            result[node.node_id] = [
                float(value)
                for value in vector
            ]

        return EmbeddingBuildResult(
            embeddings=result,
            model_config=self.model.config,
        )


def build_node_embeddings(
    nodes,
    model: EmbeddingModel,
    batch_size: int = 8,
) -> EmbeddingBuildResult:
    """Convenience function for node embedding generation."""

    return NodeEmbeddingBuilder(
        model,
        batch_size,
    ).build(nodes)
