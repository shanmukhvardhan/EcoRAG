
"""Order-preserving semantic segmentation for Case C documents."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SemanticSegment:
    """Contiguous block range with an exclusive end index."""

    start_index: int
    end_index: int
    boundary_similarity: float | None

    @property
    def block_count(self) -> int:
        return self.end_index - self.start_index


def cosine_similarity(first, second) -> float:
    """Calculate cosine similarity between valid vectors."""

    if not first or not second:
        raise ValueError("Embedding vectors cannot be empty.")

    if len(first) != len(second):
        raise ValueError("Embedding dimensions must match.")

    if not all(
        math.isfinite(value)
        for value in list(first) + list(second)
    ):
        raise ValueError("Embeddings must contain finite values.")

    first_norm = math.sqrt(
        sum(value * value for value in first)
    )

    second_norm = math.sqrt(
        sum(value * value for value in second)
    )

    if first_norm == 0 or second_norm == 0:
        raise ValueError("Zero-norm embeddings are invalid.")

    dot_product = sum(
        a * b for a, b in zip(first, second)
    )

    similarity = dot_product / (
        first_norm * second_norm
    )

    return max(-1.0, min(1.0, similarity))


class SemanticSegmenter:
    """Group consecutive blocks into semantic sections."""

    def __init__(
        self,
        similarity_threshold: float = 0.55,
        min_blocks: int = 2,
        max_blocks: int = 12,
        short_block_chars: int = 80,
    ):
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(
                similarity_threshold, (int, float)
            )
            or not -1 <= similarity_threshold <= 1
        ):
            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

        for name, value in (
            ("min_blocks", min_blocks),
            ("max_blocks", max_blocks),
            ("short_block_chars", short_block_chars),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if min_blocks > max_blocks:
            raise ValueError(
                "min_blocks cannot exceed max_blocks."
            )

        self.similarity_threshold = similarity_threshold
        self.min_blocks = min_blocks
        self.max_blocks = max_blocks
        self.short_block_chars = short_block_chars

    def segment(
        self,
        texts: list[str],
        embeddings: list[list[float]],
    ) -> tuple[SemanticSegment, ...]:
        """Segment blocks without changing their reading order."""

        if len(texts) != len(embeddings):
            raise ValueError(
                "Every block must have one embedding."
            )

        if not texts:
            return ()

        dimension = len(embeddings[0])

        for text, embedding in zip(texts, embeddings):

            if not isinstance(text, str):
                raise ValueError("Block text must be a string.")

            if len(embedding) != dimension:
                raise ValueError(
                    "Embedding dimensions must match."
                )

            # Validate each vector, including single-block input.
            cosine_similarity(embedding, embedding)

        segments = []

        start = 0
        start_similarity = None

        for index in range(1, len(texts)):

            similarity = cosine_similarity(
                embeddings[index - 1],
                embeddings[index],
            )

            current_size = index - start

            previous_short = (
                len(texts[index - 1].strip())
                < self.short_block_chars
            )

            current_short = (
                len(texts[index].strip())
                < self.short_block_chars
            )

            # Short fragments provide weak boundary evidence.
            reliable_boundary = (
                not previous_short
                and not current_short
            )

            semantic_boundary = (
                current_size >= self.min_blocks
                and reliable_boundary
                and similarity < self.similarity_threshold
            )

            size_boundary = (
                current_size >= self.max_blocks
            )

            if semantic_boundary or size_boundary:

                segments.append(
                    SemanticSegment(
                        start_index=start,
                        end_index=index,
                        boundary_similarity=start_similarity,
                    )
                )

                start = index
                start_similarity = similarity

        segments.append(
            SemanticSegment(
                start_index=start,
                end_index=len(texts),
                boundary_similarity=start_similarity,
            )
        )

        return tuple(segments)
