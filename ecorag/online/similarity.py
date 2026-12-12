
"""Numerically stable cosine similarity for hierarchical retrieval."""

import math
from collections.abc import Sequence


def cosine_similarity(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Return cosine similarity in the interval [-1, 1]."""

    if len(first) != len(second):
        raise ValueError("Embedding dimensions do not match.")

    if len(first) == 0:
        raise ValueError("Embeddings cannot be empty.")

    if not all(math.isfinite(value) for value in first):
        raise ValueError("First embedding contains non-finite values.")

    if not all(math.isfinite(value) for value in second):
        raise ValueError("Second embedding contains non-finite values.")

    first_scale = max(abs(value) for value in first)
    second_scale = max(abs(value) for value in second)

    if first_scale == 0 or second_scale == 0:
        return 0.0

    first_scaled = [
        value / first_scale for value in first
    ]

    second_scaled = [
        value / second_scale for value in second
    ]

    dot_product = math.fsum(
        a * b
        for a, b in zip(first_scaled, second_scaled)
    )

    first_norm = math.sqrt(
        math.fsum(value * value for value in first_scaled)
    )

    second_norm = math.sqrt(
        math.fsum(value * value for value in second_scaled)
    )

    similarity = dot_product / (first_norm * second_norm)

    return max(-1.0, min(1.0, similarity))
