
"""Adaptive sibling selection.

Reference threshold logic adapted from HiSem-RAG:
https://github.com/CharmingDaiDai/HiSem-RAG

Reference revision:
d25bbed5b64a380213bef3479d2c2f75fb7e494a

Upstream license: CC BY-NC-SA 4.0.

The bounded policy introduces explicit EcoRAG safeguards.
"""

import math

from dataclasses import dataclass
from enum import Enum
from statistics import fmean, pstdev
from collections.abc import Sequence


class ThresholdPolicy(str, Enum):
    HISEM_REFERENCE = "hisem_reference"
    ECORAG_BOUNDED = "ecorag_bounded"


@dataclass(frozen=True)
class ThresholdConfig:
    beta: float = 0.9
    gamma: float = 0.8
    theta_min: float = 0.3

    k_min: int = 1
    k_max: int = 7

    epsilon: float = 1e-12

    policy: ThresholdPolicy = (
        ThresholdPolicy.HISEM_REFERENCE
    )

    def __post_init__(self) -> None:

        if not isinstance(self.policy, ThresholdPolicy):
            raise ValueError("Invalid threshold policy.")

        for value in (
            self.beta,
            self.gamma,
            self.theta_min,
            self.epsilon,
        ):
            if not math.isfinite(value):
                raise ValueError(
                    "Threshold parameters must be finite."
                )

        if not 0 <= self.beta <= 1:
            raise ValueError("beta must be between 0 and 1.")

        if self.gamma < 0:
            raise ValueError("gamma cannot be negative.")

        if not -1 <= self.theta_min <= 1:
            raise ValueError("Invalid minimum threshold.")

        if type(self.k_min) is not int:
            raise ValueError("k_min must be an integer.")

        if type(self.k_max) is not int:
            raise ValueError("k_max must be an integer.")

        if not 1 <= self.k_min <= self.k_max:
            raise ValueError("Invalid candidate limits.")

        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")


@dataclass(frozen=True)
class CandidateSelection:
    threshold: float
    selected_indices: tuple[int, ...]
    pruned_indices: tuple[int, ...]


def calculate_adaptive_threshold(
    scores: Sequence[float],
    config: ThresholdConfig | None = None,
) -> float:

    config = config or ThresholdConfig()

    if not scores:
        return 0.0

    if any(
        not math.isfinite(score)
        or score < -1.0
        or score > 1.0
        for score in scores
    ):
        raise ValueError("Invalid cosine similarity scores.")

    ordered = sorted(scores, reverse=True)

    maximum = ordered[0]
    mean = fmean(scores)
    standard_deviation = pstdev(scores)

    if config.policy == ThresholdPolicy.HISEM_REFERENCE:

        coefficient = (
            standard_deviation / mean
            if mean != 0
            else 0.0
        )

    else:

        coefficient = (
            standard_deviation
            / max(abs(mean), config.epsilon)
        )

    raw_threshold = (
        config.beta * maximum
        - (1 - config.gamma * coefficient)
        * (maximum - mean)
    )

    threshold = max(
        raw_threshold,
        config.theta_min,
    )

    selected_count = sum(
        score >= threshold for score in scores
    )

    if selected_count < config.k_min:

        if config.policy == ThresholdPolicy.HISEM_REFERENCE:

            if len(ordered) >= config.k_min:
                threshold = ordered[config.k_min - 1]
            else:
                threshold = ordered[0]

        else:

            effective_min = min(
                config.k_min,
                len(ordered),
            )

            threshold = ordered[effective_min - 1]

    selected_count = sum(
        score >= threshold for score in scores
    )

    if selected_count > config.k_max:

        threshold = ordered[config.k_max - 1]

    return float(threshold)


def select_candidates(
    scores: Sequence[float],
    config: ThresholdConfig | None = None,
) -> CandidateSelection:

    config = config or ThresholdConfig()

    threshold = calculate_adaptive_threshold(
        scores,
        config,
    )

    selected = [
        index
        for index, score in enumerate(scores)
        if score >= threshold
    ]

    # Stable ranking: equal scores retain sibling order.
    selected.sort(
        key=lambda index: scores[index],
        reverse=True,
    )

    if config.policy == ThresholdPolicy.ECORAG_BOUNDED:

        selected = selected[:config.k_max]

    selected_set = set(selected)

    pruned = [
        index
        for index in range(len(scores))
        if index not in selected_set
    ]

    return CandidateSelection(
        threshold=threshold,
        selected_indices=tuple(selected),
        pruned_indices=tuple(pruned),
    )
