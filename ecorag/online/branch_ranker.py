
"""Rank unexplored hierarchy branches for focused requirements."""

from collections.abc import Sequence

from ecorag.core.interfaces import DocumentIndex

from ecorag.online.similarity import cosine_similarity

from ecorag.online.expansion_types import RankedBranch


class BranchRanker:

    def __init__(
        self,
        index: DocumentIndex,
    ) -> None:

        self.index = index

    def rank(
        self,
        document_id: str,
        focused_embedding: Sequence[float],
        candidate_ids: Sequence[str],
        max_evaluations: int,
    ) -> tuple[list[RankedBranch], int]:

        if (
            type(max_evaluations) is not int
            or max_evaluations < 0
        ):
            raise ValueError(
                "max_evaluations cannot be negative."
            )

        ranked = []

        seen = set()

        evaluations = 0

        for node_id in candidate_ids:

            if node_id in seen:
                continue

            if evaluations >= max_evaluations:
                break

            seen.add(node_id)

            node = self.index.get_node(node_id)

            if node.document_id != document_id:

                raise ValueError(
                    "Candidate belongs to another document."
                )

            embedding = self.index.get_embedding(
                node_id
            )

            score = cosine_similarity(
                focused_embedding,
                embedding,
            )

            evaluations += 1

            ranked.append(
                RankedBranch(
                    node_id=node_id,
                    score=score,
                )
            )

        ranked.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        return ranked, evaluations
