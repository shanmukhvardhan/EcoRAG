
"""Merge original evidence while preserving existing passages."""

from dataclasses import dataclass

from collections.abc import Sequence

from ecorag.online.retrieval_types import RetrievedPassage


@dataclass
class MergeResult:

    passages: list[RetrievedPassage]

    added_passage_ids: list[str]

    duplicate_count: int

    rejected_by_budget: int

    rejected_by_passage_budget: int

    context_chars: int


def evidence_char_count(
    passages: Sequence[RetrievedPassage],
) -> int:

    return sum(

        len(item.passage.original_text)

        for item in passages
    )


def merge_evidence(
    existing: Sequence[RetrievedPassage],
    candidates: Sequence[RetrievedPassage],
    max_new_passages: int,
    max_context_chars: int,
) -> MergeResult:

    if (
        type(max_new_passages) is not int
        or max_new_passages < 0
    ):

        raise ValueError(
            "max_new_passages cannot be negative."
        )

    if (
        type(max_context_chars) is not int
        or max_context_chars < 1
    ):

        raise ValueError(
            "max_context_chars must be positive."
        )

    merged = list(existing)

    known = {}

    document_ids = set()

    for item in (*existing, *candidates):

        if item.node_id != item.passage.node_id:

            raise ValueError(
                "Invalid evidence ownership."
            )

        document_ids.add(item.passage.document_id)

    if len(document_ids) > 1:

        raise ValueError(
            "Cannot merge evidence from different documents."
        )

    for item in existing:

        passage_id = item.passage.passage_id

        if passage_id in known:

            raise ValueError(
                "Existing evidence contains duplicate IDs."
            )

        known[passage_id] = item.passage

    total_chars = evidence_char_count(existing)

    added = []

    duplicate_count = 0

    rejected_by_budget = 0

    rejected_by_passage_budget = 0

    # Scores are comparable within a single focused search.
    # Cross-requirement reranking is deferred.
    for item in sorted(
        candidates,
        key=lambda candidate: candidate.score,
        reverse=True,
    ):

        passage = item.passage

        passage_id = passage.passage_id

        if passage_id in known:

            if known[passage_id] != passage:

                raise ValueError(
                    "Conflicting records for the same passage ID."
                )

            duplicate_count += 1

            continue

        if len(added) >= max_new_passages:

            rejected_by_passage_budget += 1

            continue

        additional_chars = len(
            passage.original_text
        )

        if (
            total_chars + additional_chars
            > max_context_chars
        ):

            rejected_by_budget += 1

            continue

        known[passage_id] = passage

        merged.append(item)

        added.append(passage_id)

        total_chars += additional_chars

    return MergeResult(

        passages=merged,

        added_passage_ids=added,

        duplicate_count=duplicate_count,

        rejected_by_budget=rejected_by_budget,

        rejected_by_passage_budget=(
            rejected_by_passage_budget
        ),

        context_chars=total_chars,
    )
