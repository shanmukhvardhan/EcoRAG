
"""Select original evidence for final answer generation."""

import json

from collections.abc import Sequence

from ecorag.online.coverage_types import (
    CoverageResult,
    SupportStatus,
)

from ecorag.online.retrieval_types import RetrievedPassage

from ecorag.online.context_types import (
    ContextConfig,
    ContextResult,
)


def serialize_evidence(
    passages: Sequence[RetrievedPassage],
) -> str:

    records = [
        {
            "passage_id": item.passage.passage_id,
            "section_path": item.passage.section_path,
            "original_text": item.passage.original_text,
        }
        for item in passages
    ]

    return json.dumps(
        records,
        ensure_ascii=False,
        separators=(",", ":"),
    )


class ContextBuilder:

    def __init__(
        self,
        config: ContextConfig | None = None,
    ) -> None:

        self.config = config or ContextConfig()

    
    def build(
        self,
        passages: Sequence[RetrievedPassage],
        coverage: CoverageResult,
    ) -> ContextResult:

        passages = list(passages)

        by_id = {}
        document_ids = set()

        for item in passages:

            passage = item.passage

            if item.node_id != passage.node_id:
                raise ValueError(
                    "Invalid passage ownership."
                )

            if passage.passage_id in by_id:
                raise ValueError(
                    "Duplicate context passage ID."
                )

            by_id[passage.passage_id] = item

            document_ids.add(
                passage.document_id
            )

        if len(document_ids) > 1:
            raise ValueError(
                "Context must belong to one document."
            )

        if set(by_id) != set(
            coverage.evidence_passage_ids
        ):
            raise ValueError(
                "Coverage does not match available evidence."
            )

        selected = []
        selected_ids = set()

        def fits(candidate):

            return (
                len(candidate)
                <= self.config.max_passages
                and len(
                    serialize_evidence(candidate)
                )
                <= self.config.max_context_chars
            )

        def try_add(passage_id: str) -> bool:

            if passage_id in selected_ids:
                return True

            item = by_id[passage_id]

            candidate = selected + [item]

            if not fits(candidate):
                return False

            selected.append(item)
            selected_ids.add(passage_id)

            return True

        supported = [
            assessment
            for assessment in coverage.assessments
            if assessment.status
            == SupportStatus.SUPPORTED
        ]

        unresolved = [
            assessment
            for assessment in coverage.assessments
            if assessment.status
            != SupportStatus.SUPPORTED
        ]

        def preserve_one(assessment):

            identifiers = (
                assessment.supporting_passage_ids
            )

            # Shared evidence can represent more than
            # one requirement without extra capacity.
            if any(
                identifier in selected_ids
                for identifier in identifiers
            ):
                return

            for passage_id in identifiers:

                if try_add(passage_id):
                    break

        # Stage 1: give supported requirements
        # an opportunity to retain evidence.
        for assessment in supported:

            preserve_one(assessment)

        # Stage 2: preserve partial evidence
        # for unresolved requirements.
        for assessment in unresolved:

            preserve_one(assessment)

        # Stage 3: retain complete joint evidence
        # groups wherever the remaining budget permits.
        for assessment in supported:

            missing_ids = [
                passage_id
                for passage_id
                in assessment.supporting_passage_ids
                if passage_id not in selected_ids
            ]

            group = [
                by_id[passage_id]
                for passage_id in missing_ids
            ]

            if fits(selected + group):

                for passage_id in missing_ids:

                    try_add(passage_id)

        # Stage 4: add remaining associated evidence
        # in round-robin order across requirements.
        assessments = supported + unresolved

        maximum_group_length = max(
            (
                len(item.supporting_passage_ids)
                for item in assessments
            ),
            default=0,
        )

        for position in range(maximum_group_length):

            for assessment in assessments:

                identifiers = (
                    assessment.supporting_passage_ids
                )

                if position < len(identifiers):

                    try_add(
                        identifiers[position]
                    )

        # Stage 5: fill spare capacity using
        # stable retrieval order.
        for item in passages:

            try_add(
                item.passage.passage_id
            )

        omitted = tuple(
            item.passage.passage_id
            for item in passages
            if item.passage.passage_id
            not in selected_ids
        )

        evidence_text = serialize_evidence(
            selected
        )

        return ContextResult(
            passages=selected,
            selected_passage_ids=tuple(
                item.passage.passage_id
                for item in selected
            ),
            omitted_passage_ids=omitted,
            context_chars=len(evidence_text),
            evidence_text=evidence_text,
        )


        def try_add(passage_id: str) -> bool:

            if passage_id in selected_ids:
                return True

            if len(selected) >= self.config.max_passages:
                return False

            item = by_id[passage_id]

            candidate = selected + [item]

            serialized = serialize_evidence(candidate)

            if (
                len(serialized)
                > self.config.max_context_chars
            ):
                return False

            selected.append(item)

            selected_ids.add(passage_id)

            return True

        # Preserve complete evidence groups associated
        # with supported requirements wherever possible.
        for assessment in coverage.assessments:

            if assessment.status != SupportStatus.SUPPORTED:
                continue

            missing_ids = [
                passage_id
                for passage_id in (
                    assessment.supporting_passage_ids
                )
                if passage_id not in selected_ids
            ]

            group = [
                by_id[passage_id]
                for passage_id in missing_ids
            ]

            candidate = selected + group

            if (
                len(candidate) <= self.config.max_passages
                and len(serialize_evidence(candidate))
                <= self.config.max_context_chars
            ):
                for passage_id in missing_ids:
                    try_add(passage_id)

        # Preserve relevant partial or ambiguous evidence.
        for assessment in coverage.assessments:

            if assessment.status == SupportStatus.SUPPORTED:
                continue

            for passage_id in (
                assessment.supporting_passage_ids
            ):
                try_add(passage_id)

        # Fill remaining capacity in stable retrieval order.
        # Do not directly compare scores from different
        # requirement-focused queries.
        for item in passages:

            try_add(item.passage.passage_id)

        omitted = tuple(
            item.passage.passage_id
            for item in passages
            if item.passage.passage_id not in selected_ids
        )

        evidence_text = serialize_evidence(selected)

        return ContextResult(
            passages=selected,
            selected_passage_ids=tuple(
                item.passage.passage_id
                for item in selected
            ),
            omitted_passage_ids=omitted,
            context_chars=len(evidence_text),
            evidence_text=evidence_text,
        )
