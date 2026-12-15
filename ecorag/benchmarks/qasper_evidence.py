"""Evaluation-only mapping of QASPER gold evidence."""

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceMatch:
    evidence_text: str
    status: str
    source_unit_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]


def normalize_text(text):
    return " ".join(text.split())


class QasperEvidenceMapper:

    def __init__(self, source_units, passages):
        self.units = tuple(source_units)

        self.passages_by_unit = defaultdict(list)

        for passage in passages:
            for span in passage.source_spans:
                unit_id = span.source_unit_id

                if passage.passage_id not in (
                    self.passages_by_unit[unit_id]
                ):
                    self.passages_by_unit[unit_id].append(
                        passage.passage_id
                    )

    def map_evidence(self, evidence_text):
        is_float = evidence_text.startswith(
            "FLOAT SELECTED"
        )

        target = evidence_text

        if is_float:
            target = target.removeprefix(
                "FLOAT SELECTED"
            ).lstrip(" :")

        candidates = [
            unit
            for unit in self.units
            if (
                unit.kind == "caption"
                if is_float
                else unit.kind != "caption"
            )
            and unit.original_text.strip()
        ]

        if not target.strip():
            return EvidenceMatch(
                evidence_text,
                "unmatched",
                (),
                (),
            )

        matches = [
            unit
            for unit in candidates
            if unit.original_text == target
        ]

        status = "exact_match"

        if not matches:
            normalized = normalize_text(target)

            matches = [
                unit
                for unit in candidates
                if normalize_text(
                    unit.original_text
                ) == normalized
            ]

            status = "normalized_match"

        if not matches:
            status = "unmatched"

        elif len(matches) > 1:
            status = "ambiguous_match"

        elif is_float:
            status = "float_match"

        unit_ids = tuple(
            unit.source_unit_id
            for unit in matches
        )

        passage_ids = tuple(dict.fromkeys(
            passage_id
            for unit_id in unit_ids
            for passage_id in (
                self.passages_by_unit[unit_id]
            )
        ))

        return EvidenceMatch(
            evidence_text=evidence_text,
            status=status,
            source_unit_ids=unit_ids,
            passage_ids=passage_ids,
        )

    def map_annotations(self, annotations):
        results = []

        for question in annotations:
            for annotation in question["answers"]:
                answer = annotation["answer"]

                results.append({
                    "question_id": question["question_id"],
                    "annotation_id": annotation["annotation_id"],
                    "unanswerable": answer["unanswerable"],
                    "matches": [
                        self.map_evidence(text)
                        for text in answer.get("evidence", [])
                    ],
                })

        return results