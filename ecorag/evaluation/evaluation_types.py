"""Evaluation-only contracts; source IDs must match the offline adapter."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Reference:
    answer: str
    evidence_ids: frozenset[str]
    answer_type: str
    heading_evidence: tuple[str, ...] = ()
    def __post_init__(self):
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("Reference answer required.")
        if self.answer_type not in {"extractive", "abstractive", "boolean", "none"}:
            raise ValueError("Unknown answer type.")
        if not isinstance(self.evidence_ids, frozenset) or any(
            not isinstance(x, str) or not x.strip() for x in self.evidence_ids
        ):
            raise ValueError("Evidence IDs must be a frozenset of nonempty strings.")
        if not isinstance(self.heading_evidence, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.heading_evidence
        ):
            raise ValueError("Heading evidence must be a tuple of nonempty strings.")
        if self.answer_type == "none" and (self.answer != "Unanswerable" or self.evidence_ids or self.heading_evidence):
            raise ValueError("Invalid unanswerable reference.")

@dataclass(frozen=True)
class EvaluationCase:
    document_id: str
    question_id: str
    question: str
    references: tuple[Reference, ...]
    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.document_id, self.question_id, self.question)):
            raise ValueError("Document ID, question ID and question required.")
        if not self.references or not all(isinstance(x, Reference) for x in self.references):
            raise ValueError("At least one reference required.")
