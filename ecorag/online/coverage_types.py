
"""Requirement-level evidence coverage data contracts."""

from dataclasses import dataclass
from enum import Enum

from ecorag.online.requirement_types import Requirement


class SupportStatus(str, Enum):

    SUPPORTED = "supported"

    UNCERTAIN = "uncertain"

    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class RequirementAssessment:

    requirement_id: str

    status: SupportStatus

    supporting_passage_ids: tuple[str, ...]

    rationale: str

    def __post_init__(self) -> None:

        if (
            not isinstance(self.requirement_id, str)
            or not self.requirement_id.strip()
        ):
            raise ValueError(
                "Invalid requirement identifier."
            )

        if not isinstance(self.status, SupportStatus):
            raise ValueError("Invalid support status.")

        if not isinstance(
            self.supporting_passage_ids,
            tuple,
        ):
            raise ValueError(
                "Supporting passage IDs must be a tuple."
            )

        if any(
            not isinstance(value, str)
            or not value.strip()
            for value in self.supporting_passage_ids
        ):
            raise ValueError(
                "Invalid supporting passage identifier."
            )

        if len(
            set(self.supporting_passage_ids)
        ) != len(self.supporting_passage_ids):

            raise ValueError(
                "Duplicate supporting passage identifiers."
            )

        if (
            self.status == SupportStatus.SUPPORTED
            and not self.supporting_passage_ids
        ):
            raise ValueError(
                "Supported requirements must cite evidence."
            )

        if (
            not isinstance(self.rationale, str)
            or not self.rationale.strip()
        ):
            raise ValueError(
                "Assessment rationale cannot be empty."
            )


@dataclass(frozen=True)
class CoverageConfig:

    max_attempts: int = 2

    def __post_init__(self) -> None:

        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
        ):
            raise ValueError(
                "max_attempts must be a positive integer."
            )


@dataclass(frozen=True)
class CoverageResult:

    requirements: tuple[Requirement, ...]

    assessments: tuple[RequirementAssessment, ...]

    evidence_passage_ids: tuple[str, ...]

    attempts: int

    used_fallback: bool = False

    error: str | None = None

    def __post_init__(self) -> None:

        requirement_ids = [
            item.requirement_id
            for item in self.requirements
        ]

        assessment_ids = [
            item.requirement_id
            for item in self.assessments
        ]

        if not requirement_ids:
            raise ValueError(
                "Coverage requires at least one requirement."
            )

        if len(set(requirement_ids)) != len(requirement_ids):
            raise ValueError("Duplicate requirements.")

        if len(set(assessment_ids)) != len(assessment_ids):
            raise ValueError("Duplicate assessments.")

        if set(requirement_ids) != set(assessment_ids):
            raise ValueError(
                "Assessment and requirement IDs must match."
            )

        evidence_ids = set(self.evidence_passage_ids)

        if len(evidence_ids) != len(self.evidence_passage_ids):
            raise ValueError("Duplicate evidence identifiers.")

        for assessment in self.assessments:

            if not set(
                assessment.supporting_passage_ids
            ).issubset(evidence_ids):

                raise ValueError(
                    "Assessment references unknown evidence."
                )

    @property
    def total_requirements(self) -> int:

        return len(self.requirements)

    @property
    def supported_count(self) -> int:

        return sum(
            item.status == SupportStatus.SUPPORTED
            for item in self.assessments
        )

    @property
    def uncertain_count(self) -> int:

        return sum(
            item.status == SupportStatus.UNCERTAIN
            for item in self.assessments
        )

    @property
    def insufficient_count(self) -> int:

        return sum(
            item.status == SupportStatus.INSUFFICIENT
            for item in self.assessments
        )

    @property
    def estimated_coverage(self) -> float:

        return (
            self.supported_count
            / self.total_requirements
        )

    @property
    def all_supported(self) -> bool:

        return (
            self.supported_count
            == self.total_requirements
        )

    @property
    def unresolved_requirements(
        self,
    ) -> tuple[Requirement, ...]:

        unresolved_ids = {

            item.requirement_id

            for item in self.assessments

            if item.status != SupportStatus.SUPPORTED
        }

        return tuple(
            requirement

            for requirement in self.requirements

            if requirement.requirement_id
            in unresolved_ids
        )
