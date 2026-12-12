
"""Data contracts for question requirement decomposition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Requirement:

    requirement_id: str

    question_component: str

    focused_query: str

    def __post_init__(self) -> None:

        for name in (
            "requirement_id",
            "question_component",
            "focused_query",
        ):

            value = getattr(self, name)

            if not isinstance(value, str):
                raise ValueError(
                    f"{name} must be a string."
                )

            if not value.strip():
                raise ValueError(
                    f"{name} cannot be empty."
                )


@dataclass(frozen=True)
class DecompositionConfig:

    max_requirements: int = 8

    max_attempts: int = 2

    def __post_init__(self) -> None:

        if (
            type(self.max_requirements) is not int
            or self.max_requirements < 1
        ):
            raise ValueError(
                "max_requirements must be a positive integer."
            )

        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
        ):
            raise ValueError(
                "max_attempts must be a positive integer."
            )


@dataclass(frozen=True)
class DecompositionResult:

    original_question: str

    requirements: tuple[Requirement, ...]

    attempts: int

    used_fallback: bool = False

    error: str | None = None
