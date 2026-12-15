import pytest

from dataclasses import replace

from ecorag.online.retrieval_types import RetrievedPassage

from ecorag.online.requirement_types import Requirement

from ecorag.online.coverage_types import (
    CoverageResult,
    RequirementAssessment,
    SupportStatus,
)

from ecorag.online.context_types import ContextConfig

from ecorag.online.context_builder import (
    ContextBuilder,
    serialize_evidence,
)


@pytest.fixture
def evidence(synthetic_index):

    passages = []

    for passage_id, score in (
        ("P1", 0.8),
        ("P2", 0.6),
        ("P3", 0.9),
    ):

        passage = synthetic_index.get_passage(
            passage_id
        )

        passages.append(
            RetrievedPassage(
                passage=passage,
                score=score,
                node_id=passage.node_id,
            )
        )

    return passages


@pytest.fixture
def coverage():

    return CoverageResult(

        requirements=(
            Requirement(
                "R1",
                "Training epochs",
                "How many epochs?",
            ),
            Requirement(
                "R2",
                "Achieved accuracy",
                "What accuracy was achieved?",
            ),
        ),

        assessments=(
            RequirementAssessment(
                "R1",
                SupportStatus.SUPPORTED,
                ("P1",),
                "Training evidence.",
            ),
            RequirementAssessment(
                "R2",
                SupportStatus.SUPPORTED,
                ("P2",),
                "Accuracy evidence.",
            ),
        ),

        evidence_passage_ids=(
            "P1",
            "P2",
            "P3",
        ),

        attempts=1,
    )


def test_prioritize_supported_requirements(
    evidence,
    coverage,
):

    result = ContextBuilder(
        ContextConfig(max_passages=2)
    ).build(
        evidence,
        coverage,
    )

    assert result.selected_passage_ids == (
        "P1",
        "P2",
    )

    assert result.omitted_passage_ids == (
        "P3",
    )

    assert result.was_truncated


def test_all_evidence_fits(
    evidence,
    coverage,
):

    result = ContextBuilder().build(
        evidence,
        coverage,
    )

    assert result.passage_count == 3

    assert not result.was_truncated


def test_passage_limit(
    evidence,
    coverage,
):

    result = ContextBuilder(
        ContextConfig(max_passages=1)
    ).build(
        evidence,
        coverage,
    )

    assert result.passage_count == 1

    assert result.selected_passage_ids == ("P1",)


def test_character_limit(
    evidence,
    coverage,
):

    limit = len(
        serialize_evidence(evidence[:1])
    )

    result = ContextBuilder(
        ContextConfig(
            max_context_chars=limit
        )
    ).build(
        evidence,
        coverage,
    )

    assert result.context_chars <= limit

    assert result.passage_count <= 1


def test_no_passage_fits(
    evidence,
    coverage,
):

    result = ContextBuilder(
        ContextConfig(max_context_chars=2)
    ).build(
        evidence,
        coverage,
    )

    assert result.passages == []

    assert result.evidence_text == "[]"

    assert result.was_truncated


def test_evidence_preserved(
    evidence,
    coverage,
):

    result = ContextBuilder().build(
        evidence,
        coverage,
    )

    assert result.passages[0].passage == (
        evidence[0].passage
    )

    assert evidence[0].passage.original_text in (
        result.evidence_text
    )


def test_duplicate_passages_rejected(
    evidence,
    coverage,
):

    with pytest.raises(ValueError):

        ContextBuilder().build(
            evidence + [evidence[0]],
            coverage,
        )


def test_coverage_mismatch(
    evidence,
    coverage,
):

    with pytest.raises(ValueError):

        ContextBuilder().build(
            evidence[:1],
            coverage,
        )


def test_invalid_ownership(
    evidence,
    coverage,
):

    invalid = replace(
        evidence[0],
        node_id="WRONG_NODE",
    )

    with pytest.raises(ValueError):

        ContextBuilder().build(
            [invalid, *evidence[1:]],
            coverage,
        )


def test_mixed_document_evidence(
    evidence,
    coverage,
):

    foreign = replace(
        evidence[2].passage,
        document_id="OTHER_DOCUMENT",
    )

    foreign_item = replace(
        evidence[2],
        passage=foreign,
    )

    with pytest.raises(ValueError):

        ContextBuilder().build(
            [*evidence[:2], foreign_item],
            coverage,
        )



def test_balance_supported_requirements(
    evidence,
    coverage,
):

    combined = replace(
        coverage.assessments[0],
        supporting_passage_ids=("P1", "P3"),
    )

    revised = replace(
        coverage,
        assessments=(
            combined,
            coverage.assessments[1],
        ),
    )

    result = ContextBuilder(
        ContextConfig(max_passages=2)
    ).build(
        evidence,
        revised,
    )

    assert result.selected_passage_ids == (
        "P1",
        "P2",
    )


def test_preserve_joint_support_when_capacity_allows(
    evidence,
    coverage,
):

    combined = replace(
        coverage.assessments[0],
        supporting_passage_ids=("P1", "P3"),
    )

    revised = replace(
        coverage,
        assessments=(
            combined,
            coverage.assessments[1],
        ),
    )

    result = ContextBuilder(
        ContextConfig(max_passages=3)
    ).build(
        evidence,
        revised,
    )

    assert set(
        result.selected_passage_ids
    ) == {"P1", "P2", "P3"}



def test_serialized_context_size(
    evidence,
    coverage,
):

    result = ContextBuilder().build(
        evidence,
        coverage,
    )

    assert result.context_chars == len(
        result.evidence_text
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_passages": 0},
        {"max_context_chars": 0},
        {"max_passages": True},
    ],
)
def test_invalid_config(parameters):

    with pytest.raises(ValueError):

        ContextConfig(**parameters)


def test_recovered_evidence_reserved_when_unresolved(evidence, coverage):
    revised = replace(coverage, assessments=tuple(
        replace(a, status=SupportStatus.UNCERTAIN, supporting_passage_ids=())
        for a in coverage.assessments))
    result = ContextBuilder(ContextConfig(max_passages=2)).build(
        evidence, revised, recovered_passage_ids=("P3",))
    assert result.selected_passage_ids == ("P3", "P1")
