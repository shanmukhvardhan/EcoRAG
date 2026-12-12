
from dataclasses import replace

import pytest

from ecorag.online.evidence_merger import (
    merge_evidence,
    evidence_char_count,
)

from ecorag.online.retrieval_types import RetrievedPassage


@pytest.fixture
def evidence(synthetic_index):

    items = []

    for passage_id, score in (
        ("P1", 0.8),
        ("P2", 0.9),
        ("P3", 0.1),
    ):

        passage = synthetic_index.get_passage(
            passage_id
        )

        items.append(
            RetrievedPassage(

                passage=passage,

                score=score,

                node_id=passage.node_id,
            )
        )

    return items


def test_merge_original_and_recovered(evidence):

    result = merge_evidence(

        evidence[:1],

        evidence[1:2],

        10,

        6000,
    )

    assert [
        item.passage.passage_id
        for item in result.passages
    ] == ["P1", "P2"]

    assert result.added_passage_ids == ["P2"]


def test_duplicate_evidence_removed(evidence):

    result = merge_evidence(

        evidence[:1],

        [evidence[0], evidence[1]],

        10,

        6000,
    )

    assert len(result.passages) == 2

    assert result.duplicate_count == 1


def test_original_evidence_preserved(evidence):

    result = merge_evidence(

        evidence[:1],

        evidence[1:],

        10,

        6000,
    )

    assert result.passages[0] == evidence[0]

    assert result.passages[0].passage.source_spans == (
        evidence[0].passage.source_spans
    )


def test_passage_budget(evidence):

    result = merge_evidence(

        evidence[:1],

        evidence[1:],

        1,

        6000,
    )

    assert len(result.passages) == 2

    assert result.added_passage_ids == ["P2"]

    assert result.rejected_by_passage_budget == 1


def test_zero_passage_budget(evidence):

    result = merge_evidence(

        evidence[:1],

        evidence[1:],

        0,

        6000,
    )

    assert result.passages == evidence[:1]

    assert result.added_passage_ids == []


def test_context_budget(evidence):

    limit = evidence_char_count(
        evidence[:1]
    )

    result = merge_evidence(

        evidence[:1],

        evidence[1:],

        10,

        limit,
    )

    assert result.passages == evidence[:1]

    assert result.rejected_by_budget == 2


def test_empty_candidates(evidence):

    result = merge_evidence(

        evidence[:1],

        [],

        10,

        6000,
    )

    assert result.passages == evidence[:1]

    assert result.added_passage_ids == []


def test_character_count(evidence):

    expected = sum(

        len(item.passage.original_text)

        for item in evidence
    )

    assert evidence_char_count(evidence) == expected


def test_duplicate_existing_evidence(evidence):

    with pytest.raises(ValueError):

        merge_evidence(

            [evidence[0], evidence[0]],

            [],

            10,

            6000,
        )


def test_conflicting_passage_id(evidence):

    conflicting_passage = replace(

        evidence[0].passage,

        original_text="Different evidence."
    )

    conflicting_item = replace(

        evidence[0],

        passage=conflicting_passage,
    )

    with pytest.raises(ValueError):

        merge_evidence(

            evidence[:1],

            [conflicting_item],

            10,

            6000,
        )


def test_mixed_documents(evidence):

    foreign_passage = replace(

        evidence[1].passage,

        document_id="OTHER_DOCUMENT",
    )

    foreign_item = replace(

        evidence[1],

        passage=foreign_passage,
    )

    with pytest.raises(ValueError):

        merge_evidence(

            evidence[:1],

            [foreign_item],

            10,

            6000,
        )


def test_invalid_ownership(evidence):

    invalid_item = replace(

        evidence[1],

        node_id="WRONG_NODE",
    )

    with pytest.raises(ValueError):

        merge_evidence(

            evidence[:1],

            [invalid_item],

            10,

            6000,
        )


@pytest.mark.parametrize(
    "max_passages, max_chars",
    [
        (-1, 6000),
        (10, 0),
    ],
)
def test_invalid_budget(
    evidence,
    max_passages,
    max_chars,
):

    with pytest.raises(ValueError):

        merge_evidence(

            evidence[:1],

            evidence[1:],

            max_passages,

            max_chars,
        )
