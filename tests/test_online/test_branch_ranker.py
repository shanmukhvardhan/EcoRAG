
import pytest

from ecorag.online.branch_ranker import BranchRanker


def test_focused_branch_ranking(
    synthetic_index,
    synthetic_document_id,
):

    ranker = BranchRanker(synthetic_index)

    ranked, evaluations = ranker.rank(

        synthetic_document_id,

        [0.0, 1.0, 0.0],

        ["N3", "N2"],

        10,
    )

    assert [
        item.node_id
        for item in ranked
    ] == ["N2", "N3"]

    assert ranked[0].score == pytest.approx(1.0)

    assert ranked[1].score == pytest.approx(0.0)

    assert evaluations == 2


def test_duplicate_candidates(
    synthetic_index,
    synthetic_document_id,
):

    ranked, evaluations = BranchRanker(
        synthetic_index
    ).rank(

        synthetic_document_id,

        [0.0, 1.0, 0.0],

        ["N2", "N2", "N3"],

        10,
    )

    assert evaluations == 2

    assert len(ranked) == 2


def test_ranking_budget(
    synthetic_index,
    synthetic_document_id,
):

    ranked, evaluations = BranchRanker(
        synthetic_index
    ).rank(

        synthetic_document_id,

        [0.0, 1.0, 0.0],

        ["N2", "N3"],

        1,
    )

    assert evaluations == 1

    assert len(ranked) == 1


def test_zero_ranking_budget(
    synthetic_index,
    synthetic_document_id,
):

    ranked, evaluations = BranchRanker(
        synthetic_index
    ).rank(

        synthetic_document_id,

        [0.0, 1.0, 0.0],

        ["N2", "N3"],

        0,
    )

    assert ranked == []

    assert evaluations == 0


def test_empty_candidates(
    synthetic_index,
    synthetic_document_id,
):

    ranked, evaluations = BranchRanker(
        synthetic_index
    ).rank(

        synthetic_document_id,

        [0.0, 1.0, 0.0],

        [],

        10,
    )

    assert ranked == []

    assert evaluations == 0


def test_unknown_node(
    synthetic_index,
    synthetic_document_id,
):

    with pytest.raises(KeyError):

        BranchRanker(synthetic_index).rank(

            synthetic_document_id,

            [0.0, 1.0, 0.0],

            ["UNKNOWN"],

            10,
        )


def test_negative_budget(
    synthetic_index,
    synthetic_document_id,
):

    with pytest.raises(ValueError):

        BranchRanker(synthetic_index).rank(

            synthetic_document_id,

            [0.0, 1.0, 0.0],

            ["N2"],

            -1,
        )


def test_foreign_document(
    synthetic_index,
):

    with pytest.raises(ValueError):

        BranchRanker(synthetic_index).rank(

            "OTHER_DOCUMENT",

            [0.0, 1.0, 0.0],

            ["N2"],

            10,
        )
