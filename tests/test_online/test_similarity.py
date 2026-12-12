
import pytest

from ecorag.online.similarity import cosine_similarity


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 0], [-1, 0], -1.0),
        ([1, 2], [2, 4], 1.0),
        ([0, 0], [1, 2], 0.0),
        ([0, 0], [0, 0], 0.0),
        ([3, 4], [4, 3], 0.96),
    ],
)
def test_cosine_similarity(first, second, expected):

    assert cosine_similarity(
        first,
        second,
    ) == pytest.approx(expected)


def test_dimension_mismatch():

    with pytest.raises(ValueError):

        cosine_similarity(
            [1, 2],
            [1, 2, 3],
        )


def test_empty_embeddings():

    with pytest.raises(ValueError):

        cosine_similarity([], [])


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_embedding(invalid):

    with pytest.raises(ValueError):

        cosine_similarity(
            [invalid, 1],
            [1, 1],
        )


def test_large_embeddings():

    assert cosine_similarity(
        [1e300, 1e300],
        [1e300, 1e300],
    ) == pytest.approx(1.0)


def test_small_embeddings():

    assert cosine_similarity(
        [1e-300, 1e-300],
        [1e-300, 1e-300],
    ) == pytest.approx(1.0)


def test_symmetry():

    first = [1, 2, 3]
    second = [3, 2, 1]

    assert cosine_similarity(
        first,
        second,
    ) == pytest.approx(
        cosine_similarity(second, first)
    )
