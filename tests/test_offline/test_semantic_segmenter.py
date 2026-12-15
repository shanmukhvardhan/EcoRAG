
import pytest

from ecorag.offline.semantic_segmenter import (
    SemanticSegmenter,
    cosine_similarity,
)


def long_text(label):
    return (label + " technical information. ") * 10


def test_identical_vectors():
    assert cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    ) == pytest.approx(1.0)


def test_orthogonal_vectors():
    assert cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    ) == pytest.approx(0.0)


def test_opposite_vectors():
    assert cosine_similarity(
        [1.0, 0.0],
        [-1.0, 0.0],
    ) == pytest.approx(-1.0)


def test_topic_boundary_detected():
    texts = [
        long_text("Machine learning"),
        long_text("Neural networks"),
        long_text("Marine biology"),
        long_text("Ocean ecosystems"),
    ]

    embeddings = [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ]

    segments = SemanticSegmenter().segment(
        texts, embeddings
    )

    assert len(segments) == 2

    assert [
        (s.start_index, s.end_index)
        for s in segments
    ] == [(0, 2), (2, 4)]


def test_same_topic_remains_together():
    texts = [long_text("Research")] * 5
    embeddings = [[1.0, 0.0]] * 5

    segments = SemanticSegmenter().segment(
        texts, embeddings
    )

    assert len(segments) == 1
    assert segments[0].block_count == 5


def test_maximum_section_size():
    texts = [long_text("Research")] * 10
    embeddings = [[1.0, 0.0]] * 10

    segments = SemanticSegmenter(
        max_blocks=3,
    ).segment(texts, embeddings)

    assert [
        s.block_count for s in segments
    ] == [3, 3, 3, 1]


def test_short_block_does_not_trigger_boundary():
    texts = [
        long_text("Research"),
        long_text("Research"),
        "Table 1",
        long_text("Research"),
    ]

    embeddings = [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ]

    segments = SemanticSegmenter().segment(
        texts, embeddings
    )

    assert len(segments) == 1


def test_all_blocks_preserved_in_order():
    texts = [long_text(str(i)) for i in range(20)]

    embeddings = [
        [1.0, 0.0] if i % 4 < 2 else [0.0, 1.0]
        for i in range(20)
    ]

    segments = SemanticSegmenter(
        max_blocks=5,
    ).segment(texts, embeddings)

    reconstructed = [
        index
        for segment in segments
        for index in range(
            segment.start_index,
            segment.end_index,
        )
    ]

    assert reconstructed == list(range(20))


def test_empty_document():
    assert SemanticSegmenter().segment([], []) == ()


def test_single_block():
    segments = SemanticSegmenter().segment(
        ["One block"],
        [[1.0, 0.0]],
    )

    assert len(segments) == 1
    assert segments[0].block_count == 1


def test_embedding_count_mismatch():
    with pytest.raises(ValueError):
        SemanticSegmenter().segment(
            ["First", "Second"],
            [[1.0, 0.0]],
        )


@pytest.mark.parametrize(
    "first,second",
    [
        ([0.0, 0.0], [1.0, 0.0]),
        ([1.0], [1.0, 0.0]),
        ([], []),
        ([float("nan"), 0.0], [1.0, 0.0]),
        ([float("inf"), 0.0], [1.0, 0.0]),
    ],
)
def test_invalid_vectors(first, second):
    with pytest.raises(ValueError):
        cosine_similarity(first, second)


@pytest.mark.parametrize(
    "parameters",
    [
        {"similarity_threshold": 1.5},
        {"similarity_threshold": -1.5},
        {"min_blocks": 0},
        {"max_blocks": 0},
        {"min_blocks": 5, "max_blocks": 2},
        {"short_block_chars": 0},
    ],
)
def test_invalid_configuration(parameters):
    with pytest.raises(ValueError):
        SemanticSegmenter(**parameters)
