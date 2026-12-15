import pytest

from ecorag.offline.prompt_budget import (
    partition_by_prompt_budget,
    split_source_text,
)


def render(items):
    return "HEADER:" + "|".join(items)


def test_small_input_remains_single_batch():
    items = ["abc", "def"]

    assert partition_by_prompt_budget(
        items, render, 100
    ) == [items]


def test_large_input_partitioned():
    items = ["abc"] * 10

    batches = partition_by_prompt_budget(
        items, render, 15
    )

    assert len(batches) > 1

    assert all(
        len(render(batch)) <= 15
        for batch in batches
    )

    assert [
        item
        for batch in batches
        for item in batch
    ] == items


def test_oversized_item_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        partition_by_prompt_budget(
            ["x" * 100], render, 20
        )


def test_empty_input():
    assert partition_by_prompt_budget(
        [], render, 100
    ) == []


def test_source_split_preserves_exact_text():
    original = "  Technical text.\n\nEquation: α + β  "

    chunks = split_source_text(original, 8)

    assert "".join(chunks) == original

    assert all(
        len(chunk) <= 8
        for chunk in chunks
    )


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        partition_by_prompt_budget(
            ["abc"], render, budget
        )