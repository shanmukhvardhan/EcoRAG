"""Deterministic prompt-budget utilities."""


DEFAULT_PROMPT_CHAR_BUDGET = 12000


def partition_by_prompt_budget(
    items,
    render_prompt,
    max_chars=DEFAULT_PROMPT_CHAR_BUDGET,
):
    """Partition ordered items without silently dropping content."""

    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    batches = []
    current = []

    for item in items:
        candidate = current + [item]

        if len(render_prompt(candidate)) <= max_chars:
            current = candidate
            continue

        if current:
            batches.append(current)

        if len(render_prompt([item])) > max_chars:
            raise ValueError(
                "Individual item exceeds prompt budget."
            )

        current = [item]

    if current:
        batches.append(current)

    return batches


def split_source_text(text, max_chars):
    """Split source text without losing any characters."""

    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    return [
        text[start:start + max_chars]
        for start in range(0, len(text), max_chars)
    ]