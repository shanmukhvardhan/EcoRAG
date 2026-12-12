
"""Tests for robust LLM JSON parsing and recovery."""

import json

import pytest

from ecorag.offline.semantic_enricher import (
    _extract_json,
    _validate_enrichment,
    _repair_invalid_json_backslashes,
)


def test_valid_json_preserved():

    response = json.dumps({
        "summary": "A technical summary.",
        "key_points": ["Point one"],
    })

    result = _extract_json(response)

    assert result["summary"] == "A technical summary."


def test_latex_backslash_repaired():

    response = (
        r'{"summary":"Uses \usepackage and \alpha.",'
        r'"key_points":["Uses \textbf notation"]}'
    )

    result = _extract_json(response)

    assert result["summary"] == (
        r"Uses \usepackage and \alpha."
    )

    assert result["key_points"] == [
        r"Uses \textbf notation"
    ]


def test_valid_unicode_escape_preserved():

    response = (
        r'{"summary":"Value \u03B1 is alpha.",'
        r'"key_points":["Unicode preserved"]}'
    )

    result = _extract_json(response)

    assert result["summary"] == "Value α is alpha."


def test_valid_newline_escape_preserved():

    response = (
        r'{"summary":"First line\nSecond line",'
        r'"key_points":["Two lines"]}'
    )

    result = _extract_json(response)

    assert result["summary"] == "First line\nSecond line"


def test_multiple_invalid_backslashes_repaired():

    response = (
        r'{"summary":"\alpha and \beta and \gamma",'
        r'"key_points":["\textbf notation"]}'
    )

    result = _extract_json(response)

    assert result["summary"] == (
        r"\alpha and \beta and \gamma"
    )


def test_trailing_backslash_preserved():

    # Two backslashes in JSON represent one literal backslash.
    response = r'{"summary":"Path ending in \\","key_points":["Valid"]}'

    result = _extract_json(response)

    assert result["summary"] == "Path ending in \\"
    assert result["key_points"] == ["Valid"]


def test_json_code_fence_with_latex():

    response = r"""
```json
{
    "summary": "The formula uses \alpha and \beta.",
    "key_points": ["Mathematical notation"]
}
```
"""

    result = _extract_json(response)

    assert r"\alpha" in result["summary"]


def test_json_surrounded_by_explanation():

    response = r"""
Here is the requested analysis:

{
    "summary": "The method uses \usepackage.",
    "key_points": ["Technical detail"]
}

End of response.
"""

    result = _extract_json(response)

    assert r"\usepackage" in result["summary"]


def test_invalid_json_still_rejected():

    with pytest.raises(ValueError):
        _extract_json(
            "This is not JSON."
        )


def test_missing_json_object_rejected():

    with pytest.raises(ValueError):
        _extract_json("")


def test_non_object_json_rejected():

    with pytest.raises(ValueError):
        _extract_json('["not", "an", "object"]')


def test_missing_summary_rejected():

    with pytest.raises(ValueError):
        _validate_enrichment({
            "key_points": ["Some point"],
        })


def test_missing_key_points_rejected():

    with pytest.raises(ValueError):
        _validate_enrichment({
            "summary": "A valid summary.",
        })


def test_empty_key_point_rejected():

    with pytest.raises(ValueError):
        _validate_enrichment({
            "summary": "A valid summary.",
            "key_points": ["Valid", "  "],
        })


def test_invalid_backslash_repair_does_not_change_valid_escapes():

    original = r'\n \t \" \\ \/'

    repaired = _repair_invalid_json_backslashes(
        original
    )

    assert repaired == original


def test_multiple_invalid_escapes():

    original = r'\alpha \beta \usepackage'

    repaired = _repair_invalid_json_backslashes(
        original
    )

    assert repaired == (
        r'\\alpha \\beta \\usepackage'
    )
