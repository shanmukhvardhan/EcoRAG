
import pytest

from ecorag.online.json_output import (
    StructuredOutputError,
    parse_json_object,
    require_nonempty_string,
)


def test_valid_json():

    assert parse_json_object(
        '{"value": 1}'
    ) == {"value": 1}


def test_fenced_json():

    assert parse_json_object(
        '```json\n{"value": 1}\n```'
    ) == {"value": 1}


def test_unicode_json():

    assert parse_json_object(
        '{"value": "α"}'
    ) == {"value": "α"}


@pytest.mark.parametrize(
    "response",
    [
        "",
        "not JSON",
        "[]",
        "null",
        '{"a": 1, "a": 2}',
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": 1} trailing text',
        None,
    ],
)
def test_invalid_json(response):

    with pytest.raises(StructuredOutputError):

        parse_json_object(response)


def test_valid_string():

    assert require_nonempty_string(
        "  evidence  ",
        "field",
    ) == "evidence"


@pytest.mark.parametrize(
    "value",
    ["", " ", None, 123, []],
)
def test_invalid_string(value):

    with pytest.raises(StructuredOutputError):

        require_nonempty_string(
            value,
            "field",
        )
