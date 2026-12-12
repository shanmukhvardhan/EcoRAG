
"""Strict parsing of structured language model outputs."""

import json
import re


class StructuredOutputError(ValueError):
    """Raised when model output violates its required schema."""


def _unique_object(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise StructuredOutputError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def _reject_constant(value):

    raise StructuredOutputError(
        f"Invalid JSON constant: {value}"
    )


def parse_json_object(response: str) -> dict:

    if not isinstance(response, str):
        raise StructuredOutputError(
            "Model response must be text."
        )

    text = response.strip()

    if not text:
        raise StructuredOutputError(
            "Model response is empty."
        )

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced:
        text = fenced.group(1).strip()

    try:

        parsed = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )

    except json.JSONDecodeError as exc:

        raise StructuredOutputError(
            f"Invalid JSON response: {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise StructuredOutputError(
            "Expected a JSON object."
        )

    return parsed


def require_nonempty_string(
    value,
    field_name: str,
) -> str:

    if not isinstance(value, str):
        raise StructuredOutputError(
            f"{field_name} must be a string."
        )

    value = value.strip()

    if not value:
        raise StructuredOutputError(
            f"{field_name} cannot be empty."
        )

    return value
