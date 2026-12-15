
"""Versioned JSON persistence for original EcoRag PDF source text.

The source-text file is independent of index.json.

Original text is stored without normalization or whitespace changes.
Records are scoped to document identity, revision, page and block ID.

PDF source records use schema 1.0.0.
Benchmark source-unit records use schema 1.1.0.
"""

import json
import os
import tempfile

from pathlib import Path
from collections.abc import Iterable
from typing import Any

from ecorag.core.schemas import Document

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


SOURCE_TEXT_SCHEMA_VERSION = "1.0.0"
BENCHMARK_SOURCE_TEXT_SCHEMA_VERSION = "1.1.0"

VALID_EXTRACTION_METHODS = {
    None,
    "native",
    "ocr",
}


class SourceTextSerializationError(ValueError):
    """Raised when source-text serialization or loading fails."""


def _require_identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SourceTextSerializationError(
            f"{name} must be a nonempty string."
        )


def _validate_identity(
    document_id: str,
    document_version: str,
) -> None:
    _require_identifier(document_id, "document_id")
    _require_identifier(document_version, "document_version")


def _validate_block(
    page_index: int,
    block_id: str,
    original_text: str,
    extraction_method: str | None,
) -> None:

    if type(page_index) is not int or page_index < 0:
        raise SourceTextSerializationError(
            "page_index must be a nonnegative integer."
        )

    _require_identifier(block_id, "block_id")

    if not isinstance(original_text, str):
        raise SourceTextSerializationError(
            "original_text must be a string."
        )

    if extraction_method not in VALID_EXTRACTION_METHODS:
        raise SourceTextSerializationError(
            "extraction_method must be 'native', 'ocr' or None."
        )


def _unique_object(pairs):
    """Reject duplicate JSON object keys."""

    result = {}

    for key, value in pairs:
        if key in result:
            raise SourceTextSerializationError(
                f"Duplicate JSON key: {key}."
            )

        result[key] = value

    return result


def source_text_to_dict(
    document_id: str,
    document_version: str,
    blocks: Iterable,
) -> dict:
    """Convert extracted PDF blocks into JSON-safe data."""

    _validate_identity(
        document_id,
        document_version,
    )

    records = []
    identifiers = set()

    for block in blocks:

        page_index = block.page_index
        block_id = block.block_id
        original_text = block.original_text
        extraction_method = block.extraction_method

        _validate_block(
            page_index,
            block_id,
            original_text,
            extraction_method,
        )

        identifier = (
            document_id,
            document_version,
            page_index,
            block_id,
        )

        if identifier in identifiers:
            raise SourceTextSerializationError(
                f"Duplicate PDF source identifier: {identifier}."
            )

        identifiers.add(identifier)

        bbox = getattr(block, "bbox", None)

        if bbox is not None:
            if (
                not isinstance(bbox, (tuple, list))
                or len(bbox) != 4
            ):
                raise SourceTextSerializationError(
                    f"Invalid bounding box for block {block_id}."
                )

            bbox = [float(value) for value in bbox]

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and __import__("math").isfinite(value)
                for value in bbox
            ):
                raise SourceTextSerializationError(
                    f"Non-finite bounding box for block {block_id}."
                )

        records.append({
            "page_index": page_index,
            "block_id": block_id,
            "original_text": original_text,
            "extraction_method": extraction_method,
            "bbox": bbox,
        })

    return {
        "schema_version": SOURCE_TEXT_SCHEMA_VERSION,
        "document_id": document_id,
        "document_version": document_version,
        "source_type": "pdf",
        "pdf_blocks": records,
    }


def source_text_to_json(
    document_id: str,
    document_version: str,
    blocks: Iterable,
    indent: int | None = 2,
) -> str:
    """Serialize original PDF source text."""

    data = source_text_to_dict(
        document_id,
        document_version,
        blocks,
    )

    return json.dumps(
        data,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    )




def benchmark_source_text_to_dict(
    document_id,
    document_version,
    source_units,
):
    """Serialize original benchmark source units."""

    _validate_identity(
        document_id,
        document_version,
    )

    records = []
    identifiers = set()

    for unit in source_units:
        unit_id = unit.source_unit_id
        text = unit.original_text

        _require_identifier(
            unit_id,
            "source_unit_id",
        )

        if not isinstance(text, str):
            raise SourceTextSerializationError(
                "original_text must be a string."
            )

        if unit_id in identifiers:
            raise SourceTextSerializationError(
                f"Duplicate benchmark source unit: {unit_id}."
            )

        identifiers.add(unit_id)

        records.append({
            "source_unit_id": unit_id,
            "original_text": text,
        })

    return {
        "schema_version": (
            BENCHMARK_SOURCE_TEXT_SCHEMA_VERSION
        ),
        "document_id": document_id,
        "document_version": document_version,
        "source_type": "benchmark",
        "benchmark_units": records,
    }


def benchmark_source_text_to_json(
    document_id,
    document_version,
    source_units,
    indent=2,
):
    return json.dumps(
        benchmark_source_text_to_dict(
            document_id,
            document_version,
            source_units,
        ),
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    )


def benchmark_source_text_from_dict(
    data,
    expected_document_id=None,
    expected_document_version=None,
):
    """Restore benchmark text without normalization."""

    expected_keys = {
        "schema_version",
        "document_id",
        "document_version",
        "source_type",
        "benchmark_units",
    }

    if set(data) != expected_keys:
        raise SourceTextSerializationError(
            "Invalid benchmark source-text fields."
        )

    if (
        data["schema_version"]
        != BENCHMARK_SOURCE_TEXT_SCHEMA_VERSION
    ):
        raise SourceTextSerializationError(
            "Unsupported source-text schema version."
        )

    if data["source_type"] != "benchmark":
        raise SourceTextSerializationError(
            "Invalid benchmark source type."
        )

    document_id = data["document_id"]
    document_version = data["document_version"]

    _validate_identity(
        document_id,
        document_version,
    )

    if (
        expected_document_id is not None
        and document_id != expected_document_id
    ):
        raise SourceTextSerializationError(
            "Source-text document ID does not match the index."
        )

    if (
        expected_document_version is not None
        and document_version != expected_document_version
    ):
        raise SourceTextSerializationError(
            "Source-text document version does not match the index."
        )

    records = data["benchmark_units"]

    if not isinstance(records, list):
        raise SourceTextSerializationError(
            "benchmark_units must be a list."
        )

    resolver = InMemorySourceTextResolver()
    identifiers = set()

    for record in records:
        if (
            not isinstance(record, dict)
            or set(record) != {
                "source_unit_id",
                "original_text",
            }
        ):
            raise SourceTextSerializationError(
                "Invalid benchmark source record."
            )

        unit_id = record["source_unit_id"]
        text = record["original_text"]

        _require_identifier(
            unit_id,
            "source_unit_id",
        )

        if not isinstance(text, str):
            raise SourceTextSerializationError(
                "original_text must be a string."
            )

        if unit_id in identifiers:
            raise SourceTextSerializationError(
                f"Duplicate benchmark source unit: {unit_id}."
            )

        identifiers.add(unit_id)

        resolver.add_benchmark_unit(
            document_id,
            document_version,
            unit_id,
            text,
        )

    return resolver


def source_text_from_dict(
    data: dict,
    expected_document_id: str | None = None,
    expected_document_version: str | None = None,
) -> InMemorySourceTextResolver:
    """Reconstruct a revision-aware source-text resolver."""

    if not isinstance(data, dict):
        raise SourceTextSerializationError(
            "Source-text data must be a dictionary."
        )

    if data.get("source_type") == "benchmark":
        return benchmark_source_text_from_dict(
            data,
            expected_document_id,
            expected_document_version,
        )

    expected_keys = {
        "schema_version",
        "document_id",
        "document_version",
        "source_type",
        "pdf_blocks",
    }

    if set(data) != expected_keys:
        raise SourceTextSerializationError(
            "Invalid source-text fields. "
            f"Missing: {expected_keys - set(data)}; "
            f"unexpected: {set(data) - expected_keys}."
        )

    if data["schema_version"] != SOURCE_TEXT_SCHEMA_VERSION:
        raise SourceTextSerializationError(
            f"Unsupported source-text schema version: "
            f"{data['schema_version']}."
        )

    document_id = data["document_id"]
    document_version = data["document_version"]

    _validate_identity(
        document_id,
        document_version,
    )

    if data["source_type"] != "pdf":
        raise SourceTextSerializationError(
            "Only PDF source text is supported in version 1.0.0."
        )

    if (
        expected_document_id is not None
        and document_id != expected_document_id
    ):
        raise SourceTextSerializationError(
            "Source-text document ID does not match the index."
        )

    if (
        expected_document_version is not None
        and document_version != expected_document_version
    ):
        raise SourceTextSerializationError(
            "Source-text document version does not match the index."
        )

    records = data["pdf_blocks"]

    if not isinstance(records, list):
        raise SourceTextSerializationError(
            "pdf_blocks must be a list."
        )

    resolver = InMemorySourceTextResolver()

    identifiers = set()

    for record in records:

        if not isinstance(record, dict):
            raise SourceTextSerializationError(
                "Every PDF source record must be an object."
            )

        expected_record_keys = {
            "page_index",
            "block_id",
            "original_text",
            "extraction_method",
            "bbox",
        }

        if set(record) != expected_record_keys:
            raise SourceTextSerializationError(
                "Invalid PDF source record fields."
            )

        page_index = record["page_index"]
        block_id = record["block_id"]
        original_text = record["original_text"]
        extraction_method = record["extraction_method"]

        _validate_block(
            page_index,
            block_id,
            original_text,
            extraction_method,
        )

        identifier = (
            document_id,
            document_version,
            page_index,
            block_id,
        )

        if identifier in identifiers:
            raise SourceTextSerializationError(
                f"Duplicate PDF source identifier: {identifier}."
            )

        identifiers.add(identifier)

        bbox = record["bbox"]

        if bbox is not None:
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
            ):
                raise SourceTextSerializationError(
                    f"Invalid bounding box for block {block_id}."
                )

            import math

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in bbox
            ):
                raise SourceTextSerializationError(
                    f"Invalid bounding box values for block {block_id}."
                )

        resolver.add_pdf_block(
            document_id,
            document_version,
            page_index,
            block_id,
            original_text,
        )

    return resolver


def source_text_from_json(
    text: str,
    expected_document_id: str | None = None,
    expected_document_version: str | None = None,
) -> InMemorySourceTextResolver:
    """Deserialize source text and reconstruct its resolver."""

    if not isinstance(text, str):
        raise SourceTextSerializationError(
            "Source-text JSON must be a string."
        )

    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=lambda value: (
                (_ for _ in ()).throw(
                    SourceTextSerializationError(
                        f"Invalid JSON constant: {value}."
                    )
                )
            ),
        )

    except (json.JSONDecodeError, TypeError) as exc:
        raise SourceTextSerializationError(
            f"Invalid source-text JSON: {exc}"
        ) from exc

    return source_text_from_dict(
        data,
        expected_document_id,
        expected_document_version,
    )


def save_source_text_json(
    path: str | Path,
    document_id: str,
    document_version: str,
    blocks: Iterable,
) -> None:
    """Validate and atomically save original PDF source text."""

    path = Path(path)

    text = source_text_to_json(
        document_id,
        document_version,
        blocks,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            temporary_file.write(text)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(
            temporary_path,
            path,
        )

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def load_source_text_json(
    path: str | Path,
    expected_document_id: str | None = None,
    expected_document_version: str | None = None,
) -> InMemorySourceTextResolver:
    """Load source text and reconstruct the original resolver."""

    path = Path(path)

    text = path.read_text(
        encoding="utf-8",
    )

    return source_text_from_json(
        text,
        expected_document_id,
        expected_document_version,
    )


def validate_source_text_identity(
    document: Document,
    manifest,
    resolver: InMemorySourceTextResolver,
) -> None:
    """Verify source-text document identity against its index manifest."""

    if document.document_id != manifest.document_id:
        raise SourceTextSerializationError(
            "Document ID does not match index manifest."
        )

    if document.version != manifest.document_version:
        raise SourceTextSerializationError(
            "Document version does not match index manifest."
        )

    if document.source_type.value not in {
        "pdf",
        "benchmark",
    }:
        raise SourceTextSerializationError(
            "Unsupported source-text document type."
        )
