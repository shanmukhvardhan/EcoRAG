"""JSON serialization and deserialization for EcoRAG.

Provides explicit reconstruction of nested schemas,
enumerations and source provenance objects.

Finalized indices are validated before export and
after reconstruction.
"""

import json
import math
import os
import tempfile

from dataclasses import asdict
from pathlib import Path
from typing import Any

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    PDFSourceSpan,
    BenchmarkSourceSpan,
    SourceSpan,
    EmbeddingConfig,
    IndexManifest,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)

from ecorag.core.validation import (
    SUPPORTED_SCHEMA_VERSION,
    validate_document_index,
)


class SerializationError(ValueError):
    """Raised when index serialization or reconstruction fails."""


# ==================================================
# Internal helpers
# ==================================================

def _require_dict(data: Any) -> dict:
    if not isinstance(data, dict):
        raise SerializationError(
            "Expected a dictionary."
        )

    return data


def _require_list(data: Any) -> list:
    if not isinstance(data, list):
        raise SerializationError(
            "Expected a list."
        )

    return data


def _validate_json_value(value: Any) -> None:
    """Reject values that cannot round-trip safely through JSON."""

    if value is None or isinstance(
        value, (str, bool, int)
    ):
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError(
                "Nonfinite JSON numerical value."
            )
        return

    if isinstance(value, list):
        for item in value:
            _validate_json_value(item)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SerializationError(
                    "JSON dictionary keys must be strings."
                )

            _validate_json_value(item)

        return

    raise SerializationError(
        f"Unsupported JSON value type: "
        f"{type(value).__name__}."
    )


def _unique_json_object(pairs):
    """Reject duplicate JSON object keys."""

    result = {}

    for key, value in pairs:
        if key in result:
            raise SerializationError(
                f"Duplicate JSON key: {key}."
            )

        result[key] = value

    return result


def _reject_json_constant(value):
    raise SerializationError(
        f"Invalid JSON constant: {value}."
    )


# ==================================================
# Document serialization
# ==================================================

def document_to_dict(document: Document) -> dict:
    data = asdict(document)

    data["source_type"] = document.source_type.value
    data["structure_case"] = document.structure_case.value

    _validate_json_value(data)

    return data


def document_from_dict(data: dict) -> Document:
    data = _require_dict(data).copy()

    try:
        data["source_type"] = SourceType(
            data["source_type"]
        )

        data["structure_case"] = StructureCase(
            data["structure_case"]
        )

        return Document(**data)

    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError(
            f"Invalid Document data: {exc}"
        ) from exc


# ==================================================
# Node serialization
# ==================================================

def node_to_dict(node: Node) -> dict:
    data = asdict(node)

    data["node_type"] = node.node_type.value

    data["structure_origin"] = (
        node.structure_origin.value
    )

    _validate_json_value(data)

    return data


def node_from_dict(data: dict) -> Node:
    data = _require_dict(data).copy()

    try:
        data["node_type"] = NodeType(
            data["node_type"]
        )

        data["structure_origin"] = StructureOrigin(
            data["structure_origin"]
        )

        return Node(**data)

    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError(
            f"Invalid Node data: {exc}"
        ) from exc


# ==================================================
# SourceSpan serialization
# ==================================================

def source_span_to_dict(
    span: SourceSpan,
) -> dict:
    if not isinstance(
        span,
        (PDFSourceSpan, BenchmarkSourceSpan),
    ):
        raise SerializationError(
            "Unsupported source span type."
        )

    data = asdict(span)

    data["source_type"] = span.source_type.value

    if isinstance(span, PDFSourceSpan):
        if span.bbox is not None:
            data["bbox"] = list(span.bbox)

    _validate_json_value(data)

    return data


def source_span_from_dict(
    data: dict,
) -> SourceSpan:
    data = _require_dict(data).copy()

    try:
        source_type = SourceType(
            data.pop("source_type")
        )

        if source_type is SourceType.PDF:
            bbox = data.get("bbox")

            if bbox is not None:
                if not isinstance(bbox, (list, tuple)):
                    raise SerializationError(
                        "PDF bbox must be a sequence."
                    )

                data["bbox"] = tuple(bbox)

            return PDFSourceSpan(**data)

        if source_type is SourceType.BENCHMARK:
            return BenchmarkSourceSpan(**data)

        raise SerializationError(
            f"Unsupported source span discriminator: "
            f"{source_type.value}."
        )

    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError(
            f"Invalid SourceSpan data: {exc}"
        ) from exc


# ==================================================
# Passage serialization
# ==================================================

def passage_to_dict(passage: Passage) -> dict:
    data = asdict(passage)

    data["source_spans"] = [
        source_span_to_dict(span)
        for span in passage.source_spans
    ]

    _validate_json_value(data)

    return data


def passage_from_dict(data: dict) -> Passage:
    data = _require_dict(data).copy()

    try:
        data["source_spans"] = [
            source_span_from_dict(span)
            for span in _require_list(
                data["source_spans"]
            )
        ]

        return Passage(**data)

    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError(
            f"Invalid Passage data: {exc}"
        ) from exc


# ==================================================
# EmbeddingConfig serialization
# ==================================================

def embedding_config_to_dict(
    config: EmbeddingConfig,
) -> dict:
    data = asdict(config)

    _validate_json_value(data)

    return data


def embedding_config_from_dict(
    data: dict,
) -> EmbeddingConfig:
    data = _require_dict(data).copy()

    try:
        return EmbeddingConfig(**data)

    except TypeError as exc:
        raise SerializationError(
            f"Invalid EmbeddingConfig data: {exc}"
        ) from exc


# ==================================================
# IndexManifest serialization
# ==================================================

def manifest_to_dict(
    manifest: IndexManifest,
) -> dict:
    data = asdict(manifest)

    data["embedding_config"] = (
        embedding_config_to_dict(
            manifest.embedding_config
        )
    )

    _validate_json_value(data)

    return data


def manifest_from_dict(
    data: dict,
) -> IndexManifest:
    data = _require_dict(data).copy()

    try:
        data["embedding_config"] = (
            embedding_config_from_dict(
                data["embedding_config"]
            )
        )

        return IndexManifest(**data)

    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError(
            f"Invalid IndexManifest data: {exc}"
        ) from exc


# ==================================================
# Complete document index serialization
# ==================================================

def index_to_dict(
    document: Document,
    nodes: dict[str, Node],
    passages: dict[str, Passage],
    embeddings: dict[str, list[float]],
    manifest: IndexManifest,
) -> dict:
    """Convert a validated document index into JSON-safe data."""

    validate_document_index(
        document=document,
        nodes=nodes,
        passages=passages,
        embeddings=embeddings,
        manifest=manifest,
    )

    data = {
        "document": document_to_dict(document),

        "nodes": {
            node_id: node_to_dict(node)
            for node_id, node in nodes.items()
        },

        "passages": {
            passage_id: passage_to_dict(passage)
            for passage_id, passage in passages.items()
        },

        "embeddings": {
            node_id: list(vector)
            for node_id, vector in embeddings.items()
        },

        "manifest": manifest_to_dict(manifest),
    }

    _validate_json_value(data)

    return data


def index_from_dict(data: dict) -> dict:
    """Reconstruct and validate a complete document index."""

    data = _require_dict(data)

    expected_keys = {
        "document",
        "nodes",
        "passages",
        "embeddings",
        "manifest",
    }

    if set(data) != expected_keys:
        raise SerializationError(
            "Invalid index fields. "
            f"Missing: {expected_keys - set(data)}; "
            f"unexpected: {set(data) - expected_keys}."
        )

    _validate_json_value(data)

    manifest = manifest_from_dict(
        data["manifest"]
    )

    if manifest.schema_version != SUPPORTED_SCHEMA_VERSION:
        raise SerializationError(
            f"Unsupported index schema version: "
            f"{manifest.schema_version}."
        )

    document = document_from_dict(
        data["document"]
    )

    nodes = {
        node_id: node_from_dict(node_data)
        for node_id, node_data
        in _require_dict(data["nodes"]).items()
    }

    passages = {
        passage_id: passage_from_dict(passage_data)
        for passage_id, passage_data
        in _require_dict(data["passages"]).items()
    }

    embeddings = {
        node_id: _require_list(vector).copy()
        for node_id, vector
        in _require_dict(data["embeddings"]).items()
    }

    result = {
        "document": document,
        "nodes": nodes,
        "passages": passages,
        "embeddings": embeddings,
        "manifest": manifest,
    }

    validate_document_index(**result)

    return result


# ==================================================
# JSON string serialization
# ==================================================

def index_to_json(
    document: Document,
    nodes: dict[str, Node],
    passages: dict[str, Passage],
    embeddings: dict[str, list[float]],
    manifest: IndexManifest,
    *,
    indent: int | None = 2,
) -> str:
    data = index_to_dict(
        document=document,
        nodes=nodes,
        passages=passages,
        embeddings=embeddings,
        manifest=manifest,
    )

    return json.dumps(
        data,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def index_from_json(text: str) -> dict:
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )

    except (json.JSONDecodeError, TypeError) as exc:
        raise SerializationError(
            f"Invalid index JSON: {exc}"
        ) from exc

    return index_from_dict(data)


# ==================================================
# JSON file persistence
# ==================================================

def save_index_json(
    path: str | Path,
    document: Document,
    nodes: dict[str, Node],
    passages: dict[str, Passage],
    embeddings: dict[str, list[float]],
    manifest: IndexManifest,
) -> None:
    """Validate and save an index using atomic file replacement."""

    path = Path(path)

    text = index_to_json(
        document=document,
        nodes=nodes,
        passages=passages,
        embeddings=embeddings,
        manifest=manifest,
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

            os.fsync(
                temporary_file.fileno()
            )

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


def load_index_json(
    path: str | Path,
) -> dict:
    """Load, reconstruct and validate a JSON index."""

    path = Path(path)

    text = path.read_text(
        encoding="utf-8"
    )

    return index_from_json(text)
