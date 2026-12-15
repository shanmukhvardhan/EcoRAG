
"""Coordinated persistence of EcoRag index and source-text bundles.

A published bundle contains:
    index.json
    source_text.json

Both files are written and independently reloaded in a temporary
sibling directory. Publication occurs only after index and evidence
provenance validation succeed.

Existing published bundles are never overwritten.
"""

from dataclasses import dataclass
import os
import json
import shutil
import tempfile

from pathlib import Path

from ecorag.core.serialization import (
    index_to_json,
)

from ecorag.core.validation import (
    validate_document_index,
    validate_index_provenance,
)

from ecorag.storage.in_memory import (
    InMemoryDocumentIndex,
)

from ecorag.storage.source_text_json import (
    SourceTextSerializationError,
    source_text_to_json,
    benchmark_source_text_to_json,
    source_text_from_json,
    validate_source_text_identity,
)


class IndexBundleError(RuntimeError):
    """Raised when an index bundle cannot be safely published or loaded."""


@dataclass(frozen=True)
class LoadedIndexBundle:
    """Successfully loaded and verified index bundle."""

    directory: Path
    index: InMemoryDocumentIndex
    resolver: object

    @property
    def document(self):
        return self.index.get_document(
            self.index.list_document_ids()[0]
        )

    @property
    def document_id(self) -> str:
        return self.document.document_id

    @property
    def document_version(self) -> str:
        return self.document.version


def _validate_bundle_components(
    index: InMemoryDocumentIndex,
    resolver,
    document_id: str,
) -> None:
    """Run complete shared index and provenance validation."""

    data = index.export_document(document_id)

    validate_document_index(**data)

    validate_source_text_identity(
        data["document"],
        data["manifest"],
        resolver,
    )

    validate_index_provenance(
        document=data["document"],
        passages=data["passages"],
        resolver=resolver,
    )


def _load_bundle_directory(
    directory: Path,
) -> LoadedIndexBundle:
    """Load and verify an unpublished or published bundle directory."""

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    index_path = directory / "index.json"
    source_text_path = directory / "source_text.json"

    if not index_path.is_file():
        raise IndexBundleError(
            "Bundle is missing index.json."
        )

    if not source_text_path.is_file():
        raise IndexBundleError(
            "Bundle is missing source_text.json."
        )

    # Load the complete index using the existing shared loader.
    index = InMemoryDocumentIndex.from_json(index_path)

    document_ids = index.list_document_ids()

    if len(document_ids) != 1:
        raise IndexBundleError(
            "An index bundle must contain exactly one document."
        )

    document_id = document_ids[0]

    document = index.get_document(document_id)
    manifest = index.get_manifest(document_id)

    # Reconstruct source text against the exact index revision.
    source_json = source_text_path.read_text(
        encoding="utf-8"
    )

    resolver = source_text_from_json(
        source_json,
        expected_document_id=document.document_id,
        expected_document_version=document.version,
    )

    source_data = json.loads(source_json)

    if source_data["source_type"] != document.source_type.value:
        raise IndexBundleError(
            "Source-text type does not match the index document."
        )

    # Check source identity against the manifest.
    validate_source_text_identity(
        document,
        manifest,
        resolver,
    )

    # Verify all original evidence against the reconstructed source.
    data = index.export_document(document_id)

    validate_document_index(**data)

    validate_index_provenance(
        document=document,
        passages=data["passages"],
        resolver=resolver,
    )

    return LoadedIndexBundle(
        directory=directory,
        index=index,
        resolver=resolver,
    )


def save_index_bundle(
    index: InMemoryDocumentIndex,
    document_id: str,
    extraction=None,
    output_directory: str | Path | None = None,
    *,
    source_units=None,
) -> LoadedIndexBundle:
    """Atomically publish a validated two-file index bundle.

    The destination must not already exist.

    A temporary sibling directory is fully written and verified
    before its directory rename makes it visible at the destination.
    """

    if not isinstance(index, InMemoryDocumentIndex):
        raise TypeError(
            "index must be an InMemoryDocumentIndex."
        )

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(
            "document_id must be nonempty."
        )

    if output_directory is None:
        raise ValueError(
            "output_directory is required."
        )

    target = Path(output_directory).expanduser().resolve()

    parent = target.parent

    parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if target.exists():
        raise FileExistsError(
            f"Published bundle already exists: {target}"
        )

    data = index.export_document(document_id)

    document = data["document"]
    manifest = data["manifest"]

    source_type = document.source_type.value

    if source_type == "pdf":
        if (
            extraction is None
            or not hasattr(extraction, "text_blocks")
        ):
            raise TypeError(
                "A valid PDFExtractionResult is required."
            )

        if source_units is not None:
            raise ValueError(
                "PDF bundles cannot accept benchmark source units."
            )

    elif source_type == "benchmark":
        if source_units is None:
            raise TypeError(
                "Benchmark source units are required."
            )

        if extraction is not None:
            raise ValueError(
                "Benchmark bundles cannot accept PDF extraction."
            )

    else:
        raise IndexBundleError(
            "Unsupported document source type."
        )

    if manifest.document_id != document.document_id:
        raise IndexBundleError(
            "Document and manifest identities differ."
        )

    if manifest.document_version != document.version:
        raise IndexBundleError(
            "Document and manifest revisions differ."
        )

    # Validate the original in-memory index before writing.
    validate_document_index(**data)

    temporary_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.staging-",
            dir=parent,
        )
    )

    try:
        # --------------------------------------------------
        # 1. Write index.json
        # --------------------------------------------------

        index_text = index_to_json(**data)

        index_path = temporary_directory / "index.json"

        with index_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            file.write(index_text)
            file.flush()
            os.fsync(file.fileno())

        # --------------------------------------------------
        # 2. Write source_text.json
        # --------------------------------------------------

        if source_type == "pdf":
            source_text = source_text_to_json(
                document_id=document.document_id,
                document_version=document.version,
                blocks=extraction.text_blocks,
            )

        else:
            source_text = benchmark_source_text_to_json(
                document_id=document.document_id,
                document_version=document.version,
                source_units=source_units,
            )

        source_text_path = (
            temporary_directory / "source_text.json"
        )

        with source_text_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            file.write(source_text)
            file.flush()
            os.fsync(file.fileno())

        # --------------------------------------------------
        # 3. Independently reload and validate both files
        # --------------------------------------------------

        verified = _load_bundle_directory(
            temporary_directory
        )

        if verified.document_id != document.document_id:
            raise IndexBundleError(
                "Reloaded document identity mismatch."
            )

        if verified.document_version != document.version:
            raise IndexBundleError(
                "Reloaded document revision mismatch."
            )

        _validate_bundle_components(
            verified.index,
            verified.resolver,
            document_id,
        )

        # --------------------------------------------------
        # 4. Publish the complete directory
        # --------------------------------------------------

        if target.exists():
            raise FileExistsError(
                f"Published bundle already exists: {target}"
            )

        # The temporary directory is a sibling of the target,
        # so the rename remains on the same filesystem.
        os.rename(
            temporary_directory,
            target,
        )

        # Return a result referring to the published location.
        return _load_bundle_directory(target)

    except Exception:
        if temporary_directory.exists():
            shutil.rmtree(
                temporary_directory,
                ignore_errors=True,
            )

        raise


def load_index_bundle(
    directory: str | Path,
) -> LoadedIndexBundle:
    """Load an existing bundle and verify evidence provenance."""

    directory = Path(directory).expanduser().resolve()

    try:
        return _load_bundle_directory(directory)

    except (
        FileNotFoundError,
        IndexBundleError,
        SourceTextSerializationError,
        ValueError,
        KeyError,
    ):
        raise

    except Exception as exc:
        raise IndexBundleError(
            f"Failed to load index bundle: {exc}"
        ) from exc
