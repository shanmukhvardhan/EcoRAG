
"""Tests for versioned original PDF source-text persistence."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from ecorag.core.schemas import (
    Document,
    SourceType,
    StructureCase,
)

from ecorag.storage.source_text_json import (
    SOURCE_TEXT_SCHEMA_VERSION,
    SourceTextSerializationError,
    source_text_to_dict,
    source_text_to_json,
    source_text_from_dict,
    source_text_from_json,
    save_source_text_json,
    load_source_text_json,
    validate_source_text_identity,
)


@pytest.fixture
def source_blocks():

    return [
        SimpleNamespace(
            page_index=0,
            block_id="B1",
            original_text=(
                "Café, naïve, temperature 25 °C.\n"
                "Greek symbol Δ.\t"
            ),
            extraction_method="native",
            bbox=(10.0, 20.0, 200.0, 40.0),
        ),
        SimpleNamespace(
            page_index=1,
            block_id="B2",
            original_text="  OCR extracted text.  ",
            extraction_method="ocr",
            bbox=(15.0, 30.0, 250.0, 60.0),
        ),
        SimpleNamespace(
            page_index=1,
            block_id="B3",
            original_text="Unknown extraction method.",
            extraction_method=None,
            bbox=None,
        ),
    ]


@pytest.fixture
def pdf_document():

    return Document(
        document_id="PDF001",
        version="1",
        content_hash="test-hash",
        root_id="PDF001::root",
        title="Test PDF",
        source_name="test.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=2,
    )


def test_source_text_schema_version():

    data = source_text_to_dict(
        "PDF001",
        "1",
        [],
    )

    assert (
        data["schema_version"]
        == SOURCE_TEXT_SCHEMA_VERSION
    )


def test_source_text_document_identity(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    assert data["document_id"] == "PDF001"
    assert data["document_version"] == "1"
    assert data["source_type"] == "pdf"


def test_original_text_preserved_exactly(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    assert (
        data["pdf_blocks"][0]["original_text"]
        == source_blocks[0].original_text
    )


def test_unicode_preserved(source_blocks):

    text = source_text_to_json(
        "PDF001",
        "1",
        source_blocks,
    )

    assert "Café" in text
    assert "naïve" in text
    assert "Δ" in text
    assert "°C" in text


def test_whitespace_preserved(source_blocks):

    resolver = source_text_from_dict(
        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks,
        )
    )

    assert resolver.get_pdf_block_text(
        "PDF001",
        "1",
        0,
        "B1",
    ) == source_blocks[0].original_text

    assert resolver.get_pdf_block_text(
        "PDF001",
        "1",
        1,
        "B2",
    ) == source_blocks[1].original_text


def test_extraction_methods_preserved(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    methods = [
        record["extraction_method"]
        for record in data["pdf_blocks"]
    ]

    assert methods == [
        "native",
        "ocr",
        None,
    ]


def test_duplicate_source_identifier_rejected(source_blocks):

    duplicate = deepcopy(source_blocks[0])

    with pytest.raises(
        SourceTextSerializationError,
        match="Duplicate PDF source identifier",
    ):

        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks + [duplicate],
        )


def test_invalid_extraction_method_rejected(source_blocks):

    source_blocks[0].extraction_method = "unknown"

    with pytest.raises(SourceTextSerializationError):

        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks,
        )


def test_negative_page_index_rejected(source_blocks):

    source_blocks[0].page_index = -1

    with pytest.raises(SourceTextSerializationError):

        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks,
        )


def test_nonstring_original_text_rejected(source_blocks):

    source_blocks[0].original_text = 123

    with pytest.raises(SourceTextSerializationError):

        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks,
        )


def test_unsupported_schema_version_rejected(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    data["schema_version"] = "99.0.0"

    with pytest.raises(
        SourceTextSerializationError,
        match="Unsupported source-text schema version",
    ):

        source_text_from_dict(data)


def test_wrong_document_id_rejected(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    with pytest.raises(
        SourceTextSerializationError,
        match="document ID",
    ):

        source_text_from_dict(
            data,
            expected_document_id="OTHER",
        )


def test_wrong_document_revision_rejected(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    with pytest.raises(
        SourceTextSerializationError,
        match="version",
    ):

        source_text_from_dict(
            data,
            expected_document_version="2",
        )


def test_json_round_trip(source_blocks):

    original = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    text = source_text_to_json(
        "PDF001",
        "1",
        source_blocks,
    )

    resolver = source_text_from_json(
        text,
        expected_document_id="PDF001",
        expected_document_version="1",
    )

    for record in original["pdf_blocks"]:

        assert resolver.get_pdf_block_text(
            "PDF001",
            "1",
            record["page_index"],
            record["block_id"],
        ) == record["original_text"]


def test_file_save_and_reload(source_blocks, tmp_path):

    path = tmp_path / "source_text.json"

    save_source_text_json(
        path,
        "PDF001",
        "1",
        source_blocks,
    )

    assert path.exists()

    resolver = load_source_text_json(
        path,
        expected_document_id="PDF001",
        expected_document_version="1",
    )

    assert resolver.get_pdf_block_text(
        "PDF001",
        "1",
        0,
        "B1",
    ) == source_blocks[0].original_text


def test_missing_source_block_raises_key_error(source_blocks):

    data = source_text_to_dict(
        "PDF001",
        "1",
        source_blocks,
    )

    resolver = source_text_from_dict(data)

    with pytest.raises(KeyError):

        resolver.get_pdf_block_text(
            "PDF001",
            "1",
            0,
            "MISSING",
        )


def test_invalid_bbox_rejected(source_blocks):

    source_blocks[0].bbox = (10.0, 20.0)

    with pytest.raises(SourceTextSerializationError):

        source_text_to_dict(
            "PDF001",
            "1",
            source_blocks,
        )


def test_duplicate_json_keys_rejected():

    text = (
        '{"schema_version":"1.0.0",'
        '"schema_version":"2.0.0"}'
    )

    with pytest.raises(SourceTextSerializationError):

        source_text_from_json(text)


def test_document_manifest_identity(pdf_document):

    manifest = SimpleNamespace(
        document_id="PDF001",
        document_version="1",
    )

    resolver = source_text_from_dict(
        source_text_to_dict(
            "PDF001",
            "1",
            [],
        )
    )

    validate_source_text_identity(
        pdf_document,
        manifest,
        resolver,
    )


def test_document_manifest_revision_mismatch(pdf_document):

    manifest = SimpleNamespace(
        document_id="PDF001",
        document_version="2",
    )

    resolver = source_text_from_dict(
        source_text_to_dict(
            "PDF001",
            "1",
            [],
        )
    )

    with pytest.raises(
        SourceTextSerializationError,
        match="version",
    ):

        validate_source_text_identity(
            pdf_document,
            manifest,
            resolver,
        )
