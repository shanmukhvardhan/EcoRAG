"""Tests for EcoRAG source-text resolution and provenance."""

from dataclasses import replace

import pytest

from ecorag.core.schemas import (
    Document,
    Passage,
    PDFSourceSpan,
    BenchmarkSourceSpan,
    SourceType,
    StructureCase,
)

from ecorag.core.interfaces import SourceTextResolver

from ecorag.core.validation import (
    SourceSpanValidationError,
    PassageValidationError,
    validate_source_span,
    resolve_source_span,
    reconstruct_passage_text,
    validate_passage_provenance,
    validate_index_provenance,
)

from ecorag.core.serialization import (
    document_to_dict,
    document_from_dict,
    source_span_to_dict,
    source_span_from_dict,
    passage_to_dict,
    passage_from_dict,
    index_to_json,
    index_from_json,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def pdf_document():
    return Document(
        document_id="PDF001",
        version="1",
        content_hash="synthetic-pdf-hash",
        root_id="N0",
        title="Sample PDF",
        source_name="sample.pdf",
        source_type=SourceType.PDF,
        structure_case=StructureCase.B,
        page_count=2,
        source_metadata={
            "pdf_coordinate_system": (
                "pymupdf_unrotated"
            ),
            "pages": {
                "0": {
                    "rotation": 0,
                    "width": 595.0,
                    "height": 842.0,
                    "cropbox": [
                        0.0, 0.0, 595.0, 842.0
                    ],
                    "mediabox": [
                        0.0, 0.0, 595.0, 842.0
                    ],
                }
            },
        },
    )


@pytest.fixture
def resolver():
    resolver = InMemorySourceTextResolver()

    resolver.add_pdf_block(
        "PDF001",
        "1",
        0,
        "B1",
        "The model was trained for 20 epochs.",
    )

    resolver.add_pdf_block(
        "PDF001",
        "1",
        0,
        "B2",
        "Accuracy was 92%.",
    )

    return resolver


@pytest.fixture
def pdf_span():
    return PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=26,
        char_end=35,
        bbox=(10.0, 20.0, 100.0, 40.0),
        extraction_method="native",
    )


@pytest.fixture
def pdf_passage(pdf_span):
    return Passage(
        passage_id="P1",
        document_id="PDF001",
        node_id="N1",
        original_text="20 epochs",
        section_path=["Sample PDF"],
        source_spans=[pdf_span],
        order_index=0,
    )


# ==================================================
# Extraction-method tests
# ==================================================

@pytest.mark.parametrize(
    "method",
    [None, "native", "ocr"],
)
def test_valid_extraction_method(pdf_span, method):
    pdf_span.extraction_method = method

    validate_source_span(pdf_span)


@pytest.mark.parametrize(
    "method",
    ["unknown", "", 42, True, []],
)
def test_invalid_extraction_method(pdf_span, method):
    pdf_span.extraction_method = method

    with pytest.raises(SourceSpanValidationError):
        validate_source_span(pdf_span)


def test_extraction_method_default():
    span = PDFSourceSpan(
        page_index=0,
        block_id="B1",
        char_start=0,
        char_end=5,
    )

    assert span.extraction_method is None


# ==================================================
# Serialization tests
# ==================================================

@pytest.mark.parametrize(
    "method",
    [None, "native", "ocr"],
)
def test_extraction_method_round_trip(
    pdf_span,
    method,
):
    pdf_span.extraction_method = method

    restored = source_span_from_dict(
        source_span_to_dict(pdf_span)
    )

    assert restored == pdf_span


def test_backward_compatible_span_import(pdf_span):
    data = source_span_to_dict(pdf_span)

    data.pop("extraction_method")

    restored = source_span_from_dict(data)

    assert restored.extraction_method is None


def test_page_metadata_round_trip(pdf_document):
    restored = document_from_dict(
        document_to_dict(pdf_document)
    )

    assert (
        restored.source_metadata
        == pdf_document.source_metadata
    )


def test_passage_extraction_method_round_trip(
    pdf_passage,
):
    restored = passage_from_dict(
        passage_to_dict(pdf_passage)
    )

    assert (
        restored.source_spans[0].extraction_method
        == "native"
    )


# ==================================================
# Resolver tests
# ==================================================

def test_resolver_protocol(resolver):
    assert isinstance(
        resolver,
        SourceTextResolver,
    )


def test_pdf_block_lookup(resolver):
    text = resolver.get_pdf_block_text(
        "PDF001", "1", 0, "B1"
    )

    assert text == (
        "The model was trained for 20 epochs."
    )


def test_missing_pdf_block(resolver):
    with pytest.raises(KeyError):
        resolver.get_pdf_block_text(
            "PDF001", "1", 0, "UNKNOWN"
        )


def test_missing_pdf_revision(resolver):
    with pytest.raises(KeyError):
        resolver.get_pdf_block_text(
            "PDF001", "2", 0, "B1"
        )


def test_pdf_revision_isolation(resolver):
    resolver.add_pdf_block(
        "PDF001", "2", 0, "B1",
        "The model was trained for 30 epochs.",
    )

    assert "20 epochs" in resolver.get_pdf_block_text(
        "PDF001", "1", 0, "B1"
    )

    assert "30 epochs" in resolver.get_pdf_block_text(
        "PDF001", "2", 0, "B1"
    )


def test_pdf_document_isolation(resolver):
    resolver.add_pdf_block(
        "PDF002", "1", 0, "B1",
        "Another document.",
    )

    assert resolver.get_pdf_block_text(
        "PDF002", "1", 0, "B1"
    ) == "Another document."

    assert "20 epochs" in resolver.get_pdf_block_text(
        "PDF001", "1", 0, "B1"
    )


def test_pdf_page_isolation(resolver):
    resolver.add_pdf_block(
        "PDF001", "1", 1, "B1",
        "Second page.",
    )

    assert resolver.get_pdf_block_text(
        "PDF001", "1", 1, "B1"
    ) == "Second page."


def test_duplicate_pdf_block(resolver):
    with pytest.raises(ValueError):
        resolver.add_pdf_block(
            "PDF001", "1", 0, "B1",
            "Replacement text.",
        )


@pytest.mark.parametrize(
    "page_index",
    [-1, True, "0"],
)
def test_invalid_page_index(resolver, page_index):
    with pytest.raises(ValueError):
        resolver.add_pdf_block(
            "PDF001", "1", page_index, "B1",
            "Text.",
        )


def test_empty_source_identifier(resolver):
    with pytest.raises(ValueError):
        resolver.add_pdf_block(
            "PDF001", "1", 0, "",
            "Text.",
        )


def test_nonstring_source_text(resolver):
    with pytest.raises(TypeError):
        resolver.add_pdf_block(
            "PDF001", "1", 1, "B9",
            123,
        )


def test_exact_whitespace_preservation(resolver):
    text = "  First line.\n\nSecond line.  \t"

    resolver.add_pdf_block(
        "PDF001", "1", 1, "B9", text
    )

    assert resolver.get_pdf_block_text(
        "PDF001", "1", 1, "B9"
    ) == text


def test_empty_source_text_preserved(resolver):
    resolver.add_pdf_block(
        "PDF001", "1", 1, "EMPTY", ""
    )

    assert resolver.get_pdf_block_text(
        "PDF001", "1", 1, "EMPTY"
    ) == ""


def test_benchmark_unit_lookup(resolver):
    resolver.add_benchmark_unit(
        "BENCH001", "1", "U1",
        "Original benchmark paragraph.",
    )

    assert resolver.get_benchmark_unit_text(
        "BENCH001", "1", "U1"
    ) == "Original benchmark paragraph."


def test_missing_benchmark_unit(resolver):
    with pytest.raises(KeyError):
        resolver.get_benchmark_unit_text(
            "BENCH001", "1", "U1"
        )


def test_duplicate_benchmark_unit(resolver):
    resolver.add_benchmark_unit(
        "BENCH001", "1", "U1", "Original."
    )

    with pytest.raises(ValueError):
        resolver.add_benchmark_unit(
            "BENCH001", "1", "U1", "Changed."
        )


def test_benchmark_revision_isolation(resolver):
    resolver.add_benchmark_unit(
        "BENCH001", "1", "U1", "Version one."
    )

    resolver.add_benchmark_unit(
        "BENCH001", "2", "U1", "Version two."
    )

    assert resolver.get_benchmark_unit_text(
        "BENCH001", "1", "U1"
    ) == "Version one."

    assert resolver.get_benchmark_unit_text(
        "BENCH001", "2", "U1"
    ) == "Version two."


# ==================================================
# Source resolution tests
# ==================================================

def test_resolve_pdf_span(
    pdf_document,
    pdf_span,
    resolver,
):
    text = resolve_source_span(
        pdf_document,
        pdf_span,
        resolver,
    )

    assert text == "20 epochs"


def test_span_out_of_bounds(
    pdf_document,
    pdf_span,
    resolver,
):
    pdf_span.char_end = 999

    with pytest.raises(
        SourceSpanValidationError,
        match="bounds",
    ):
        resolve_source_span(
            pdf_document,
            pdf_span,
            resolver,
        )


def test_unresolvable_span(
    pdf_document,
    pdf_span,
    resolver,
):
    pdf_span.block_id = "UNKNOWN"

    with pytest.raises(SourceSpanValidationError):
        resolve_source_span(
            pdf_document,
            pdf_span,
            resolver,
        )


def test_resolve_wrong_revision(
    pdf_document,
    pdf_span,
    resolver,
):
    pdf_document.version = "2"

    with pytest.raises(SourceSpanValidationError):
        resolve_source_span(
            pdf_document,
            pdf_span,
            resolver,
        )


def test_resolve_benchmark_span(
    pdf_document,
    resolver,
):
    document = replace(
        pdf_document,
        document_id="BENCH001",
        source_type=SourceType.BENCHMARK,
        page_count=None,
    )

    resolver.add_benchmark_unit(
        "BENCH001", "1", "U1",
        "The accuracy was 92%.",
    )

    span = BenchmarkSourceSpan(
        source_unit_id="U1",
        char_start=17,
        char_end=20,
    )

    assert resolve_source_span(
        document,
        span,
        resolver,
    ) == "92%"


# ==================================================
# Passage provenance tests
# ==================================================

def test_single_span_reconstruction(
    pdf_document,
    pdf_passage,
    resolver,
):
    assert reconstruct_passage_text(
        pdf_passage,
        pdf_document,
        resolver,
    ) == pdf_passage.original_text


def test_valid_passage_provenance(
    pdf_document,
    pdf_passage,
    resolver,
):
    validate_passage_provenance(
        pdf_passage,
        pdf_document,
        resolver,
    )


def test_evidence_text_mismatch(
    pdf_document,
    pdf_passage,
    resolver,
):
    pdf_passage.original_text = "30 epochs"

    with pytest.raises(
        PassageValidationError,
        match="reconstruction mismatch",
    ):
        validate_passage_provenance(
            pdf_passage,
            pdf_document,
            resolver,
        )


def test_passage_document_mismatch(
    pdf_document,
    pdf_passage,
    resolver,
):
    pdf_passage.document_id = "OTHER"

    with pytest.raises(PassageValidationError):
        reconstruct_passage_text(
            pdf_passage,
            pdf_document,
            resolver,
        )


def test_missing_source_spans(
    pdf_document,
    pdf_passage,
    resolver,
):
    pdf_passage.source_spans = []

    with pytest.raises(PassageValidationError):
        reconstruct_passage_text(
            pdf_passage,
            pdf_document,
            resolver,
        )


def test_multiple_source_regions(
    pdf_document,
    pdf_passage,
    resolver,
):
    resolver.add_pdf_block(
        "PDF001", "1", 1, "B3",
        " with 92% accuracy.",
    )

    pdf_passage.source_spans.append(
        PDFSourceSpan(
            page_index=1,
            block_id="B3",
            char_start=0,
            char_end=len(" with 92% accuracy."),
            bbox=(15.0, 30.0, 150.0, 45.0),
            extraction_method="ocr",
        )
    )

    pdf_passage.original_text = (
        "20 epochs with 92% accuracy."
    )

    validate_passage_provenance(
        pdf_passage,
        pdf_document,
        resolver,
    )


def test_no_implicit_separator(
    pdf_document,
    pdf_passage,
    resolver,
):
    pdf_passage.source_spans.append(
        PDFSourceSpan(
            page_index=0,
            block_id="B2",
            char_start=0,
            char_end=8,
        )
    )

    assert reconstruct_passage_text(
        pdf_passage,
        pdf_document,
        resolver,
    ) == "20 epochsAccuracy"


def test_span_order_is_preserved(
    pdf_document,
    pdf_passage,
    resolver,
):
    pdf_passage.source_spans.insert(
        0,
        PDFSourceSpan(
            page_index=0,
            block_id="B2",
            char_start=0,
            char_end=8,
        )
    )

    assert reconstruct_passage_text(
        pdf_passage,
        pdf_document,
        resolver,
    ) == "Accuracy20 epochs"


# ==================================================
# Shared fixture integration
# ==================================================

def test_synthetic_index_provenance(
    synthetic_data,
    synthetic_source_units,
):
    document = synthetic_data["document"]

    resolver = InMemorySourceTextResolver()

    for unit_id, text in (
        synthetic_source_units.items()
    ):
        resolver.add_benchmark_unit(
            document.document_id,
            document.version,
            unit_id,
            text,
        )

    validate_index_provenance(
        document,
        synthetic_data["passages"],
        resolver,
    )


def test_corrupted_synthetic_evidence_rejected(
    synthetic_data,
    synthetic_source_units,
):
    document = synthetic_data["document"]

    resolver = InMemorySourceTextResolver()

    for unit_id, text in (
        synthetic_source_units.items()
    ):
        resolver.add_benchmark_unit(
            document.document_id,
            document.version,
            unit_id,
            text,
        )

    synthetic_data["passages"][
        "P2"
    ].original_text = "99% accuracy"

    with pytest.raises(PassageValidationError):
        validate_index_provenance(
            document,
            synthetic_data["passages"],
            resolver,
        )


def test_provenance_mapping_key_mismatch(
    pdf_document,
    pdf_passage,
    resolver,
):
    with pytest.raises(PassageValidationError):
        validate_index_provenance(
            pdf_document,
            {"WRONG": pdf_passage},
            resolver,
        )


def test_existing_synthetic_json_round_trip(
    synthetic_data,
):
    restored = index_from_json(
        index_to_json(**synthetic_data)
    )

    assert restored == synthetic_data
