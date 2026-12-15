
"""Controlled real-model Case C demonstration for EcoRag.

Compare flat and semantically induced document hierarchies
using the same original PDF and model configuration.

This experiment does not modify existing QASPER bundles.
"""

import argparse
import hashlib
import json
import sys
import time

from dataclasses import asdict
from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from run_real_model_smoke_test import (
    build_models,
    verify_model_availability,
    LLM_MODEL,
    LLM_REVISION,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    EMBEDDING_DIMENSION,
)

from ecorag.core.schemas import StructureCase

from ecorag.core.validation import (
    validate_embedding,
    validate_index_provenance,
)

from ecorag.offline.pdf_extractor import PDFExtractor

from ecorag.offline.structure_detector import (
    assess_document_structure,
)

from ecorag.offline.semantic_segmenter import (
    SemanticSegmenter,
    cosine_similarity,
)

from ecorag.offline.pipeline import OfflinePipeline

from ecorag.offline.embedding_builder import (
    NODE_REPRESENTATION_VERSION,
)

from ecorag.storage.index_bundle import (
    save_index_bundle,
    load_index_bundle,
)


DOCUMENT_ID = "ECORAG_CASE_C_DEMO"

DOCUMENT_VERSION = "1"

DOCUMENT_TITLE = "Multidisciplinary Research Notes"

EXPECTED_BOUNDARIES = [3, 6]


# --------------------------------------------------
# Controlled source content
# --------------------------------------------------

TOPICS = [
    (
        "Machine learning",
        [
            (
                "Machine learning algorithms use training datasets "
                "to estimate model parameters and improve predictive "
                "performance on previously unseen examples."
            ),
            (
                "Machine learning classifiers learn patterns from "
                "labelled training examples, while validation datasets "
                "help researchers evaluate predictive accuracy."
            ),
            (
                "Machine learning model evaluation measures "
                "classification accuracy, precision and recall to "
                "identify generalization errors on test datasets."
            ),
        ],
    ),
    (
        "Marine ecology",
        [
            (
                "Marine ecology investigates coral reef ecosystems "
                "and the relationships between ocean organisms, "
                "seawater conditions and biological diversity."
            ),
            (
                "Marine ecology surveys measure coral reef health "
                "by recording fish populations, coral coverage and "
                "changes in underwater biological communities."
            ),
            (
                "Marine ecology conservation protects coral reefs "
                "from ocean warming, pollution and habitat degradation "
                "to maintain marine biodiversity."
            ),
        ],
    ),
    (
        "Solar energy",
        [
            (
                "Solar energy systems use photovoltaic panels "
                "to convert incoming sunlight into electrical "
                "energy through semiconductor materials."
            ),
            (
                "Solar energy production depends on photovoltaic "
                "panel efficiency, solar radiation intensity and "
                "the orientation of installed modules."
            ),
            (
                "Solar energy installations combine photovoltaic "
                "modules, electrical inverters and battery storage "
                "to provide renewable electricity."
            ),
        ],
    ),
]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# --------------------------------------------------
# PDF generation
# --------------------------------------------------

def create_demo_pdf(path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():
        raise FileExistsError(path)

    pdf = pymupdf.open()

    expected_texts = []
    expected_topics = []

    try:

        pdf.set_metadata(
            {"title": DOCUMENT_TITLE}
        )

        for topic, paragraphs in TOPICS:

            for paragraph in paragraphs:

                # One original block per page.
                # Wide pages prevent unintended line wrapping.
                page = pdf.new_page(
                    width=1400,
                    height=400,
                )

                page.insert_text(
                    (72, 120),
                    paragraph,
                    fontname="helv",
                    fontsize=11,
                )

                expected_texts.append(paragraph)
                expected_topics.append(topic)

        pdf.save(path)

    finally:
        pdf.close()

    return expected_texts, expected_topics


# --------------------------------------------------
# Record actual segmentation inputs
# --------------------------------------------------

class RecordingSegmenter(SemanticSegmenter):

    def __init__(self):

        super().__init__(
            similarity_threshold=0.55,
            min_blocks=2,
            max_blocks=12,
            short_block_chars=80,
        )

        self.texts = []
        self.vectors = []
        self.segments = ()

    def segment(self, texts, embeddings):

        self.texts = list(texts)

        self.vectors = [
            list(vector)
            for vector in embeddings
        ]

        self.segments = super().segment(
            texts,
            embeddings,
        )

        return self.segments


# --------------------------------------------------
# Segmentation evaluation
# --------------------------------------------------

def evaluate_boundaries(
    recorder,
    expected_topics,
):

    detected = [
        segment.start_index
        for segment in recorder.segments
        if segment.start_index > 0
    ]

    expected_set = set(EXPECTED_BOUNDARIES)
    detected_set = set(detected)

    true_positive = len(
        expected_set & detected_set
    )

    precision = (
        true_positive / len(detected_set)
        if detected_set
        else 0.0
    )

    recall = (
        true_positive / len(expected_set)
        if expected_set
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall
        else 0.0
    )

    adjacent_similarities = []

    for index in range(
        1,
        len(recorder.vectors),
    ):

        similarity = cosine_similarity(
            recorder.vectors[index - 1],
            recorder.vectors[index],
        )

        adjacent_similarities.append(
            {
                "boundary_after_block": index,
                "similarity": similarity,
                "expected_boundary": (
                    index in expected_set
                ),
                "detected_boundary": (
                    index in detected_set
                ),
                "previous_topic": (
                    expected_topics[index - 1]
                ),
                "next_topic": (
                    expected_topics[index]
                ),
            }
        )

    section_membership = []

    for number, segment in enumerate(
        recorder.segments,
        start=1,
    ):

        section_membership.append(
            {
                "section_number": number,
                "start_index": segment.start_index,
                "end_index": segment.end_index,
                "block_count": segment.block_count,
                "boundary_similarity": (
                    segment.boundary_similarity
                ),
                "topics": expected_topics[
                    segment.start_index:
                    segment.end_index
                ],
            }
        )

    return {
        "expected_boundaries": EXPECTED_BOUNDARIES,
        "detected_boundaries": detected,
        "expected_section_count": 3,
        "detected_section_count": len(
            recorder.segments
        ),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "exact_boundary_match": (
            expected_set == detected_set
        ),
        "adjacent_similarities": (
            adjacent_similarities
        ),
        "section_membership": section_membership,
    }


# --------------------------------------------------
# Index and provenance validation
# --------------------------------------------------

def validate_result(result):

    document_id = result.document.document_id

    config = result.index.get_embedding_config(
        document_id
    )

    require(
        config.model_name == EMBEDDING_MODEL,
        "Embedding model mismatch.",
    )

    require(
        config.model_revision == EMBEDDING_REVISION,
        "Embedding revision mismatch.",
    )

    require(
        config.dimension == EMBEDDING_DIMENSION,
        "Embedding dimension mismatch.",
    )

    require(
        config.normalized,
        "Embeddings must be normalized.",
    )

    require(
        config.representation_version
        == NODE_REPRESENTATION_VERSION,
        "Representation mismatch.",
    )

    nodes = list(
        result.index.iter_nodes(document_id)
    )

    require(
        len(nodes) == result.node_count,
        "Node count mismatch.",
    )

    require(
        result.embedding_count == result.node_count,
        "Incomplete embedding coverage.",
    )

    require(
        result.enrichment.enriched_count
        == result.node_count,
        "Incomplete semantic enrichment.",
    )

    for node in nodes:

        vector = result.index.get_embedding(
            node.node_id
        )

        validate_embedding(
            vector,
            config,
        )

        passages = (
            result.index.get_passages_for_node(
                node.node_id
            )
        )

        require(
            bool(passages) == node.is_leaf,
            f"Invalid evidence ownership: {node.node_id}",
        )

    exported = result.index.export_document(
        document_id
    )

    validate_index_provenance(
        document=exported["document"],
        passages=exported["passages"],
        resolver=result.source_resolver,
    )

    for block in result.extraction.text_blocks:

        restored = (
            result.source_resolver.get_pdf_block_text(
                document_id,
                result.document.version,
                block.page_index,
                block.block_id,
            )
        )

        require(
            restored == block.original_text,
            f"Source text changed: {block.block_id}",
        )

    return config


def evidence_signature(result):

    passages = sorted(
        result.recursive_split.passages,
        key=lambda passage: passage.order_index,
    )

    # Compare evidence and source locations, not hierarchy
    # identifiers, which can legitimately differ.
    return [
        {
            "original_text": passage.original_text,
            "source_spans": [
                asdict(span)
                for span in passage.source_spans
            ],
        }
        for passage in passages
    ]


def persist_and_reload(
    result,
    directory,
    config,
):

    save_index_bundle(
        index=result.index,
        document_id=result.document.document_id,
        extraction=result.extraction,
        output_directory=directory,
    )

    restored = load_index_bundle(
        directory
    )

    exported = restored.index.export_document(
        restored.document_id
    )

    validate_index_provenance(
        document=exported["document"],
        passages=exported["passages"],
        resolver=restored.resolver,
    )

    restored_config = (
        restored.index.get_embedding_config(
            restored.document_id
        )
    )

    require(
        restored_config == config,
        "Embedding configuration changed after reload.",
    )

    nodes = list(
        restored.index.iter_nodes(
            restored.document_id
        )
    )

    require(
        len(nodes) == result.node_count,
        "Reloaded node count mismatch.",
    )

    for node in nodes:

        validate_embedding(
            restored.index.get_embedding(
                node.node_id
            ),
            restored_config,
        )

    for block in result.extraction.text_blocks:

        text = restored.resolver.get_pdf_block_text(
            restored.document_id,
            restored.document_version,
            block.page_index,
            block.block_id,
        )

        require(
            text == block.original_text,
            "Reloaded source text mismatch.",
        )

    return {
        "index_sha256": sha256_file(
            directory / "index.json"
        ),
        "source_text_sha256": sha256_file(
            directory / "source_text.json"
        ),
        "reload_verified": True,
        "provenance_verified": True,
    }


# --------------------------------------------------
# Pipeline execution
# --------------------------------------------------

def run_configuration(
    name,
    enabled,
    llm,
    embedding_model,
    pdf_path,
    output,
    recorder,
):

    print("\n" + "=" * 65)
    print("CONFIGURATION:", name)
    print("=" * 65)

    pipeline = OfflinePipeline(
        llm=llm,
        embedding_model=embedding_model,
        passage_max_chars=600,
        recursive_max_chars=600,
        embedding_batch_size=2,
        enrichment_max_tokens=600,
        enable_case_c_induction=enabled,
        semantic_segmenter=recorder,
    )

    start = time.perf_counter()

    result = pipeline.process_pdf(
        pdf_path=pdf_path,
        document_id=DOCUMENT_ID,
        document_version=DOCUMENT_VERSION,
        title=DOCUMENT_TITLE,
    )

    indexing_seconds = (
        time.perf_counter() - start
    )

    require(
        result.assessment.structure_case
        == StructureCase.C,
        "Expected a Case C document.",
    )

    config = validate_result(result)

    bundle_info = persist_and_reload(
        result,
        output / name,
        config,
    )

    nodes = list(
        result.index.iter_nodes(
            DOCUMENT_ID
        )
    )

    root = next(
        node
        for node in nodes
        if node.node_id == result.document.root_id
    )

    lookup = {
        node.node_id: node
        for node in nodes
    }

    inferred_sections = []

    for child_id in root.children_ids:

        child = lookup[child_id]

        if not child.is_leaf:

            inferred_sections.append(
                {
                    "node_id": child.node_id,
                    "title": child.local_title,
                    "summary": child.summary,
                    "key_points": child.key_points,
                    "child_count": len(
                        child.children_ids
                    ),
                    "metadata": child.metadata,
                }
            )

    metrics = {
        "configuration": name,
        "case_c_enabled": enabled,
        "structure_case": (
            result.assessment.structure_case.value
        ),
        "page_count": (
            result.extraction.page_count
        ),
        "source_block_count": len(
            result.extraction.text_blocks
        ),
        "node_count": result.node_count,
        "leaf_count": sum(
            node.is_leaf
            for node in nodes
        ),
        "passage_count": result.passage_count,
        "embedding_count": result.embedding_count,
        "enriched_node_count": (
            result.enrichment.enriched_count
        ),
        "llm_call_count": (
            result.enrichment.llm_call_count
        ),
        "retry_count": (
            result.enrichment.retry_count
        ),
        "indexing_seconds": round(
            indexing_seconds,
            3,
        ),
        "inferred_section_count": len(
            inferred_sections
        ),
        "inferred_sections": inferred_sections,
        "root_summary": root.summary,
        "embedding_coverage_verified": True,
        "source_preservation_verified": True,
        "leaf_ownership_verified": True,
        "bundle": bundle_info,
    }

    print("Nodes:", metrics["node_count"])
    print("Leaves:", metrics["leaf_count"])
    print("Passages:", metrics["passage_count"])
    print(
        "Inferred sections:",
        metrics["inferred_section_count"],
    )
    print("LLM calls:", metrics["llm_call_count"])
    print("Retries:", metrics["retry_count"])
    print(
        "Indexing seconds:",
        metrics["indexing_seconds"],
    )
    print("Bundle reload: VERIFIED")
    print("Provenance: VERIFIED")

    return result, metrics


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Controlled real-model Case C experiment."
        )
    )

    parser.add_argument(
        "--output",
        default="data/experiments/case_c_real_model_001",
    )

    args = parser.parse_args()

    output = (
        PROJECT_ROOT / args.output
    ).resolve()

    if output.exists():

        raise FileExistsError(
            f"Experiment directory already exists: {output}"
        )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    pdf_path = output / "case_c_demo.pdf"

    expected_texts, expected_topics = (
        create_demo_pdf(pdf_path)
    )

    print("=" * 65)
    print("ECORAG CASE C REAL-MODEL DEMONSTRATION")
    print("=" * 65)

    # Verify the controlled document before using the GPU.
    extraction = PDFExtractor().extract(
        pdf_path
    )

    assessment = assess_document_structure(
        pdf_path,
        extraction,
    )

    require(
        assessment.structure_case == StructureCase.C,
        "Synthetic PDF was not classified as Case C.",
    )

    extracted_texts = [
        block.original_text.strip()
        for block in extraction.text_blocks
    ]

    require(
        extracted_texts == expected_texts,
        "PDF extraction changed the controlled source blocks.",
    )

    require(
        len(extracted_texts) == 9,
        "Expected exactly nine original blocks.",
    )

    print("PDF structure: CASE C VERIFIED")
    print("Source blocks: 9 VERIFIED")
    print("Expected boundaries:", EXPECTED_BOUNDARIES)

    llm, embedding_model = build_models()

    verify_model_availability(
        llm,
        embedding_model,
    )

    recorder = RecordingSegmenter()

    flat_result, flat_metrics = run_configuration(
        name="flat",
        enabled=False,
        llm=llm,
        embedding_model=embedding_model,
        pdf_path=pdf_path,
        output=output,
        recorder=recorder,
    )

    write_json(
        output / "flat_metrics.json",
        flat_metrics,
    )

    require(
        not recorder.segments,
        "Disabled Case C unexpectedly ran segmentation.",
    )

    induced_result, induced_metrics = (
        run_configuration(
            name="induced",
            enabled=True,
            llm=llm,
            embedding_model=embedding_model,
            pdf_path=pdf_path,
            output=output,
            recorder=recorder,
        )
    )

    write_json(
        output / "induced_metrics.json",
        induced_metrics,
    )

    require(
        len(recorder.vectors) == 9,
        "Missing segmentation embeddings.",
    )

    require(
        [
            text.strip()
            for text in recorder.texts
        ] == expected_texts,
        "Segmentation input differs from source.",
    )

    require(
        flat_metrics["node_count"] == 10,
        "Unexpected flat hierarchy size.",
    )

    require(
        flat_metrics["inferred_section_count"] == 0,
        "Flat hierarchy contains inferred sections.",
    )

    require(
        induced_metrics["inferred_section_count"]
        == len(recorder.segments),
        "Induced hierarchy does not match segmentation.",
    )

    require(
        induced_metrics["node_count"]
        == 10 + len(recorder.segments),
        "Unexpected induced hierarchy size.",
    )

    require(
        flat_result.document.content_hash
        == induced_result.document.content_hash,
        "Configurations used different source documents.",
    )

    require(
        evidence_signature(flat_result)
        == evidence_signature(induced_result),
        "Original evidence differs between configurations.",
    )

    require(
        flat_metrics["leaf_count"]
        == induced_metrics["leaf_count"]
        == 9,
        "Original evidence leaf count changed.",
    )

    boundary_metrics = evaluate_boundaries(
        recorder,
        expected_topics,
    )

    report = {
        "experiment": "case_c_real_model_001",
        "purpose": "controlled_engineering_validation",
        "document_id": DOCUMENT_ID,
        "document_version": DOCUMENT_VERSION,
        "pdf_sha256": sha256_file(pdf_path),
        "model_configuration": {
            "llm": LLM_MODEL,
            "expected_llm_revision": LLM_REVISION,
            "embedding_model": EMBEDDING_MODEL,
            "expected_embedding_revision": (
                EMBEDDING_REVISION
            ),
            "embedding_dimension": EMBEDDING_DIMENSION,
            "representation_version": (
                NODE_REPRESENTATION_VERSION
            ),
        },
        "segmentation_configuration": {
            "similarity_threshold": 0.55,
            "min_blocks": 2,
            "max_blocks": 12,
            "short_block_chars": 80,
        },
        "flat": flat_metrics,
        "induced": induced_metrics,
        "boundary_evaluation": boundary_metrics,
        "original_evidence_identical": True,
        "total_llm_calls": (
            flat_metrics["llm_call_count"]
            + induced_metrics["llm_call_count"]
        ),
        "total_retries": (
            flat_metrics["retry_count"]
            + induced_metrics["retry_count"]
        ),
        "total_indexing_seconds": round(
            flat_metrics["indexing_seconds"]
            + induced_metrics["indexing_seconds"],
            3,
        ),
        "limitations": [
            "Synthetic document with distinct topics.",
            "Only nine source blocks.",
            "No downstream QA effectiveness evaluation.",
            "Model names verified by API preflight.",
            "Model digests recorded as expected identities.",
            "Thresholds are provisional.",
        ],
    }

    report_path = output / "experiment_report.json"

    write_json(
        report_path,
        report,
    )

    print("\n" + "=" * 65)
    print("CASE C SEMANTIC BOUNDARY RESULTS")
    print("=" * 65)

    for item in boundary_metrics[
        "adjacent_similarities"
    ]:

        print(
            f"After block "
            f"{item['boundary_after_block']}: "
            f"similarity={item['similarity']:.4f} | "
            f"expected={item['expected_boundary']} | "
            f"detected={item['detected_boundary']}"
        )

    print(
        "\nExpected boundaries:",
        boundary_metrics["expected_boundaries"],
    )

    print(
        "Detected boundaries:",
        boundary_metrics["detected_boundaries"],
    )

    print(
        "Boundary precision:",
        f"{boundary_metrics['boundary_precision']:.2%}",
    )

    print(
        "Boundary recall:",
        f"{boundary_metrics['boundary_recall']:.2%}",
    )

    print(
        "Boundary F1:",
        f"{boundary_metrics['boundary_f1']:.2%}",
    )

    print(
        "Exact boundary match:",
        boundary_metrics["exact_boundary_match"],
    )

    print("\nOriginal evidence: IDENTICAL")
    print("Both bundles: VERIFIED")
    print("Total LLM calls:", report["total_llm_calls"])
    print("Total retries:", report["total_retries"])

    print(
        "Total indexing seconds:",
        report["total_indexing_seconds"],
    )

    print("Report:", report_path)

    print("\nCASE C ENGINEERING EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
