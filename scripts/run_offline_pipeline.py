
"""Run the EcoRag offline pipeline on a real research PDF."""

import argparse
import json
import sys
from pathlib import Path

# Ensure the repository root is available for package imports.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ecorag.core.schemas import EmbeddingConfig
from ecorag.offline.pipeline import OfflinePipeline
from ecorag.storage.index_bundle import save_index_bundle


class DemoLLM:
    """Deterministic demonstration LLM."""

    def generate(self, prompt, max_tokens=1200):
        return json.dumps({
            "summary": (
                "This document section contains research content "
                "and supporting technical evidence. "
                "This is demonstration output, not real LLM analysis."
            ),
            "key_points": [
                "Research content",
                "Technical evidence",
                "Supporting information",
            ],
        })


class DemoEmbeddingModel:
    """Deterministic normalized demonstration embedding model."""

    def __init__(self):
        self._config = EmbeddingConfig(
            model_name="ecorag-demo-embedding",
            model_revision="1.0",
            dimension=3,
            normalized=True,
            representation_version="ecorag-node-semantic-v2-title-path",
        )

    @property
    def config(self):
        return self._config

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]


def main():

    parser = argparse.ArgumentParser(
        description="Run EcoRag offline PDF indexing."
    )

    parser.add_argument(
        "--pdf",
        default="data/raw/2401.18059v1.pdf",
    )

    parser.add_argument(
        "--document-id",
        default="ECORAG_RESEARCH_001",
    )

    parser.add_argument(
        "--version",
        default="1",
    )

    parser.add_argument(
        "--output",
        default="data/indexed/2401.18059v1",
    )

    args = parser.parse_args()

    pdf_path = (PROJECT_ROOT / args.pdf).resolve()
    output_path = (PROJECT_ROOT / args.output).resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Choose another output directory."
        )

    print("=" * 65)
    print("ECORAG - REAL RESEARCH PAPER INDEXING")
    print("=" * 65)

    print("\nPDF:", pdf_path)
    print("Output:", output_path)

    pipeline = OfflinePipeline(
        llm=DemoLLM(),
        embedding_model=DemoEmbeddingModel(),
        passage_max_chars=1200,
        recursive_max_chars=1200,
        embedding_batch_size=8,
    )

    print("\n[1/3] Processing PDF...")

    result = pipeline.process_pdf(
        pdf_path=pdf_path,
        document_id=args.document_id,
        document_version=args.version,
    )

    print("\n[2/3] Publishing validated index bundle...")

    bundle = save_index_bundle(
        index=result.index,
        document_id=args.document_id,
        extraction=result.extraction,
        output_directory=output_path,
    )

    print("\n[3/3] Bundle publication verified.")

    print("\n" + "=" * 65)
    print("ECORAG INDEXING REPORT")
    print("=" * 65)

    print("Document ID:", result.document.document_id)
    print("Document version:", result.document.version)
    print("Document title:", result.document.title)
    print("SHA-256:", result.document.content_hash)

    print("\nPDF extraction:")
    print("Pages:", result.extraction.page_count)
    print("Text blocks:", len(result.extraction.text_blocks))

    print("\nDocument structure:")
    print("Structure case:", result.assessment.structure_case.value)
    print("ToC entries:", len(result.assessment.toc_entries))
    print("Heading candidates:", len(result.assessment.heading_candidates))
    print("Rationale:", result.assessment.rationale)

    print("\nHierarchy:")
    print("Initial nodes:", result.hierarchy.node_count)
    print("Final nodes:", result.node_count)
    print("Recursive split sections:", result.recursive_split.split_section_count)

    print("\nEvidence:")
    print("Passages:", result.passage_count)

    print("\nSemantic enrichment:")
    print("Enriched nodes:", result.enrichment.enriched_count)

    print("\nEmbeddings:")
    print("Embedding count:", result.embedding_count)
    print("Embedding dimension:", result.embeddings.model_config.dimension)
    print("Model:", result.embeddings.model_config.model_name)

    print("\nPersistent bundle:")
    print("Directory:", bundle.directory)
    print("Index:", bundle.directory / "index.json")
    print("Source text:", bundle.directory / "source_text.json")

    print("\n" + "=" * 65)
    print("OFFLINE PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
