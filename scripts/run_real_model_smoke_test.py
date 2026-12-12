
"""Run a small EcoRag PDF through actual Qwen and BGE-M3 models.

This script:
1. Creates a small research-style PDF if no PDF is supplied.
2. Verifies both model endpoints.
3. Runs the complete offline pipeline.
4. Generates real 1024-dimensional BGE-M3 embeddings.
5. Publishes and reloads a validated index bundle.
6. Verifies embedding coverage and source provenance.

It does not overwrite existing index bundles.
"""

import argparse
import math
import sys
from pathlib import Path

import pymupdf

# Ensure the repository root is available for imports.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ecorag.core.validation import (
    validate_embedding,
    validate_index_provenance,
)

from ecorag.models.llm_client import (
    OpenAICompatibleLLM,
)

from ecorag.models.embedding_client import (
    OpenAICompatibleEmbeddingModel,
)

from ecorag.offline.embedding_builder import (
    NODE_REPRESENTATION_VERSION,
)

from ecorag.offline.pipeline import (
    OfflinePipeline,
)

from ecorag.storage.index_bundle import (
    save_index_bundle,
    load_index_bundle,
)


# --------------------------------------------------
# Verified model identities
# --------------------------------------------------

LLM_MODEL = "qwen2.5:3b"

LLM_REVISION = (
    "357c53fb659c5076de1d65ccb0b397446227b71"
    "a42be9d1603d46168015c9e4b"
)

EMBEDDING_MODEL = "bge-m3:latest"

EMBEDDING_REVISION = (
    "7907646426070047a77226ac3e684fbbe8410524"
    "f7b4a74d02837e43f2146bab"
)

EMBEDDING_DIMENSION = 1024


# --------------------------------------------------
# Small PDF fixture
# --------------------------------------------------

def create_smoke_test_pdf(path: Path) -> Path:
    """Create a small, readable two-page research PDF."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():
        return path

    document = pymupdf.open()

    pages = [
        {
            "heading": "1. Introduction",
            "body": (
                "Hierarchical Retrieval-Augmented Generation "
                "organizes long documents into multiple levels "
                "of a document hierarchy. This structure allows "
                "a retrieval system to identify relevant sections "
                "before examining their original evidence. "
                "Preserving source provenance is important because "
                "generated summaries must remain traceable to "
                "the original document."
            ),
        },
        {
            "heading": "2. Methodology",
            "body": (
                "The proposed research methodology combines "
                "document structure detection, hierarchical "
                "index construction and semantic representations. "
                "Original evidence passages retain their source "
                "locations and character offsets. Each hierarchy "
                "node receives an embedding generated from its "
                "complete title path, knowledge points and summary. "
                "Evidence completeness can subsequently be assessed "
                "at the requirement level."
            ),
        },
    ]

    try:
        for item in pages:
            page = document.new_page()

            page.insert_text(
                (72, 80),
                item["heading"],
                fontname="hebo",
                fontsize=18,
            )

            page.insert_textbox(
                (72, 120, 520, 450),
                item["body"],
                fontsize=11,
                lineheight=1.5,
            )

        document.save(path)

    finally:
        document.close()

    return path


# --------------------------------------------------
# Model construction
# --------------------------------------------------

def build_models():
    """Construct the actual remote Qwen and BGE-M3 clients."""

    llm = OpenAICompatibleLLM(
        model_name=LLM_MODEL,
        temperature=0.1,
        timeout=180.0,
    )

    embedding_model = OpenAICompatibleEmbeddingModel(
        model_name=EMBEDDING_MODEL,
        model_revision=EMBEDDING_REVISION,
        dimension=EMBEDDING_DIMENSION,
        batch_size=2,
        normalize=True,
    )

    if (
        embedding_model.config.representation_version
        != NODE_REPRESENTATION_VERSION
    ):
        raise RuntimeError(
            "Embedding representation version mismatch."
        )

    return llm, embedding_model


# --------------------------------------------------
# Endpoint preflight
# --------------------------------------------------

def verify_model_availability(llm, embedding_model):
    """Verify the configured models are visible to the API."""

    llm_models = {
        item.id
        for item in llm.client.models.list().data
    }

    embedding_models = {
        item.id
        for item in embedding_model.client.models.list().data
    }

    if LLM_MODEL not in llm_models:
        raise RuntimeError(
            f"LLM model unavailable: {LLM_MODEL}"
        )

    if EMBEDDING_MODEL not in embedding_models:
        raise RuntimeError(
            f"Embedding model unavailable: {EMBEDDING_MODEL}"
        )

    print("Qwen model availability: VERIFIED")
    print("BGE-M3 model availability: VERIFIED")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Run a real-model EcoRag smoke test."
    )

    parser.add_argument(
        "--pdf",
        default=None,
        help="Optional existing small PDF.",
    )

    parser.add_argument(
        "--output",
        default="data/indexed/real_model_smoke_test_v2",
        help="New output bundle directory.",
    )

    args = parser.parse_args()

    pdf_path = (
        Path(args.pdf).expanduser().resolve()
        if args.pdf
        else (
            PROJECT_ROOT
            / "data"
            / "raw"
            / "real_model_smoke_test.pdf"
        )
    )

    output_path = (
        PROJECT_ROOT / args.output
    ).resolve()

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Choose a new output directory."
        )

    print("=" * 65)
    print("ECORAG - REAL MODEL SMOKE TEST")
    print("=" * 65)

    # Step 1: Prepare a small PDF.
    if args.pdf:
        if not pdf_path.is_file():
            raise FileNotFoundError(pdf_path)
    else:
        create_smoke_test_pdf(pdf_path)

    print("\nPDF:", pdf_path)
    print("Output:", output_path)

    # Step 2: Construct actual model clients.
    print("\n[1/5] Connecting to actual models...")

    llm, embedding_model = build_models()

    verify_model_availability(
        llm,
        embedding_model,
    )

    # Step 3: Run the complete offline pipeline.
    print("\n[2/5] Running offline PDF pipeline...")

    pipeline = OfflinePipeline(
        llm=llm,
        embedding_model=embedding_model,
        passage_max_chars=600,
        recursive_max_chars=600,
        embedding_batch_size=2,
        enrichment_max_tokens=600,
    )

    result = pipeline.process_pdf(
        pdf_path=pdf_path,
        document_id="ECORAG_REAL_MODEL_TEST",
        document_version="1",
    )

    # Step 4: Validate the generated embeddings.
    print("\n[3/5] Validating actual embeddings...")

    config = result.index.get_embedding_config(
        result.document.document_id
    )

    if config.model_name != EMBEDDING_MODEL:
        raise RuntimeError(
            "Stored embedding model identity mismatch."
        )

    if config.model_revision != EMBEDDING_REVISION:
        raise RuntimeError(
            "Stored embedding model revision mismatch."
        )

    if config.dimension != EMBEDDING_DIMENSION:
        raise RuntimeError(
            "Stored embedding dimension mismatch."
        )

    if not config.normalized:
        raise RuntimeError(
            "Stored embedding configuration is not normalized."
        )

    if (
        config.representation_version
        != NODE_REPRESENTATION_VERSION
    ):
        raise RuntimeError(
            "Stored representation version mismatch."
        )

    nodes = list(
        result.index.iter_nodes(
            result.document.document_id
        )
    )

    if len(nodes) != result.node_count:
        raise RuntimeError(
            "Node count mismatch."
        )

    for node in nodes:

        vector = result.index.get_embedding(
            node.node_id
        )

        validate_embedding(
            vector,
            config,
        )

    # Verify leaf evidence ownership.
    leaf_count = 0

    for node in nodes:

        passages = result.index.get_passages_for_node(
            node.node_id
        )

        if node.is_leaf:
            leaf_count += 1

            if not passages:
                raise RuntimeError(
                    f"Leaf has no evidence: {node.node_id}"
                )

        elif passages:
            raise RuntimeError(
                f"Internal node owns passages: {node.node_id}"
            )

    if leaf_count == 0:
        raise RuntimeError(
            "No finalized evidence leaves found."
        )

    print("Embedding coverage: VERIFIED")
    print("Embedding dimensions: 1024")
    print("L2 normalization: VERIFIED")
    print("Representation version: VERIFIED")
    print("Leaf evidence ownership: VERIFIED")

    # Step 5: Publish the persistent bundle.
    print("\n[4/5] Publishing index bundle...")

    bundle = save_index_bundle(
        index=result.index,
        document_id=result.document.document_id,
        extraction=result.extraction,
        output_directory=output_path,
    )

    # Independently reload the published bundle.
    print("\n[5/5] Reloading and verifying published bundle...")

    reloaded = load_index_bundle(
        output_path
    )

    reloaded_data = reloaded.index.export_document(
        reloaded.document_id
    )

    validate_index_provenance(
        document=reloaded_data["document"],
        passages=reloaded_data["passages"],
        resolver=reloaded.resolver,
    )

    reloaded_config = reloaded.index.get_embedding_config(
        reloaded.document_id
    )

    if reloaded_config != config:
        raise RuntimeError(
            "Embedding configuration changed after reload."
        )

    for node in reloaded.index.iter_nodes(
        reloaded.document_id
    ):
        vector = reloaded.index.get_embedding(
            node.node_id
        )

        validate_embedding(
            vector,
            reloaded_config,
        )

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("ECORAG REAL-MODEL INDEXING REPORT")
    print("=" * 65)

    print("Document:", result.document.title)
    print("Pages:", result.extraction.page_count)
    print("Text blocks:", len(result.extraction.text_blocks))

    print("\nHierarchy:")
    print("Nodes:", result.node_count)
    print("Leaves:", leaf_count)

    print("\nEvidence:")
    print("Passages:", result.passage_count)

    print("\nSemantic enrichment:")
    print("Enriched nodes:", result.enrichment.enriched_count)
    print("LLM:", LLM_MODEL)
    print("LLM revision:", LLM_REVISION)

    print("\nEmbeddings:")
    print("Model:", config.model_name)
    print("Revision:", config.model_revision)
    print("Dimensions:", config.dimension)
    print("Count:", result.embedding_count)
    print("Representation:", config.representation_version)

    print("\nPersistent bundle:")
    print("Directory:", bundle.directory)
    print("Index:", bundle.directory / "index.json")
    print("Source text:", bundle.directory / "source_text.json")

    print("\nVerification:")
    print("Index reload: PASSED")
    print("Provenance validation: PASSED")
    print("Embedding coverage: PASSED")
    print("Embedding configuration: PASSED")
    print("Leaf evidence validation: PASSED")

    print("\n" + "=" * 65)
    print("REAL-MODEL SMOKE TEST COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
