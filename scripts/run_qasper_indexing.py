"""Index selected QASPER pilot documents using real models."""

import argparse
import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_real_model_smoke_test import (
    build_models,
    verify_model_availability,
)

from ecorag.benchmarks.qasper_loader import (
    QasperDatasetLoader,
)

from ecorag.offline.benchmark_pipeline import (
    BenchmarkOfflinePipeline,
)

from ecorag.storage.index_bundle import (
    save_index_bundle,
    load_index_bundle,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category",
        choices=["short", "medium", "long", "all"],
        default="short",
    )

    parser.add_argument(
        "--manifest",
        default=(
            "configs/benchmarks/"
            "qasper_pilot_v0.3.json"
        ),
    )

    parser.add_argument(
        "--dataset",
        default=(
            "data/benchmarks/qasper/"
            "qasper-dev-v0.3.json"
        ),
    )

    parser.add_argument(
        "--output",
        default="data/indexed/qasper_pilot_v0.3",
    )

    args = parser.parse_args()

    manifest = json.loads(
        Path(args.manifest).read_text(
            encoding="utf-8"
        )
    )

    dataset = QasperDatasetLoader(args.dataset)

    selected = [
        item
        for item in manifest["documents"]
        if (
            args.category == "all"
            or item["category"] == args.category
        )
    ]

    output_root = Path(args.output)

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    llm, embedding_model = build_models()

    verify_model_availability(
        llm,
        embedding_model,
    )

    pipeline = BenchmarkOfflinePipeline(
        llm=llm,
        embedding_model=embedding_model,
        passage_max_chars=(
            manifest["passage_max_chars"]
        ),
        embedding_batch_size=2,
        enrichment_max_tokens=600,
    )

    for item in selected:
        paper_id = item["paper_id"]

        target = output_root / paper_id

        if target.exists():
            bundle = load_index_bundle(target)

            if (
                bundle.document_id
                != item["document_id"]
                or bundle.document.content_hash
                != item["content_hash"]
                or bundle.document_version
                != "qasper-v0.3"
            ):
                raise RuntimeError(
                    "Existing bundle identity mismatch."
                )

            if (
                bundle.index.get_embedding_config(
                    bundle.document_id
                )
                != embedding_model.config
            ):
                raise RuntimeError(
                    "Existing bundle embedding mismatch."
                )

            print(
                "Verified existing bundle:",
                paper_id,
            )

            continue

        print("\n" + "=" * 60)
        print("Indexing:", paper_id)
        print("Category:", item["category"])
        print("Expected nodes:", item["node_count"])
        print("=" * 60)

        started = time.perf_counter()

        record = dataset.get_document(paper_id)

        result = pipeline.process_document(record)

        if (
            result.document.content_hash
            != item["content_hash"]
        ):
            raise RuntimeError(
                "Pilot document content hash mismatch."
            )

        if result.node_count != item["node_count"]:
            raise RuntimeError(
                "Pilot node count mismatch."
            )

        if result.passage_count != item["passage_count"]:
            raise RuntimeError(
                "Pilot passage count mismatch."
            )

        if result.embedding_count != result.node_count:
            raise RuntimeError(
                "Incomplete embedding coverage."
            )

        bundle = save_index_bundle(
            index=result.index,
            document_id=result.document.document_id,
            source_units=result.source_units,
            output_directory=target,
        )

        restored = load_index_bundle(target)

        for unit in result.source_units:
            text = (
                restored.resolver.get_benchmark_unit_text(
                    restored.document_id,
                    restored.document_version,
                    unit.source_unit_id,
                )
            )

            if text != unit.original_text:
                raise RuntimeError(
                    "Source-text round-trip mismatch."
                )

        elapsed = time.perf_counter() - started
        metrics = {
            "paper_id": paper_id,
            "document_id": restored.document_id,
            "category": item["category"],
            "elapsed_seconds": round(elapsed, 2),
            "node_count": result.node_count,
            "passage_count": result.passage_count,
            "embedding_count": result.embedding_count,
            "source_unit_count": len(result.source_units),
            "enriched_node_count": len(
                result.enrichment.enriched_node_ids
            ),
            "llm_call_count": (
                result.enrichment.llm_call_count
            ),
            "retry_count": (
                result.enrichment.retry_count
            ),
            "indexing_status": "success",
        }

        metrics_path = (
            output_root / f"{paper_id}_metrics.json"
        )

        metrics_path.write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )

        print(
            "LLM calls:",
            metrics["llm_call_count"],
        )

        print(
            "Retries:",
            metrics["retry_count"],
        )

        print("\nINDEXING SUCCESSFUL")
        print("Document:", restored.document_id)
        print("Nodes:", result.node_count)
        print("Passages:", result.passage_count)
        print("Embeddings:", result.embedding_count)
        print("Source units:", len(result.source_units))
        print("Elapsed seconds:", round(elapsed, 2))
        print("Bundle:", bundle.directory)
        print("Provenance: VERIFIED")

    print("\nQASPER PILOT INDEXING COMPLETED")


if __name__ == "__main__":
    main()