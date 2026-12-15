"""Reconstruct separate HiSem-compatible QASPER section artifacts.

Run with --structure-only before spending local model calls. Original
HiSem-RAG online code is not modified. No gold answers enter indexing.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from ecorag.offline.hisem_artifacts import build_hisem_artifact

MODEL = "qwen2.5:3b"
REVISION = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
    from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/benchmarks/qasper/qasper-dev-v0.3.json")
    p.add_argument("--manifest", default="configs/benchmarks/qasper_pilot_v0.3.json")
    p.add_argument("--category", choices=["short", "medium", "long", "all"], default="short")
    p.add_argument("--output", default="data/indexed/hisem_qasper_v1", type=Path)
    p.add_argument("--server", default="http://127.0.0.1:11434")
    p.add_argument("--structure-only", action="store_true")
    p.add_argument("--enrichment-max-tokens", type=int, default=600,
                   help="Maximum completion tokens per bounded enrichment call")
    args = p.parse_args()
    if args.enrichment_max_tokens <= 0:
        p.error("--enrichment-max-tokens must be positive")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
    loader = QasperDatasetLoader(args.dataset)
    selected = [d for d in manifest["documents"] if args.category == "all" or d["category"] == args.category]
    if not selected:
        raise ValueError("Empty cohort")
    mode = "structure-only" if args.structure_only else "enriched"
    dataset_hash = digest(args.dataset)
    manifest_hash = digest(args.manifest)
    llm = None
    if not args.structure_only:
        from ecorag.models.llm_client import OpenAICompatibleLLM
        from ecorag.offline.semantic_enricher import SemanticEnricher
        with urlopen(args.server.rstrip("/") + "/api/tags", timeout=15) as response:
            tags = json.load(response)
        models = {m["name"]: m["digest"].removeprefix("sha256:") for m in tags["models"]}
        if models.get(MODEL) != REVISION:
            raise RuntimeError("Unexpected local LLM revision")
        llm = OpenAICompatibleLLM(model_name=MODEL, base_url=args.server.rstrip("/") + "/v1",
                                  api_key="ollama", temperature=0.0, timeout=300.0, json_mode=True)
    for entry in selected:
        paper = entry["paper_id"]
        adapted = QasperDocumentAdapter().adapt(loader.get_document(paper), max_chars=manifest["passage_max_chars"])
        if adapted.document.document_id != entry["document_id"] or adapted.document.content_hash != entry["content_hash"]:
            raise ValueError("Pilot source identity mismatch: " + paper)
        target = args.output / paper
        if not args.structure_only and target.exists():
            raise FileExistsError(target)
        print("\nDocument:", paper, flush=True)
        start = perf_counter()
        enricher = None if llm is None else SemanticEnricher(llm, max_tokens=args.enrichment_max_tokens)
        metadata_start = len(getattr(llm, "generation_metadata", []))
        try:
            artifact = build_hisem_artifact(adapted, enricher)
        except Exception:
            if llm is not None:
                print("\n=== ENRICHMENT FAILURE DIAGNOSTICS ===", flush=True)
                print(json.dumps({"paper_id": paper,
                                  "enrichment_max_tokens": args.enrichment_max_tokens,
                                  "llm_calls": enricher._llm_call_count,
                                  "retries": enricher._retry_count,
                                  "generation_metadata": getattr(llm, "generation_metadata", [])[metadata_start:]},
                                 indent=2, ensure_ascii=True), flush=True)
            raise
        nodes = artifact.nodes
        metrics = {"mode": mode, "document_id": artifact.document_id,
                   "content_hash": artifact.content_hash, "dataset_sha256": dataset_hash,
                   "manifest_sha256": manifest_hash, "original_ecorag_nodes": len(adapted.hierarchy.nodes),
                   "hisem_nodes": len(nodes), "leaves": sum(not n["children"] for n in nodes.values()),
                   "internal_nodes_with_original_units": sum(bool(n["children"] and artifact.source_map[nid]) for nid, n in nodes.items()),
                   "source_units": sum(len(s) for s in artifact.source_map.values()),
                   "blank_source_units_excluded": sum(not u.original_text.strip() for u in adapted.source_units),
                   "max_depth": max(n["level"] for n in nodes.values()),
                   "nodes_with_summary": sum(bool(n["knowledge_summary"]) for n in nodes.values()),
                   "stored_embeddings": sum(bool(n["embedding"]) for n in nodes.values()),
                   "llm_model": MODEL if llm else None, "llm_revision": REVISION if llm else None,
                   "enrichment_max_tokens": args.enrichment_max_tokens if llm else None, "llm_calls": artifact.llm_calls,
                   "generation_metadata": getattr(llm, "generation_metadata", [])[metadata_start:],
                   "retries": artifact.retries, "seconds": perf_counter() - start,
                   "source_reconstruction_verified": True,
                   "upstream_revision": "d25bbed5b64a380213bef3479d2c2f75fb7e494a",
                   "limitations": ["Reconstructed QASPER sections, not authors' original offline code.",
                                   "Repeated identical section paths follow the existing adapter's merge policy.",
                                   "No inferred ancestor text duplication; heading path is structural context.",
                                   "QASPER caption text only; no images or table cells.",
                                   "Section length and depth may exceed original online model budgets."]}
        if llm is not None:
            if metrics["nodes_with_summary"] != len(nodes):
                raise ValueError("Incomplete enrichment")
            target.mkdir(parents=True, exist_ok=False)
            tree = target / f"{paper}_processed.json"
            sidecar = target / "source_map.json"
            write_json(tree, nodes)
            write_json(sidecar, artifact.source_map)
            metrics["tree_sha256"] = digest(tree)
            metrics["source_map_sha256"] = digest(sidecar)
            write_json(target / "metrics.json", metrics)
        print(json.dumps(metrics, ensure_ascii=True, indent=2), flush=True)
    print("Completed:", mode, flush=True)


if __name__ == "__main__":
    main()
