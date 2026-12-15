"""Controlled passage-level reranking replay; does not modify frozen indexes."""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from scripts.run_pilot_baselines import (
    digest, select_context, direct, score_units, summarize,
    verify_model_digests, LLM_MODEL, LLM_REVISION, EMBEDDING_MODEL, EMBEDDING_REVISION,
)
from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import retrieved_units, source_units
from ecorag.models.llm_client import OpenAICompatibleLLM
from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel
from ecorag.storage.index_bundle import load_index_bundle
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextConfig
from ecorag.online.retrieval_types import RetrievedPassage
from ecorag.online.similarity import cosine_similarity


def keyed(rows):
    result = {(r["document_id"], r["question_id"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate question rows")
    return result


def rank_pool(items, scores):
    return sorted(
        (replace(item, score=scores[item.passage.passage_id]) for item in items),
        key=lambda x: (-x.score, x.passage.order_index, x.passage.passage_id),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="experiments/qasper/ecorag_independent_pilot_001.json")
    p.add_argument("--baseline", default="experiments/qasper/comparison_baselines_001.json")
    p.add_argument("--dataset", default="data/benchmarks/qasper/qasper-dev-v0.3.json")
    p.add_argument("--manifest", default="configs/benchmarks/qasper_pilot_v0.3.json")
    p.add_argument("--bundles", default="data/indexed/qasper_pilot_v0.3")
    p.add_argument("--server", default="http://127.0.0.1:11434")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads(Path(args.source).read_text(encoding="utf-8-sig"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8-sig"))
    if digest(args.source) != baseline["adaptive_source_sha256"]:
        raise ValueError("Baseline and adaptive source do not match")
    if source["answer_mode"] != "independent" or source["llm_revision"] != LLM_REVISION:
        raise ValueError("Unexpected adaptive configuration")
    if baseline["llm_revision"] != LLM_REVISION or baseline["bundles"] != source["bundles"]:
        raise ValueError("Baseline model or bundle mismatch")
    for field, path in (("dataset_sha256", args.dataset), ("manifest_sha256", args.manifest)):
        if source["audit"][field] != digest(path):
            raise ValueError("Dataset or manifest changed")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases, issues = prepare_cases(QasperDatasetLoader(args.dataset), manifest)
    if any(x["status"] != "heading_match" for x in issues):
        raise ValueError("Blocking annotation issue")
    old = keyed(source["results"])
    controls = {k: keyed(baseline["results"][k]) for k in
                ("hierarchical", "wider_hierarchical", "flat_leaf")}
    keys = {(c.document_id, c.question_id) for c in cases}
    if not keys or len(keys) != len(cases) or set(old) != keys or any(
            set(v) != keys for v in controls.values()):
        raise ValueError("Cohort mismatch")
    context = ContextConfig(**source["configuration"]["context"])
    if asdict(context) != baseline["configuration"]["context"]:
        raise ValueError("Context cap mismatch")
    verify_model_digests(args.server)
    url = args.server.rstrip("/") + "/v1"
    embedding = OpenAICompatibleEmbeddingModel(
        model_name=EMBEDDING_MODEL, model_revision=EMBEDDING_REVISION,
        dimension=1024, base_url=url, api_key="ollama", batch_size=4, normalize=True)
    llm = OpenAICompatibleLLM(
        model_name=LLM_MODEL, base_url=url, api_key="ollama",
        temperature=0.0, json_mode=True, timeout=300.0)
    indexes = {}
    vectors = {}
    precompute = {}
    for entry in manifest["documents"]:
        path = Path(args.bundles) / entry["paper_id"]
        b = load_index_bundle(path)
        if b.document_id != entry["document_id"] or b.document.content_hash != entry["content_hash"]:
            raise ValueError("Bundle identity mismatch")
        for f in ("index.json", "source_text.json"):
            if digest(path / f) != source["bundles"][b.document_id][f]:
                raise ValueError("Frozen bundle changed")
        indexes[b.document_id] = b.index
        # This cache uses raw passage text, not the stored semantic-node representation.
        # It exists only in memory and is used equally by every arm.
        passages = [p for n in b.index.iter_nodes(b.document_id) if n.is_leaf
                    for p in b.index.get_passages_for_node(n.node_id)]
        start = perf_counter()
        embs = embedding.embed_documents([p.original_text for p in passages])
        if len(embs) != len(passages):
            raise ValueError("Embedding count mismatch")
        vectors[b.document_id] = {p.passage_id: v for p, v in zip(passages, embs)}
        precompute[b.document_id] = {"passage_count": len(passages),
                                      "seconds": perf_counter() - start}
        print("Raw passage cache:", b.document_id, precompute[b.document_id], flush=True)

    results = {k: [] for k in ("initial", "adaptive_expanded", "wider", "flat_leaf")}
    for case in cases:
        key = (case.document_id, case.question_id)
        diag = old[key]["diagnostics"]
        initial_ids = [x["passage"]["passage_id"] for x in diag["initial_passages"]]
        expanded_ids = [x["passage"]["passage_id"] for x in diag["expanded_passages"]]
        if initial_ids != controls["hierarchical"][key]["retrieved_passage_ids"]:
            raise ValueError("Initial retrieval differs from hierarchical baseline")
        if not set(initial_ids).issubset(expanded_ids):
            raise ValueError("Expansion removed initial evidence")
        pools = {
            "initial": initial_ids, "adaptive_expanded": expanded_ids,
            "wider": controls["wider_hierarchical"][key]["retrieved_passage_ids"],
            "flat_leaf": controls["flat_leaf"][key]["retrieved_passage_ids"],
        }
        index = indexes[case.document_id]
        cache = vectors[case.document_id]
        t = perf_counter()
        q = embedding.embed_query(case.question)
        query_seconds = perf_counter() - t
        print("\nQUESTION:", case.question, flush=True)
        for method, ids in pools.items():
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate candidate passage IDs")
            start = perf_counter()
            items = []
            for pid in ids:
                passage = index.get_passage(pid)
                if passage.document_id != case.document_id:
                    raise ValueError("Cross-document candidate")
                items.append(RetrievedPassage(passage=passage, score=0.0,
                                              node_id=passage.node_id))
            scores = {pid: cosine_similarity(q, cache[pid]) for pid in ids}
            final = select_context(rank_pool(items, scores), context)
            offset = len(llm.generation_metadata)
            answer, citations, error, attempts = direct(llm, case.question, final)
            seconds = perf_counter() - start
            # Gold used only for scoring AFTER retrieval/selection/generation.
            by_id = {x.passage.passage_id: x.passage for x in final}
            cited = source_units(span for pid in citations for span in by_id[pid].source_spans)
            row = {
                "document_id": case.document_id, "question_id": case.question_id,
                "question": case.question, "prediction": answer, "error": error,
                "answer_f1": 0.0 if error else max(answer_f1(answer, r.answer) for r in case.references),
                "evidence": {"retrieved": score_units(case, retrieved_units(items)),
                             "final": score_units(case, retrieved_units(final)),
                             "cited": score_units(case, cited)},
                "retrieved_passage_ids": ids,
                "final_passage_ids": [x.passage.passage_id for x in final],
                "cited_passage_ids": list(citations),
                "context_chars": len(serialize_evidence(final)),
                "similarity_evaluations": len(ids),
                "seconds": seconds, "query_embedding_seconds": query_seconds,
                "llm_calls": attempts,
                "generation_metadata": llm.generation_metadata[offset:],
                "final_evidence": [asdict(x) for x in final],
            }
            results[method].append(row)
            print(method, "F1:", round(row["answer_f1"], 4),
                  "recall:", row["evidence"]["final"]["recall"], answer, flush=True)
    report = {
        "experiment": "frozen_candidate_pool_raw_passage_reranking",
        "source_sha256": digest(args.source), "baseline_sha256": digest(args.baseline),
        "bundles": source["bundles"], "audit": source["audit"],
        "llm_model": LLM_MODEL, "llm_revision": LLM_REVISION,
        "embedding_model": EMBEDDING_MODEL, "embedding_revision": EMBEDDING_REVISION,
        "rerank_representation": "raw_passage_text", "context": asdict(context),
        "answer_max_tokens": 256, "temperature": 0.0,
        "raw_embedding_precompute": precompute,
        "summary": {k: summarize(v) for k, v in results.items()}, "results": results,
        "limitations": [
            "Frozen-pool replay, not end-to-end pipeline execution.",
            "Similarity evaluations and seconds measure reranking and generation only; original retrieval, coverage and cache costs excluded. Query embedding and cache costs recorded separately.",
            "All arms use original-question raw passage cosine ranking, same context caps and direct QA.",
            "No semantic citation verification; no held-out evaluation.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
