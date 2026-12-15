"""B14: matched leaf-cap retrieval diagnostic, no assessor or index mutation.

Multi-level routing uses the existing structure-aware semantic embeddings,
not a reproduction of RAPTOR's clustered tree or summary answer context.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from ecorag.core.validation import validate_embedding, validate_embedding_compatibility
from ecorag.online.similarity import cosine_similarity
from ecorag.online.retrieval import HierarchicalRetriever
from ecorag.online.retrieval_types import RetrievalConfig, RetrievedPassage
from ecorag.online.adaptive_threshold import ThresholdConfig, ThresholdPolicy
from ecorag.online.context_types import ContextConfig
from ecorag.online.context_builder import serialize_evidence


def global_candidates(index, document_id, query_vector, leaf_limit=4, *, multi_level=False):
    """Rank leaves globally, optionally blending best non-root ancestor relevance.

    The root is excluded: a document-wide score cannot distinguish branches.
    Score each eligible node exactly once; do not compare different documents.
    """
    if type(leaf_limit) is not int or leaf_limit < 1:
        raise ValueError("leaf_limit must be a positive integer")
    validate_embedding(query_vector, index.get_embedding_config(document_id))
    nodes = list(index.iter_nodes(document_id))
    root_id = index.get_root(document_id).node_id
    by_id = {n.node_id: n for n in nodes}
    if len(by_id) != len(nodes) or any(n.document_id != document_id for n in nodes):
        raise ValueError("Invalid document nodes")
    leaves = [n for n in nodes if n.is_leaf]
    eligible = [n for n in nodes if n.is_leaf or (multi_level and n.node_id != root_id)]
    scores = {n.node_id: cosine_similarity(query_vector, index.get_embedding(n.node_id))
              for n in eligible}
    routing = []
    for leaf in leaves:
        leaf_score = scores[leaf.node_id]
        ancestors = []
        parent = leaf.parent_id
        seen = {leaf.node_id}
        while multi_level and parent is not None and parent != root_id:
            if parent in seen or parent not in by_id:
                raise ValueError("Invalid ancestor chain")
            seen.add(parent)
            ancestors.append(parent)
            parent = by_id[parent].parent_id
        best = max(ancestors, key=lambda pid: scores[pid]) if ancestors else None
        # Fixed, provisional weights; no gold labels or question-specific tuning.
        score = (0.65 * leaf_score + 0.35 * scores[best]) if best is not None else leaf_score
        routing.append((leaf, score, leaf_score, best))
    routing.sort(key=lambda row: (-row[1], row[0].order_index, row[0].node_id))
    chosen = routing[:leaf_limit]
    passages = []
    trace = []
    for leaf, score, leaf_score, best in chosen:
        trace.append({"leaf_id": leaf.node_id, "score": score, "leaf_score": leaf_score,
                      "best_ancestor_id": best, "ancestor_score": scores[best] if best else None})
        for passage in index.get_passages_for_node(leaf.node_id):
            if passage.document_id != document_id or passage.node_id != leaf.node_id:
                raise ValueError("Invalid evidence ownership")
            passages.append(RetrievedPassage(passage=passage, score=score, node_id=leaf.node_id))
    return passages, len(scores), trace


def rank_passages(items, query_vector, vectors):
    """Common raw-text cosine ranking; preserve passage IDs and provenance."""
    ids = [x.passage.passage_id for x in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate passage IDs")
    ranked = [replace(x, score=cosine_similarity(query_vector, vectors[x.passage.passage_id]))
              for x in items]
    return sorted(ranked, key=lambda x: (-x.score, x.passage.order_index, x.passage.passage_id))


class FixedQueryEmbedding:
    """Share exactly one query vector per question across the diagnostic arms."""
    def __init__(self, config, question, vector):
        self.config = config
        self.question = question
        self.vector = list(vector)

    def embed_query(self, question):
        if question != self.question:
            raise ValueError("Unexpected query")
        return self.vector.copy()


def main():
    # Reuse the actual previous baseline's answer schema and scoring functions.
    from scripts.run_pilot_baselines import (
        digest, select_context, direct, score_units, summarize,
        verify_model_digests, LLM_MODEL, LLM_REVISION, EMBEDDING_MODEL, EMBEDDING_REVISION,
    )
    from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
    from ecorag.evaluation.qasper_cases import prepare_cases
    from ecorag.evaluation.answer_metrics import answer_f1
    from ecorag.evaluation.evidence_metrics import retrieved_units, source_units
    from ecorag.storage.index_bundle import load_index_bundle
    from ecorag.models.llm_client import OpenAICompatibleLLM
    from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="experiments/qasper/ecorag_independent_pilot_001.json")
    p.add_argument("--dataset", default="data/benchmarks/qasper/qasper-dev-v0.3.json")
    p.add_argument("--manifest", default="configs/benchmarks/qasper_pilot_v0.3.json")
    p.add_argument("--bundles", default="data/indexed/qasper_pilot_v0.3")
    p.add_argument("--server", default="http://127.0.0.1:11434")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads(Path(args.source).read_text(encoding="utf-8-sig"))
    if source["answer_mode"] != "independent" or source["llm_revision"] != LLM_REVISION:
        raise ValueError("Unexpected source model or answer mode")
    for name, path in (("dataset_sha256", args.dataset), ("manifest_sha256", args.manifest)):
        if source["audit"][name] != digest(path):
            raise ValueError("Frozen input changed: " + name)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
    cases, issues = prepare_cases(QasperDatasetLoader(args.dataset), manifest)
    if any(i["status"] != "heading_match" for i in issues):
        raise ValueError("Blocking mapping issue")
    old = {(r["document_id"], r["question_id"]): r for r in source["results"]}
    keys = {(c.document_id, c.question_id) for c in cases}
    if not keys or set(old) != keys or len(keys) != len(cases) or len(old) != len(source["results"]):
        raise ValueError("Cohort mismatch")
    config = RetrievalConfig(threshold=ThresholdConfig(k_max=7, policy=ThresholdPolicy.ECORAG_BOUNDED),
                             max_results=4, cap_leaf_results=True)
    context = ContextConfig(**source["configuration"]["context"])
    if (asdict(config) != source["configuration"]["retrieval"] or
            source["configuration"]["answer_max_tokens"] != 256):
        raise ValueError("Retrieval or answer budget mismatch")
    verify_model_digests(args.server)
    url = args.server.rstrip("/") + "/v1"
    llm = OpenAICompatibleLLM(model_name=LLM_MODEL, base_url=url, api_key="ollama",
                              temperature=0.0, json_mode=True, timeout=300.0)
    embedding = OpenAICompatibleEmbeddingModel(model_name=EMBEDDING_MODEL,
        model_revision=EMBEDDING_REVISION, dimension=1024, base_url=url,
        api_key="ollama", batch_size=4, normalize=True)
    if asdict(embedding.config) != source["embedding_config"]:
        raise ValueError("Embedding configuration changed")
    bundles, vectors, precompute = {}, {}, {}
    for entry in manifest["documents"]:
        path = Path(args.bundles) / entry["paper_id"]
        bundle = load_index_bundle(path)
        doc = bundle.document
        if doc.document_id != entry["document_id"] or doc.content_hash != entry["content_hash"]:
            raise ValueError("Bundle identity changed")
        did = doc.document_id
        for f in ("index.json", "source_text.json"):
            if digest(path / f) != source["bundles"][did][f]:
                raise ValueError("Frozen bundle changed: " + str(path / f))
        validate_embedding_compatibility(bundle.index.get_embedding_config(did), embedding.config)
        nodes = list(bundle.index.iter_nodes(did))
        passages = [p for n in nodes if n.is_leaf for p in bundle.index.get_passages_for_node(n.node_id)]
        if len(nodes) != entry["node_count"] or len(passages) != entry["passage_count"]:
            raise ValueError("Bundle counts changed")
        start = perf_counter()
        embs = embedding.embed_documents([p.original_text for p in passages])
        if len(embs) != len(passages):
            raise ValueError("Passage embedding count mismatch")
        for v in embs:
            validate_embedding(v, embedding.config)
        vectors[did] = {p.passage_id: v for p, v in zip(passages, embs)}
        bundles[did] = bundle
        precompute[did] = {"passage_count": len(passages), "seconds": perf_counter() - start}
        print("Prepared raw passage cache:", did, flush=True)
    methods = ("hierarchical", "global_leaf", "multilevel")
    results = {name: [] for name in methods}
    for i, case in enumerate(cases):
        did, question = case.document_id, case.question
        index = bundles[did].index
        t = perf_counter()
        q = embedding.embed_query(question)
        validate_embedding(q, embedding.config)
        query_seconds = perf_counter() - t
        proxy = FixedQueryEmbedding(embedding.config, question, q)
        print("QUESTION:", question, flush=True)
        # Rotate order to reduce systematic first-arm model warm-up bias.
        for method in methods[i % 3:] + methods[:i % 3]:
            start = perf_counter()
            if method == "hierarchical":
                result = HierarchicalRetriever(index, proxy, config).retrieve(did, question)
                items, node_evals, trace = result.passages, result.similarity_evaluations, []
                expected = old[(did, case.question_id)]["diagnostics"]["initial_passages"]
                if [x.passage.passage_id for x in items] != [x["passage"]["passage_id"] for x in expected]:
                    raise ValueError("Initial hierarchical retrieval differs from frozen source")
            else:
                items, node_evals, trace = global_candidates(index, did, q, config.max_results,
                    multi_level=method == "multilevel")
            final = select_context(rank_passages(items, q, vectors[did]), context)
            offset = len(llm.generation_metadata)
            answer, citations, error, attempts = direct(llm, question, final)
            seconds = perf_counter() - start
            # Reference annotations are used only here, after answering.
            by_id = {x.passage.passage_id: x.passage for x in final}
            cited = source_units(s for pid in citations for s in by_id[pid].source_spans)
            row = {"document_id": did, "question_id": case.question_id, "question": question,
                   "prediction": answer, "error": error,
                   "answer_f1": 0.0 if error else max(answer_f1(answer, r.answer) for r in case.references),
                   "evidence": {"retrieved": score_units(case, retrieved_units(items)),
                                "final": score_units(case, retrieved_units(final)),
                                "cited": score_units(case, cited)},
                   "retrieved_passage_ids": [x.passage.passage_id for x in items],
                   "final_passage_ids": [x.passage.passage_id for x in final],
                   "cited_passage_ids": list(citations), "routing_trace": trace,
                   "context_chars": len(serialize_evidence(final)),
                   "node_similarity_evaluations": node_evals,
                   "passage_similarity_evaluations": len(items),
                   "similarity_evaluations": node_evals + len(items),
                   "seconds": seconds, "query_embedding_seconds": query_seconds,
                   "llm_calls": attempts, "generation_metadata": llm.generation_metadata[offset:],
                   "final_evidence": [asdict(x) for x in final]}
            results[method].append(row)
            print(method, "F1:", round(row["answer_f1"], 4),
                  "final recall:", row["evidence"]["final"]["recall"], flush=True)
    report = {"experiment": "multilevel_structure_routing_matched_leaf_cap",
              "source_sha256": digest(args.source), "audit": source["audit"], "bundles": source["bundles"],
              "llm_model": LLM_MODEL, "llm_revision": LLM_REVISION,
              "embedding_config": asdict(embedding.config),
              "configuration": {"hierarchical": asdict(config), "leaf_cap": config.max_results,
                                "context": asdict(context), "ancestor_weight": 0.35,
                                "passage_ranking": "raw_text_cosine", "answer_max_tokens": 256,
                                "temperature": 0.0},
              "raw_embedding_precompute": precompute,
              "summary": {k: summarize(v) for k, v in results.items()}, "results": results,
              "limitations": ["Nine development questions, not held-out evaluation.",
                  "Not exact RAPTOR or HiSem-RAG; no summary text supplied to generator.",
                  "Equal maximum leaf/context caps, not equal retrieval computation or realized passage counts.",
                  "Shared raw passage precompute and query encoding timings reported separately.",
                  "No assessor, decomposition, or expansion in any arm; citation identity is not entailment."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
