"""Live hierarchical and flat-leaf baselines for the frozen EcoRAG pilot.

Same independent answer prompt and context limits as the adaptive run.
Wider search uses a larger preset search configuration, not an equal
similarity-evaluation budget. Flat-leaf uses existing semantic leaf vectors.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import evidence_score, retrieved_units, source_units
from ecorag.storage.index_bundle import load_index_bundle
from ecorag.core.validation import validate_embedding_compatibility, validate_embedding
from ecorag.models.llm_client import OpenAICompatibleLLM
from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel
from ecorag.online.retrieval import HierarchicalRetriever
from ecorag.online.retrieval_types import RetrievalConfig, RetrievedPassage
from ecorag.online.adaptive_threshold import ThresholdConfig, ThresholdPolicy
from ecorag.online.similarity import cosine_similarity
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextConfig
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.evidence_aliases import EvidenceAliases
from ecorag.online.requirement_types import Requirement
from ecorag.online.json_output import StructuredOutputError
from scripts.run_real_document_qa import (
    verify_model_digests, LLM_MODEL, LLM_REVISION, EMBEDDING_MODEL, EMBEDDING_REVISION,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_context(items, config):
    """Stable rank-order packing, no gold or coverage assessment."""
    selected, seen = [], set()
    for item in items:
        pid = item.passage.passage_id
        if pid in seen:
            continue
        seen.add(pid)
        if len(selected) >= config.max_passages:
            break
        if len(serialize_evidence(selected + [item])) <= config.max_context_chars:
            selected.append(item)
    return selected


def flat_leaf(index, embedding, document_id, question):
    query = embedding.embed_query(question)
    validate_embedding(query, index.get_embedding_config(document_id))
    leaves = [(n, cosine_similarity(query, index.get_embedding(n.node_id)))
              for n in index.iter_nodes(document_id) if n.is_leaf]
    leaves.sort(key=lambda x: (-x[1], x[0].order_index, x[0].node_id))
    return [RetrievedPassage(passage=p, score=score, node_id=n.node_id)
            for n, score in leaves for p in index.get_passages_for_node(n.node_id)], len(leaves)


def direct(llm, question, items):
    if not items:
        return "Unanswerable", (), None, 0
    passages = [x.passage for x in items]
    aliases = EvidenceAliases(passages)
    records = [{"id": aliases.alias(p.passage_id), "text": p.original_text} for p in passages]
    req = Requirement("R1", question, question)
    base = IndependentAnswerGenerator.build_prompt(question, req, False, records)
    prompt = base
    for attempt in (1, 2):
        raw = llm.generate(prompt, max_tokens=256)
        try:
            answer, ids = IndependentAnswerGenerator._parse(raw, aliases)
            return answer or "Unanswerable", ids, None, attempt
        except StructuredOutputError as exc:
            error = str(exc)
            prompt = base + "\nPrevious output failed validation: " + error
    return "", (), error, 2


def score_units(case, units):
    refs = [r for r in case.references if r.evidence_ids or not r.heading_evidence]
    if not refs:
        return dict(precision=None, recall=None, f1=None)
    return asdict(max((evidence_score(units, r.evidence_ids) for r in refs), key=lambda s: s.f1))


def summarize(rows):
    def avg(values):
        present = [x for x in values if x is not None]
        return mean(present) if present else None
    return {
        "question_count": len(rows),
        "answer_f1": mean(r["answer_f1"] for r in rows),
        "generation_failure_count": sum(r["error"] is not None for r in rows),
        "evidence": {stage: {k: avg([r["evidence"][stage][k] for r in rows])
                             for k in ("precision", "recall", "f1")}
                     for stage in ("retrieved", "final", "cited")},
        "mean_similarity_evaluations": mean(r["similarity_evaluations"] for r in rows),
        "mean_seconds": mean(r["seconds"] for r in rows),
        "mean_final_context_chars": mean(r["context_chars"] for r in rows),
        "mean_final_passages": mean(len(r["final_passage_ids"]) for r in rows),
        "mean_llm_calls": mean(r["llm_calls"] for r in rows),
    }


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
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
        raise ValueError("Expected independent-answer report with the pinned model.")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases, issues = prepare_cases(QasperDatasetLoader(args.dataset), manifest)
    if any(i["status"] != "heading_match" for i in issues):
        raise ValueError("Blocking evidence mapping issue.")
    keys = {(c.document_id, c.question_id) for c in cases}
    if len(keys) != len(cases) or not keys or keys != {
            (r["document_id"], r["question_id"]) for r in source["results"]}:
        raise ValueError("Pilot cohort mismatch.")
    if len(source["results"]) != len(cases):
        raise ValueError("Duplicate source questions.")
    for field, path in (("dataset_sha256", args.dataset), ("manifest_sha256", args.manifest)):
        if source["audit"][field] != digest(path):
            raise ValueError("Pilot hash mismatch: " + field)
    verify_model_digests(args.server)
    url = args.server.rstrip("/") + "/v1"
    llm = OpenAICompatibleLLM(model_name=LLM_MODEL, base_url=url, api_key="ollama",
                              temperature=0.0, json_mode=True, timeout=300.0)
    embedding = OpenAICompatibleEmbeddingModel(
        model_name=EMBEDDING_MODEL, model_revision=EMBEDDING_REVISION, dimension=1024,
        base_url=url, api_key="ollama", batch_size=4, normalize=True)
    if asdict(embedding.config) != source["embedding_config"]:
        raise ValueError("Embedding configuration mismatch.")
    configs = {
        "hierarchical": RetrievalConfig(
            threshold=ThresholdConfig(k_max=7, policy=ThresholdPolicy.ECORAG_BOUNDED),
            max_results=4, cap_leaf_results=True),
        "wider_hierarchical": RetrievalConfig(
            threshold=ThresholdConfig(k_min=3, k_max=14, policy=ThresholdPolicy.ECORAG_BOUNDED),
            max_results=10, cap_leaf_results=True),
    }
    if asdict(configs["hierarchical"]) != source["configuration"]["retrieval"]:
        raise ValueError("Initial retrieval configuration mismatch.")
    context = ContextConfig(**source["configuration"]["context"])
    if source["configuration"]["answer_max_tokens"] != 256:
        raise ValueError("Answer token budget mismatch.")
    bundles = {}
    for entry in manifest["documents"]:
        path = Path(args.bundles) / entry["paper_id"]
        b = load_index_bundle(path)
        if b.document.document_id != entry["document_id"] or b.document.content_hash != entry["content_hash"]:
            raise ValueError("Bundle identity mismatch.")
        for filename in ("index.json", "source_text.json"):
            if digest(path / filename) != source["bundles"][b.document_id][filename]:
                raise ValueError("Bundle hash mismatch.")
        validate_embedding_compatibility(b.index.get_embedding_config(b.document_id), embedding.config)
        bundles[b.document_id] = b
    results = {k: [] for k in (*configs, "flat_leaf")}
    for case in cases:
        index = bundles[case.document_id].index
        print("\nQUESTION:", case.question, flush=True)
        for method in results:
            start = perf_counter()
            offset = len(llm.generation_metadata)
            if method == "flat_leaf":
                retrieved, evaluations = flat_leaf(index, embedding, case.document_id, case.question)
            else:
                retrieval = HierarchicalRetriever(index, embedding, configs[method]).retrieve(
                    case.document_id, case.question)
                retrieved, evaluations = retrieval.passages, retrieval.similarity_evaluations
            final = select_context(retrieved, context)
            answer, citations, error, attempts = direct(llm, case.question, final)
            elapsed = perf_counter() - start
            # References are accessed only after retrieval and answer generation.
            by_id = {x.passage.passage_id: x.passage for x in final}
            cited = source_units(span for pid in citations for span in by_id[pid].source_spans)
            row = {
                "document_id": case.document_id, "question_id": case.question_id,
                "question": case.question, "prediction": answer, "error": error,
                "answer_f1": 0.0 if error else max(answer_f1(answer, ref.answer) for ref in case.references),
                "evidence": {"retrieved": score_units(case, retrieved_units(retrieved)),
                             "final": score_units(case, retrieved_units(final)),
                             "cited": score_units(case, cited)},
                "retrieved_passage_ids": [x.passage.passage_id for x in retrieved],
                "final_passage_ids": [x.passage.passage_id for x in final],
                "cited_passage_ids": list(citations),
                "context_chars": len(serialize_evidence(final)),
                "similarity_evaluations": evaluations, "seconds": elapsed,
                "llm_calls": attempts, "embedding_calls": 1,
                "generation_metadata": llm.generation_metadata[offset:],
                "final_evidence": [asdict(x) for x in final],
            }
            results[method].append(row)
            print(method, "F1:", round(row["answer_f1"], 4), "answer:", answer, flush=True)
    report = {
        "experiment": "common_final_context_budget_baselines",
        "adaptive_source_sha256": digest(args.source),
        "adaptive_summary": source["summary"],
        "audit": source["audit"], "bundles": source["bundles"],
        "llm_model": LLM_MODEL, "llm_revision": LLM_REVISION,
        "embedding_config": asdict(embedding.config),
        "configuration": {"retrieval": {k: asdict(v) for k, v in configs.items()},
                          "context": asdict(context), "answer_max_tokens": 256, "temperature": 0.0},
        "summary": {k: summarize(v) for k, v in results.items()}, "results": results,
        "limitations": [
            "Same final context caps and direct answer prompt; realized sizes and search costs differ.",
            "Adaptive arm uses the previous end-to-end report and its coverage-aware context selection.",
            "Baseline context selection uses stable rank-order packing.",
            "Flat-leaf uses semantic leaf embeddings, not independently embedded raw chunks.",
            "Hierarchical baseline uses EcoRAG bounded threshold, not an exact HiSem-RAG replication.",
            "Flat-leaf retrieved pool contains all leaves; compare final evidence, not unbounded pool recall.",
            "Nine development questions; no held-out validation or RAPTOR comparison.",
            "Citations validated for identity, not semantic entailment.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
