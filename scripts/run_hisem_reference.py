"""B15: HiSem-RAG reference-policy adaptation on frozen EcoRAG QASPER indexes.

Reference: https://github.com/CharmingDaiDai/HiSem-RAG
Revision d25bbed5b64a380213bef3479d2c2f75fb7e494a; CC BY-NC-SA 4.0.
This runner uses existing attributed retrieval code, not an exact reproduction
of the original offline representation, Chinese exam prompt, or GLM model.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from ecorag.core.validation import validate_embedding, validate_embedding_compatibility
from ecorag.online.retrieval import HierarchicalRetriever
from ecorag.online.retrieval_types import RetrievalConfig
from ecorag.online.adaptive_threshold import ThresholdConfig, ThresholdPolicy
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.evidence_aliases import EvidenceAliases
from ecorag.online.requirement_types import Requirement
from ecorag.online.json_output import StructuredOutputError
from ecorag.evaluation.evidence_metrics import evidence_score
from scripts.run_multilevel_retrieval import FixedQueryEmbedding


def pack_whole_nodes(items, max_chars, max_passages):
    """Keep all original passages of each selected node together, in source order."""
    groups = {}
    seen = set()
    for item in items:
        pid = item.passage.passage_id
        if pid in seen:
            raise ValueError("Duplicate passage ID")
        seen.add(pid)
        groups.setdefault(item.node_id, []).append(item)
    selected, omitted = [], []
    for node_id, group in groups.items():
        group.sort(key=lambda x: (x.passage.order_index, x.passage.passage_id))
        candidate = selected + group
        if len(candidate) <= max_passages and len(serialize_evidence(candidate)) <= max_chars:
            selected = candidate
        else:
            omitted.append(node_id)
    return selected, omitted


def score_units(case, units):
    # Heading-only annotations have no comparable paragraph IDs.
    refs = [r for r in case.references if r.evidence_ids or not r.heading_evidence]
    if not refs:
        return dict(precision=None, recall=None, f1=None)
    return asdict(max((evidence_score(units, r.evidence_ids) for r in refs), key=lambda s: s.f1))


def direct_with_titles(llm, question, items):
    if not items:
        return "Unanswerable", (), None, 0, []
    passages = [x.passage for x in items]
    aliases = EvidenceAliases(passages)
    records = [{"id": aliases.alias(p.passage_id),
                "section_path": list(p.section_path), "text": p.original_text}
               for p in passages]
    req = Requirement("R1", question, question)
    base = IndependentAnswerGenerator.build_prompt(question, req, False, records)
    prompt = base
    prompt_lengths = []
    for attempt in (1, 2):
        offset = len(llm.generation_metadata)
        prompt_lengths.append(len(prompt))
        raw = llm.generate(prompt, max_tokens=256)
        meta = llm.generation_metadata[offset:]
        if len(meta) != 1:
            raise RuntimeError("Expected one generation metadata entry")
        m = meta[0]
        # Detect obvious budget exhaustion; server-side truncation can still be invisible.
        tokens = m.get("prompt_tokens")
        if isinstance(tokens, int) and tokens + 256 >= 4096:
            return "", (), "Prompt near/exceeds assumed 4096-token context", attempt, prompt_lengths
        try:
            if m.get("finish_reason") == "length":
                raise StructuredOutputError("Generation hit the output length limit.")
            answer, ids = IndependentAnswerGenerator._parse(raw, aliases)
            return answer or "Unanswerable", ids, None, attempt, prompt_lengths
        except StructuredOutputError as exc:
            error = str(exc)
            prompt = base + "\nPrevious output failed validation: " + error
    return "", (), error, 2, prompt_lengths


def main():
    # Reuse the actual previous baseline's answer schema and scoring functions.
    from scripts.run_pilot_baselines import (
        digest, summarize,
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
    bundles = {}
    for entry in manifest["documents"]:
        path = Path(args.bundles) / entry["paper_id"]
        bundle = load_index_bundle(path)
        doc = bundle.document
        did = doc.document_id
        if did != entry["document_id"] or doc.content_hash != entry["content_hash"]:
            raise ValueError("Bundle identity changed")
        for name in ("index.json", "source_text.json"):
            if digest(path / name) != source["bundles"][did][name]:
                raise ValueError("Frozen bundle changed: " + str(path / name))
        validate_embedding_compatibility(bundle.index.get_embedding_config(did), embedding.config)
        nodes = list(bundle.index.iter_nodes(did))
        count = sum(len(bundle.index.get_passages_for_node(n.node_id)) for n in nodes if n.is_leaf)
        if len(nodes) != entry["node_count"] or count != entry["passage_count"]:
            raise ValueError("Bundle counts changed")
        bundles[did] = bundle

    # EcoRAG max_depth is inclusive; upstream excludes depth >= 5.
    reference = RetrievalConfig(
        threshold=ThresholdConfig(beta=.9, gamma=.8, theta_min=.3, k_min=1,
                                  k_max=7, policy=ThresholdPolicy.HISEM_REFERENCE),
        max_depth=4, max_results=15, cap_leaf_results=True)
    arms = {
        "bounded_control": (config, 4000, 6),
        "hisem_reference_compact": (reference, 4000, 6),
        "hisem_reference_extended": (reference, 8000, 30),
    }
    methods = tuple(arms)
    results = {name: [] for name in methods}
    for i, case in enumerate(cases):
        did, question = case.document_id, case.question
        index = bundles[did].index
        t = perf_counter()
        query_vector = embedding.embed_query(question)
        validate_embedding(query_vector, embedding.config)
        query_seconds = perf_counter() - t
        proxy = FixedQueryEmbedding(embedding.config, question, query_vector)
        print("QUESTION:", question, flush=True)
        for method in methods[i % 3:] + methods[:i % 3]:
            cfg, chars, passages = arms[method]
            start = perf_counter()
            retrieval = HierarchicalRetriever(index, proxy, cfg).retrieve(did, question)
            items = retrieval.passages
            if method == "bounded_control":
                expected = old[(did, case.question_id)]["diagnostics"]["initial_passages"]
                if [x.passage.passage_id for x in items] != [x["passage"]["passage_id"] for x in expected]:
                    raise ValueError("Bounded control differs from frozen source")
            # EcoRAG internal nodes lack original page_content. Do not silently
            # substitute summaries or invent a non-leaf answer fallback.
            final, omitted = pack_whole_nodes(items, chars, passages)
            offset = len(llm.generation_metadata)
            answer, citations, error, attempts, prompt_lengths = direct_with_titles(llm, question, final)
            seconds = perf_counter() - start
            by_id = {x.passage.passage_id: x.passage for x in final}
            cited = source_units(s for pid in citations for s in by_id[pid].source_spans)
            row = {
                "document_id": did, "question_id": case.question_id, "question": question,
                "prediction": answer, "error": error,
                "answer_f1": 0.0 if error else max(answer_f1(answer, r.answer) for r in case.references),
                "evidence": {"retrieved": score_units(case, retrieved_units(items)),
                             "final": score_units(case, retrieved_units(final)),
                             "cited": score_units(case, cited)},
                "retrieved_node_ids": [m.node.node_id for m in retrieval.leaf_matches],
                "fallback_node_ids": [m.node.node_id for m in retrieval.fallback_nodes],
                "omitted_node_ids": omitted,
                "retrieved_passage_ids": [x.passage.passage_id for x in items],
                "final_passage_ids": [x.passage.passage_id for x in final],
                "cited_passage_ids": list(citations),
                "context_chars": len(serialize_evidence(final)),
                "similarity_evaluations": retrieval.similarity_evaluations,
                "seconds": seconds, "query_embedding_seconds": query_seconds,
                "llm_calls": attempts, "prompt_chars_per_attempt": prompt_lengths,
                "generation_metadata": llm.generation_metadata[offset:],
                "final_evidence": [asdict(x) for x in final],
            }
            results[method].append(row)
            print(method, "F1:", round(row["answer_f1"], 4),
                  "recall:", row["evidence"]["final"]["recall"], flush=True)
    report = {
        "experiment": "hisem_reference_policy_whole_node_context",
        "source_sha256": digest(args.source), "audit": source["audit"],
        "bundles": source["bundles"], "llm_model": LLM_MODEL, "llm_revision": LLM_REVISION,
        "embedding_config": asdict(embedding.config),
        "configuration": {"arms": {k: {"retrieval": asdict(v[0]),
                            "max_context_chars": v[1], "max_passages": v[2]}
                            for k, v in arms.items()},
                          "answer_max_tokens": 256, "temperature": 0.0,
                          "assumed_model_context_tokens": 4096,
                          "context_packing": "whole_node_rank_order_skip_nonfitting",
                          "evidence_prompt": "original_text_with_section_path"},
        "summary": {k: summarize(v) for k, v in results.items()},
        "scorable_evidence_questions": {k: sum(r["evidence"]["final"]["recall"] is not None for r in v)
                                       for k, v in results.items()},
        "results": results,
        "limitations": [
            "Nine development questions; not held-out or exact HiSem-RAG replication.",
            "Same frozen EcoRAG representation and Qwen2.5-3B instead of GLM-4-Flash.",
            "Reference threshold policy, inclusive depth 4, cap at 15 leaves before context packing.",
            "Whole-node packing may skip a relevant large node; compact and extended passage limits differ.",
            "Non-leaf original page_content is unavailable in EcoRAG; fallback is recorded, not used.",
            "Original reference sibling traversal order can differ in tied global ranks.",
            "Character cap is not a tokenizer guarantee; metadata cannot rule out silent server truncation.",
            "Heading-only references excluded from paragraph evidence scores; all questions scored for answer F1.",
            "Prompt includes section paths unlike B14; compare arms internally.",
            "Query embedding timing separate; no assessor or expansion; citation identity is not entailment."
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
