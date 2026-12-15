"""B16.7: matched-budget answer generation from frozen upstream HiSem rankings.

No indexing, retrieval, or evidence recovery. QASPER adaptation of generation,
not the original EleQA prompt. Reuse the B15 direct prompt and scoring.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
import json

from scripts.run_hisem_qasper_retrieval import read, sha, write, REV, PARAMS
from scripts.run_hisem_reference import direct_with_titles, score_units
from scripts.run_pilot_baselines import select_context, summarize
from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
from ecorag.offline.hisem_artifacts import build_hisem_artifact
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import retrieved_units, source_units
from ecorag.online.retrieval_types import RetrievedPassage
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextConfig
from ecorag.models.llm_client import OpenAICompatibleLLM

MODEL = "qwen2.5:3b"
MODEL_REV = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"


def restore_candidates(row, tree, mapping, adapted):
    """Replay rank order, then passage source order within each section."""
    by_unit = {}
    for p in sorted(adapted.passages.passages, key=lambda p: p.order_index):
        ids = {s.source_unit_id for s in p.source_spans}
        if len(ids) != 1:
            raise ValueError("Unexpected multi-unit benchmark passage")
        by_unit.setdefault(next(iter(ids)), []).append(p)
    items, seen, sections = [], set(), set()
    for m in row["matches"][:PARAMS["max_results"]]:
        nid = m["node_id"]
        n = tree[nid]
        if nid in sections or m["title"] != n["title"] or m["content_chars"] != len(n["page_content"]):
            raise ValueError("Invalid saved node ranking")
        sections.add(nid)
        for span in mapping[nid]:
            uid = span["source_unit_id"]
            if uid in seen or uid not in by_unit:
                raise ValueError("Invalid ranked source unit: " + uid)
            seen.add(uid)
            for p in by_unit[uid]:
                items.append(RetrievedPassage(passage=p, score=m["score"], node_id=p.node_id))
    if seen != set(row["top15_source_ids"]) or retrieved_units(items) != seen:
        raise ValueError("Replayed source coverage differs from retrieval report")
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("experiments/qasper/hisem_original_retrieval_001.json"))
    p.add_argument("--artifacts", type=Path, default=Path("data/indexed/hisem_qasper_v2"))
    p.add_argument("--dataset", type=Path, default=Path("data/benchmarks/qasper/qasper-dev-v0.3.json"))
    p.add_argument("--manifest", type=Path, default=Path("configs/benchmarks/qasper_pilot_v0.3.json"))
    p.add_argument("--server", default="http://127.0.0.1:11434")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    previous = read(a.source)
    if (previous["experiment"] != "upstream_hisem_qasper_retrieval_only"
            or previous["upstream_revision"] != REV or previous["retrieval"] != PARAMS):
        raise ValueError("Unexpected retrieval report")
    for key, path in (("dataset_sha256", a.dataset), ("manifest_sha256", a.manifest)):
        if sha(path) != previous[key]:
            raise ValueError("Changed benchmark input: " + key)
    manifest = read(a.manifest)
    loader = QasperDatasetLoader(a.dataset)
    cases, issues = prepare_cases(loader, manifest)
    if not cases or any(i["status"] != "heading_match" for i in issues):
        raise ValueError("Empty cohort or blocking mapping issue")
    keys = {(c.document_id, c.question_id) for c in cases}
    old = {(r["document_id"], r["question_id"]): r for r in previous["results"]}
    if keys != set(old) or len(keys) != len(cases) or len(old) != len(previous["results"]):
        raise ValueError("Cohort mismatch")
    inputs = {}
    for d in manifest["documents"]:
        paper, did = d["paper_id"], d["document_id"]
        folder = a.artifacts / paper
        tree_path = folder / (paper + "_processed.json")
        map_path = folder / "source_map.json"
        metrics = read(folder / "metrics.json")
        if (metrics != previous["artifacts"][did] or sha(tree_path) != metrics["tree_sha256"]
                or sha(map_path) != metrics["source_map_sha256"]):
            raise ValueError("Frozen artifact changed: " + paper)
        adapted = QasperDocumentAdapter().adapt(loader.get_document(paper), max_chars=manifest["passage_max_chars"])
        expected = build_hisem_artifact(adapted)
        tree, mapping = read(tree_path), read(map_path)
        if (expected.content_hash != d["content_hash"] or mapping != expected.source_map
                or set(tree) != set(expected.nodes)):
            raise ValueError("Artifact provenance mismatch")
        for nid, n in tree.items():
            for k in ("id", "parent_id", "level", "title", "page_content", "children", "embedding"):
                if n[k] != expected.nodes[nid][k]:
                    raise ValueError("Changed node: " + nid)
        inputs[did] = tree, mapping, adapted
    # Validate all candidates before calling any model.
    candidates = {}
    for c in cases:
        key = (c.document_id, c.question_id)
        row = old[key]
        if row["question"] != c.question:
            raise ValueError("Question text mismatch")
        candidates[key] = restore_candidates(row, *inputs[c.document_id])
        if score_units(c, retrieved_units(candidates[key])) != row["top15_evidence"]:
            raise ValueError("Saved evidence score mismatch")
    url = a.server.rstrip("/")
    with urlopen(url + "/api/tags", timeout=15) as response:
        tags = json.load(response)
    if {m["name"]: m["digest"].removeprefix("sha256:") for m in tags["models"]}.get(MODEL) != MODEL_REV:
        raise ValueError("Unexpected model digest")
    llm = OpenAICompatibleLLM(model_name=MODEL, base_url=url + "/v1", api_key="ollama",
                              temperature=0.0, json_mode=True, timeout=300.0)
    config = ContextConfig(max_passages=6, max_context_chars=4000)
    results = []
    for c in cases:
        key = (c.document_id, c.question_id)
        row = old[key]
        items = candidates[key]
        start = perf_counter()
        final = select_context(items, config)
        offset = len(llm.generation_metadata)
        answer, citations, error, attempts, lengths = direct_with_titles(llm, c.question, final)
        elapsed = perf_counter() - start
        by_id = {x.passage.passage_id: x.passage for x in final}
        cited = source_units(s for pid in citations for s in by_id[pid].source_spans)
        result = {
            "document_id": c.document_id, "question_id": c.question_id,
            "question": c.question, "prediction": answer, "error": error,
            "answer_f1": 0.0 if error else max(answer_f1(answer, ref.answer) for ref in c.references),
            "evidence": {"retrieved": score_units(c, retrieved_units(items)),
                         "final": score_units(c, retrieved_units(final)),
                         "cited": score_units(c, cited)},
            "retrieved_node_ids": [m["node_id"] for m in row["matches"]],
            "retrieved_passage_ids": [x.passage.passage_id for x in items],
            "final_passage_ids": [x.passage.passage_id for x in final],
            "cited_passage_ids": list(citations),
            "context_chars": len(serialize_evidence(final)),
            "native_top15_context_chars": row["top15_context_chars"],
            "similarity_evaluations": 0, "embedding_calls": 0,
            "source_retrieval_similarity_evaluations": row["similarity_evaluations"],
            "source_retrieval_embedding_calls": row["embedding_calls"],
            "source_retrieval_seconds": row["seconds"],
            "seconds": elapsed, "llm_calls": attempts,
            "prompt_chars_per_attempt": lengths,
            "generation_metadata": llm.generation_metadata[offset:],
            "final_evidence": [asdict(x) for x in final],
        }
        results.append(result)
        print(c.question, "F1:", round(result["answer_f1"], 4),
              "final recall:", result["evidence"]["final"]["recall"], flush=True)
    report = {
        "experiment": "upstream_hisem_matched_context_answer_replay",
        "source_sha256": sha(a.source), "upstream_revision": REV,
        "dataset_sha256": previous["dataset_sha256"], "manifest_sha256": previous["manifest_sha256"],
        "artifacts": previous["artifacts"], "llm_model": MODEL, "llm_revision": MODEL_REV,
        "configuration": {"context": asdict(config), "answer_max_tokens": 256, "temperature": 0.0,
                          "packing": "section_rank_then_original_passage_order",
                          "prompt": "B15 direct_with_titles", "assumed_model_context_tokens": 4096},
        "retrieval_summary": previous["summary"], "summary": summarize(results), "results": results,
        "limitations": [
            "Generation-only replay; timing and similarity counts exclude historical retrieval.",
            "QASPER-adapted prompt and common passage budget, not native unbounded top-15 generation.",
            "Passages retain original adapter IDs; retrieved sections determine candidate membership.",
            "No evidence recovery, query decomposition or extra ranking.",
            "Nine development questions; no held-out result.",
            "Citation identity is not entailment; token metadata cannot rule out silent truncation.",
            "Source-unit overlap is not proof of exact answer-bearing span coverage."
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write(a.output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
