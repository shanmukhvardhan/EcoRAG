"""Run the frozen QASPER engineering pilot; audit first, infer second."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from dataclasses import asdict

from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.benchmark_runner import run_benchmark
from ecorag.storage.index_bundle import load_index_bundle
from ecorag.core.validation import validate_embedding_compatibility
from ecorag.models.llm_client import OpenAICompatibleLLM
from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel
from ecorag.online.qa_pipeline import EcoRAGPipeline
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.retrieval_types import RetrievalConfig
from ecorag.online.adaptive_threshold import ThresholdConfig, ThresholdPolicy
from ecorag.online.expansion_types import ExpansionConfig
from ecorag.online.context_types import ContextConfig
from ecorag.online.requirement_types import DecompositionConfig
from scripts.run_real_document_qa import (
    verify_model_digests, LLM_MODEL, LLM_REVISION, EMBEDDING_MODEL, EMBEDDING_REVISION,
)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/benchmarks/qasper/qasper-dev-v0.3.json")
    parser.add_argument("--manifest", default="configs/benchmarks/qasper_pilot_v0.3.json")
    parser.add_argument("--bundles", default="data/indexed/qasper_pilot_v0.3")
    parser.add_argument("--server", default="http://127.0.0.1:11434")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--answer-mode", choices=("gated", "independent"), default="gated")
    parser.add_argument("--retrieval-mode", choices=("original", "gap-aware", "gap-complementary"), default="original")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases, issues = prepare_cases(QasperDatasetLoader(args.dataset), manifest)
    expected = sum(len(d["question_ids"]) for d in manifest["documents"])
    audit = {"expected_questions": expected, "mapped_questions": len(cases),
             "issues": issues, "dataset_sha256": sha256(args.dataset),
             "manifest_sha256": sha256(args.manifest)}
    blocking = [i for i in issues if i["status"] != "heading_match"]
    audit.update({
        "heading_matches": sum(i["status"] == "heading_match" for i in issues),
        "blocking_issues": blocking,
        "evidence_metric_scope": "mapped_source_units_only",
        "heading_metrics": "not scored; original heading annotations retained",
    })
    if args.audit_only or blocking:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False)
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        if blocking:
            raise SystemExit(2)
        return
    if len(cases) != expected or not cases:
        raise ValueError("Incomplete pilot cohort.")
    verify_model_digests(args.server)
    base_url = args.server.rstrip("/") + "/v1"
    llm = OpenAICompatibleLLM(model_name=LLM_MODEL, base_url=base_url,
                              api_key="ollama", temperature=0.0, json_mode=True)
    embedding = OpenAICompatibleEmbeddingModel(
        model_name=EMBEDDING_MODEL, model_revision=EMBEDDING_REVISION,
        dimension=1024, base_url=base_url, api_key="ollama",
        batch_size=4, normalize=True)
    retrieval = RetrievalConfig(threshold=ThresholdConfig(k_max=7, policy=ThresholdPolicy.ECORAG_BOUNDED),
                                max_results=4, cap_leaf_results=True)
    expansion = ExpansionConfig(max_rounds=2, branches_per_requirement=2,
                                max_node_evaluations=100, max_new_passages=6, max_context_chars=6000)
    context = ContextConfig(max_passages=6, max_context_chars=4000)
    decomposition = DecompositionConfig(max_requirements=3)
    class ShortAnswerModel:
        def generate(self, prompt):
            return llm.generate(prompt, max_tokens=256)
    independent = (IndependentAnswerGenerator(ShortAnswerModel())
                   if args.answer_mode == "independent" else None)
    pipelines, bundles = {}, {}
    for entry in manifest["documents"]:
        path = Path(args.bundles) / entry["paper_id"]
        bundle = load_index_bundle(path)
        doc = bundle.document
        if (doc.document_id != entry["document_id"] or doc.content_hash != entry["content_hash"]
                or doc.version != "qasper-v0.3"):
            raise ValueError(f"Bundle identity mismatch: {path}")
        nodes = list(bundle.index.iter_nodes(doc.document_id))
        passages = [p for n in nodes for p in bundle.index.get_passages_for_node(n.node_id)]
        if len(nodes) != entry["node_count"] or len(passages) != entry["passage_count"]:
            raise ValueError(f"Bundle counts mismatch: {path}")
        validate_embedding_compatibility(bundle.index.get_embedding_config(doc.document_id), embedding.config)
        pipelines[doc.document_id] = EcoRAGPipeline(bundle.index, embedding, llm,
            retrieval_config=retrieval, expansion_config=expansion, context_config=context,
            decomposition_config=decomposition, independent_answer_generator=independent,
            retrieval_mode=args.retrieval_mode)
        bundles[doc.document_id] = {name: sha256(path / name) for name in ("index.json", "source_text.json")}
    class Runtime:
        def run(self, document_id, question):
            print("Evaluating:", document_id, question, flush=True)
            return pipelines[document_id].run(document_id, question)
    report = run_benchmark(cases, Runtime(), llm=llm)
    report.update({"method": "ecorag_adaptive" if independent is None else "ecorag_adaptive_independent",
                   "answer_mode": args.answer_mode, "retrieval_mode": args.retrieval_mode, "audit": audit, "bundles": bundles,
                   "llm_model": LLM_MODEL, "llm_revision": LLM_REVISION, "json_mode": True,
                   "embedding_config": asdict(embedding.config),
                   "configuration": {"retrieval": asdict(retrieval), "expansion": asdict(expansion),
                                     "context": asdict(context), "decomposition": asdict(decomposition),
                                     "answer_max_tokens": 256 if independent is not None else 1200}})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2))
    print("Saved:", output)

if __name__ == "__main__":
    main()
