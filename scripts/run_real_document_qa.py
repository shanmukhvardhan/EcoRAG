"""Run EcoRAG question answering on a validated PDF index."""

import argparse
import json
import sys

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from ecorag.models.llm_client import OpenAICompatibleLLM

from ecorag.models.embedding_client import (
    OpenAICompatibleEmbeddingModel,
)

from ecorag.storage.index_bundle import load_index_bundle

from ecorag.core.validation import (
    validate_embedding_compatibility,
)

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.expansion_types import ExpansionConfig

from ecorag.online.context_types import ContextConfig

from ecorag.online.qa_pipeline import EcoRAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLM_MODEL = "qwen2.5:3b"

LLM_REVISION = (
    "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603"
    "d46168015c9e4b"
)

EMBEDDING_MODEL = "bge-m3:latest"

EMBEDDING_REVISION = (
    "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02"
    "837e43f2146bab"
)


def verify_model_digests(server_url):

    with urlopen(
        f"{server_url.rstrip('/')}/api/tags",
        timeout=15,
    ) as response:
        data = json.load(response)

    models = {
        item["name"]: item["digest"]
        for item in data["models"]
    }

    expected = {
        LLM_MODEL: LLM_REVISION,
        EMBEDDING_MODEL: EMBEDDING_REVISION,
    }

    for name, digest in expected.items():

        actual = models.get(name)

        if actual != digest:
            raise RuntimeError(
                f"Model revision mismatch for {name}: "
                f"expected {digest}, received {actual}"
            )

        print(f"Model verified: {name}")


def passage_record(item):

    passage = item.passage

    return {
        "passage_id": passage.passage_id,
        "node_id": passage.node_id,
        "section_path": list(passage.section_path),
        "score": item.score,
        "original_text": passage.original_text,
        "source_spans": [
            asdict(span)
            for span in passage.source_spans
        ],
    }


def display_passages(label, passages):

    print(f"\n{label}")
    print("-" * 65)

    if not passages:
        print("No passages retrieved.")
        return

    for item in passages:

        passage = item.passage

        pages = sorted({
            span.page_number
            for span in passage.source_spans
            if hasattr(span, "page_number")
        })

        print("\nPassage:", passage.passage_id)

        print(
            "Section:",
            " > ".join(passage.section_path),
        )

        print("PDF pages:", pages)
        print("Similarity:", round(item.score, 6))

        print(
            "Evidence:",
            passage.original_text,
        )


def display_coverage(label, coverage):

    print(f"\n{label}")
    print("-" * 65)

    for assessment in coverage.assessments:

        print(
            assessment.requirement_id,
            "|",
            assessment.status.value,
        )

        print(
            "Supporting passages:",
            assessment.supporting_passage_ids,
        )

        print("Rationale:", assessment.rationale)

    print(
        "Estimated coverage:",
        f"{coverage.estimated_coverage:.1%}",
    )

    print("Fallback:", coverage.used_fallback)
    print("Validation error:", coverage.error)


def make_report(result, bundle, args):

    return {
        "experiment": "real_document_qa",
        "document_id": bundle.document_id,
        "document_version": bundle.document_version,
        "document_hash": bundle.document.content_hash,
        "question": result.question,
        "llm_model": LLM_MODEL,
        "llm_revision": LLM_REVISION,
        "embedding_config": asdict(
            bundle.index.get_embedding_config(
                bundle.document_id
            )
        ),
        "configuration": {
            "initial_k_max": args.k_max,
            "initial_max_passages": args.initial_limit,
            "expansion_rounds": args.rounds,
            "branches_per_requirement": args.branches,
            "max_node_evaluations": args.node_budget,
            "max_new_passages": args.passage_budget,
            "expansion_context_chars": args.expansion_chars,
            "final_context_chars": args.context_chars,
            "final_max_passages": args.final_limit,
        },
        "decomposition": asdict(
            result.decomposition
        ),
        "initial_evidence": [
            passage_record(item)
            for item in result.initial_retrieval.passages
        ],
        "initial_coverage": asdict(
            result.initial_coverage
        ),
        "pruned_branch_ids": (
            result.initial_retrieval.pruned_branch_ids
        ),
        "retrieval_traces": [
            asdict(trace)
            for trace in result.initial_retrieval.traces
        ],
        "expansion": {
            "performed": (
                result.expansion.expansion_performed
            ),
            "recovered_passage_ids": (
                result.expansion.recovered_passage_ids
            ),
            "stop_reason": (
                result.expansion.stop_reason.value
            ),
            "rounds": [
                asdict(item)
                for item in result.expansion.rounds
            ],
        },
        "expanded_coverage": asdict(
            result.expansion.final_coverage
        ),
        "expanded_evidence": [
            passage_record(item)
            for item in result.expansion.passages
        ],
        "final_evidence": [
            passage_record(item)
            for item in result.final_context.passages
        ],
        "final_coverage": asdict(
            result.final_coverage
        ),
        "answer": asdict(result.answer),
        "metrics": asdict(result.metrics),
        "total_similarity_evaluations": (
            result.metrics.total_similarity_evaluations
        ),
    }


def parse_args():

    parser = argparse.ArgumentParser(
        description="EcoRAG real-document QA runner."
    )

    parser.add_argument(
        "--bundle",
        default="data/indexed/raptor_real_model_v2",
    )

    parser.add_argument(
        "--question",
        required=True,
    )

    parser.add_argument(
        "--server",
        default="http://127.0.0.1:11434",
    )

    parser.add_argument(
        "--k-max",
        type=int,
        default=7,
    )

    parser.add_argument(
        "--initial-limit",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--branches",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--node-budget",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--passage-budget",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--expansion-chars",
        type=int,
        default=6000,
    )

    parser.add_argument(
        "--context-chars",
        type=int,
        default=4000,
    )

    parser.add_argument(
        "--final-limit",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    return parser.parse_args()


def main():

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    args = parse_args()

    started = perf_counter()

    print("=" * 65)
    print("ECORAG - REAL DOCUMENT QUESTION ANSWERING")
    print("=" * 65)

    bundle_path = (
        PROJECT_ROOT / args.bundle
    ).resolve()

    output_path = None

    if args.output:
        output_path = (
            PROJECT_ROOT / args.output
        ).resolve()

        if output_path.exists():
            raise FileExistsError(output_path)

    print("\n[1/5] Loading and validating index bundle")

    bundle = load_index_bundle(bundle_path)

    index = bundle.index
    document_id = bundle.document_id
    document = bundle.document

    nodes = list(
        index.iter_nodes(document_id)
    )

    leaves = [
        node for node in nodes
        if node.is_leaf
    ]

    passage_count = sum(
        len(index.get_passages_for_node(node.node_id))
        for node in leaves
    )

    print("Document:", document.title)
    print("Document ID:", document_id)
    print("Version:", document.version)
    print("Pages:", document.page_count)
    print("Nodes:", len(nodes))
    print("Evidence passages:", passage_count)
    print("Index and provenance validation: PASSED")

    print("\n[2/5] Verifying actual model revisions")

    verify_model_digests(args.server)

    base_url = f"{args.server.rstrip('/')}/v1"

    llm = OpenAICompatibleLLM(
        model_name=LLM_MODEL,
        base_url=base_url,
        api_key="ollama",
        temperature=0.0,
        timeout=120.0,
        json_mode=True,
    )

    embedding_model = OpenAICompatibleEmbeddingModel(
        model_name=EMBEDDING_MODEL,
        model_revision=EMBEDDING_REVISION,
        dimension=1024,
        base_url=base_url,
        api_key="ollama",
        batch_size=4,
        normalize=True,
    )

    validate_embedding_compatibility(
        index.get_embedding_config(document_id),
        embedding_model.config,
    )

    print("Embedding configuration:", embedding_model.config)
    print("Embedding compatibility: PASSED")

    print("\n[3/5] Initializing online pipeline")

    pipeline = EcoRAGPipeline(
        index=index,
        embedding_model=embedding_model,
        llm=llm,
        retrieval_config=RetrievalConfig(
            threshold=ThresholdConfig(
                k_max=args.k_max,
                policy=ThresholdPolicy.ECORAG_BOUNDED,
            ),
            max_results=args.initial_limit,
            cap_leaf_results=True,
        ),
        expansion_config=ExpansionConfig(
            max_rounds=args.rounds,
            branches_per_requirement=args.branches,
            max_node_evaluations=args.node_budget,
            max_new_passages=args.passage_budget,
            max_context_chars=args.expansion_chars,
        ),
        context_config=ContextConfig(
            max_passages=args.final_limit,
            max_context_chars=args.context_chars,
        ),
    )

    print("\n[4/5] Executing question answering")
    print("\nQuestion:", args.question)

    result = pipeline.run(
        document_id,
        args.question,
    )

    report = make_report(
        result,
        bundle,
        args,
    )

    report["llm_json_mode"] = True
    report["llm_generation_metadata"] = llm.generation_metadata
    report["script_elapsed_seconds"] = (
        perf_counter() - started
    )

    if output_path is not None:

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("\nExperiment saved:", output_path)


    print("\nREQUIREMENT DECOMPOSITION")
    print("-" * 65)

    for requirement in result.decomposition.requirements:

        print(
            requirement.requirement_id,
            requirement.question_component,
        )

        print(
            "Focused query:",
            requirement.focused_query,
        )

    display_passages(
        "INITIAL RETRIEVED EVIDENCE",
        result.initial_retrieval.passages,
    )

    display_coverage(
        "INITIAL EVIDENCE COVERAGE",
        result.initial_coverage,
    )

    print("\nADAPTIVE CROSS-SECTION EXPANSION")
    print("-" * 65)

    print(
        "Expansion performed:",
        result.expansion.expansion_performed,
    )

    print(
        "Recovered passages:",
        result.expansion.recovered_passage_ids,
    )

    print(
        "Stop reason:",
        result.expansion.stop_reason.value,
    )

    for round_info in result.expansion.rounds:

        print(
            "\nRound:",
            round_info.round_number,
        )

        print(
            "Targeted requirements:",
            round_info.targeted_requirement_ids,
        )

        print(
            "Explored branches:",
            round_info.explored_branch_ids,
        )

        print(
            "New passages:",
            round_info.new_passage_ids,
        )

        print(
            "Coverage before:",
            round_info.coverage_before,
        )

        print(
            "Coverage after:",
            round_info.coverage_after,
        )

    recovered_ids = set(
        result.expansion.recovered_passage_ids
    )

    display_passages(
        "RECOVERED EVIDENCE",
        [
            item
            for item in result.expansion.passages
            if item.passage.passage_id in recovered_ids
        ],
    )

    display_coverage(
        "EXPANDED EVIDENCE COVERAGE",
        result.expansion.final_coverage,
    )

    display_passages(
        "FINAL CONTEXT",
        result.final_context.passages,
    )

    display_coverage(
        "FINAL CONTEXT COVERAGE",
        result.final_coverage,
    )

    print("\nFINAL ANSWER")
    print("=" * 65)

    print(result.answer.answer)

    print(
        "\nAnswer status:",
        result.answer.status.value,
    )

    print(
        "Unresolved requirements:",
        result.answer.unresolved_requirement_ids,
    )

    print("\nORIGINAL SOURCE CITATIONS")
    print("-" * 65)

    for citation in result.answer.citations:

        print("\nPassage:", citation.passage_id)

        print(
            "Section:",
            " > ".join(citation.section_path),
        )

        for span in citation.source_spans:

            print("PDF page:", span.page_number)
            print("Source block:", span.block_id)

            print(
                "Character range:",
                span.char_start,
                span.char_end,
            )

    print("\n[5/5] Experiment metrics")
    print(json.dumps(report["metrics"], indent=2))
    print("Total similarity evaluations:", report["total_similarity_evaluations"])


if __name__ == "__main__":
    main()
