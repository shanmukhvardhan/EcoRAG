
"""Real-model validation of bounded semantic enrichment.

This experiment exercises:
- Normal single-call leaf enrichment.
- Oversized leaf evidence batching.
- Multi-stage parent aggregation.
- Prompt character-budget enforcement.
- Original source preservation.
- Structured output validation.

Existing document indexes are not modified.
"""

import argparse
import json
import sys
import time

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from run_real_model_smoke_test import (
    build_models,
    verify_model_availability,
    LLM_MODEL,
    LLM_REVISION,
)

from ecorag.offline.semantic_enricher import (
    SemanticEnricher,
    _leaf_prompt,
    _parent_prompt,
)

from ecorag.offline.prompt_budget import (
    DEFAULT_PROMPT_CHAR_BUDGET,
    partition_by_prompt_budget,
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

PROMPT_BUDGET = 3000

MAX_OUTPUT_TOKENS = 600

MAX_RETRIES = 1

MAX_AGGREGATION_ROUNDS = 16


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def make_node(node_id, title):

    return SimpleNamespace(
        node_id=node_id,
        local_title=title,
        title_path=[
            "Controlled Research Document",
            title,
        ],
    )


# --------------------------------------------------
# Actual model-call monitoring
# --------------------------------------------------

class RecordingLLM:
    """Forward requests to the real model and record calls."""

    def __init__(self, model):

        self.model = model
        self.calls = []

    def generate(self, prompt, max_tokens=600):

        require(
            len(prompt) <= PROMPT_BUDGET,
            "An oversized prompt reached the model wrapper.",
        )

        entry = {
            "call_number": len(self.calls) + 1,
            "prompt_chars": len(prompt),
            "max_output_tokens": max_tokens,
            "prompt": prompt,
        }

        self.calls.append(entry)

        start = time.perf_counter()

        try:

            response = self.model.generate(
                prompt,
                max_tokens=max_tokens,
            )

            entry["response"] = response
            entry["status"] = "returned"

            return response

        except Exception as exc:

            entry["status"] = "failed"
            entry["error"] = str(exc)

            raise

        finally:

            entry["elapsed_seconds"] = round(
                time.perf_counter() - start,
                3,
            )

            print(
                f"  Model call {entry['call_number']} | "
                f"Prompt: {len(prompt)} chars | "
                f"Time: {entry['elapsed_seconds']}s | "
                f"Status: {entry['status']}"
            )


class RecordingEnricher(SemanticEnricher):
    """Record successful logical enrichment tasks.

    Actual model calls, including retries, are separately
    recorded by RecordingLLM.
    """

    def __init__(self, llm):

        super().__init__(
            llm=llm,
            max_tokens=MAX_OUTPUT_TOKENS,
            max_retries=MAX_RETRIES,
            prompt_char_budget=PROMPT_BUDGET,
            max_aggregation_rounds=MAX_AGGREGATION_ROUNDS,
        )

        self.completed_tasks = []

    def _generate_enrichment(self, prompt, node_id):

        summary, key_points = (
            super()._generate_enrichment(
                prompt,
                node_id,
            )
        )

        self.completed_tasks.append(
            {
                "node_id": node_id,
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "summary": summary,
                "key_points": key_points,
            }
        )

        return summary, key_points


# --------------------------------------------------
# Controlled research evidence
# --------------------------------------------------

def create_large_evidence():

    paragraphs = [
        (
            "The controlled retrieval experiment used "
            "120 research documents. Each document was "
            "processed into original evidence passages "
            "with source identifiers and character offsets."
        ),
        (
            "The hierarchical index contained document roots, "
            "section nodes and evidence leaves. Internal nodes "
            "stored semantic summaries and knowledge points."
        ),
        (
            "The embedding model produced 1024-dimensional "
            "vectors. Every stored vector was checked for "
            "finite values and unit-length normalization."
        ),
        (
            "The evaluation separated question requirements "
            "before measuring evidence completeness. Missing "
            "requirements triggered targeted retrieval."
        ),
        (
            "The experimental protocol preserved the original "
            "source text. Generated summaries were used for "
            "navigation rather than authoritative evidence."
        ),
        (
            "The benchmark recorded retrieval recall, answer "
            "quality, model calls and response latency. "
            "Gold annotations were isolated from runtime prompts."
        ),
    ]

    sections = []

    for index in range(24):

        paragraph = paragraphs[
            index % len(paragraphs)
        ]

        sections.append(
            f"Research observation {index + 1:02d}: "
            f"{paragraph}"
        )

    return "\n\n".join(sections)


def create_parent_children():

    topics = [
        "Document extraction",
        "Structure detection",
        "Hierarchy construction",
        "Evidence provenance",
        "Semantic enrichment",
        "Node embeddings",
        "Hierarchical retrieval",
        "Requirement decomposition",
        "Evidence assessment",
        "Adaptive expansion",
        "Answer generation",
        "Benchmark evaluation",
    ]

    children = []

    for index, topic in enumerate(topics):

        summary = (
            f"The {topic.lower()} module is component "
            f"{index + 1} of the controlled research system. "
            "Its implementation uses deterministic validation "
            "and preserves the original source identifiers. "
            "The module records processing diagnostics, "
            "rejects invalid inputs and maintains consistent "
            "interfaces with other system components."
        )

        children.append(
            SimpleNamespace(
                local_title=topic,
                summary=summary,
                key_points=[
                    f"Component identifier: {index + 1}.",
                    "Source provenance is preserved.",
                    "Validation results are recorded.",
                ],
            )
        )

    return children


# --------------------------------------------------
# Common validation
# --------------------------------------------------

def validate_output(summary, key_points):

    require(
        isinstance(summary, str)
        and bool(summary.strip()),
        "Summary is empty or invalid.",
    )

    require(
        isinstance(key_points, list),
        "Knowledge points are not a list.",
    )

    require(
        all(
            isinstance(point, str)
            and bool(point.strip())
            for point in key_points
        ),
        "Invalid knowledge point.",
    )


def collect_metrics(
    name,
    recorder,
    enricher,
    summary,
    key_points,
    elapsed,
):

    validate_output(summary, key_points)

    require(
        bool(recorder.calls),
        "No actual model calls were recorded.",
    )

    lengths = [
        call["prompt_chars"]
        for call in recorder.calls
    ]

    require(
        max(lengths) <= PROMPT_BUDGET,
        "Prompt budget violation detected.",
    )

    require(
        len(recorder.calls)
        == enricher._llm_call_count,
        "Model-call counter mismatch.",
    )

    require(
        len(recorder.calls)
        == len(enricher.completed_tasks)
        + enricher._retry_count,
        "Logical-task and retry counter mismatch.",
    )

    return {
        "experiment": name,
        "status": "passed",
        "summary": summary,
        "key_points": key_points,
        "llm_call_count": len(recorder.calls),
        "logical_task_count": len(
            enricher.completed_tasks
        ),
        "retry_count": enricher._retry_count,
        "prompt_lengths": lengths,
        "maximum_prompt_chars": max(lengths),
        "prompt_budget": PROMPT_BUDGET,
        "all_prompts_within_budget": True,
        "structured_output_verified": True,
        "elapsed_seconds": round(elapsed, 3),
    }


# --------------------------------------------------
# Test 1: Small leaf
# --------------------------------------------------

def test_small_leaf(recorder, enricher):

    node = make_node(
        "small-leaf",
        "Embedding Configuration",
    )

    passages = [
        SimpleNamespace(
            original_text=(
                "The embedding model produces "
                "1024-dimensional normalized vectors."
            )
        )
    ]

    original = deepcopy(passages)

    expected_prompt = _leaf_prompt(
        node,
        passages,
    )

    require(
        len(expected_prompt) <= PROMPT_BUDGET,
        "Small test input unexpectedly exceeds budget.",
    )

    start = time.perf_counter()

    summary, points = (
        enricher._enrich_leaf_bounded(
            node,
            passages,
        )
    )

    elapsed = time.perf_counter() - start

    require(
        len(enricher.completed_tasks) == 1,
        "Small leaf did not use one logical task.",
    )

    require(
        recorder.calls[0]["prompt"] == expected_prompt,
        "Small leaf prompt changed.",
    )

    require(
        passages == original,
        "Original small-leaf evidence changed.",
    )

    metrics = collect_metrics(
        "small_leaf",
        recorder,
        enricher,
        summary,
        points,
        elapsed,
    )

    metrics.update(
        {
            "original_prompt_chars": len(
                expected_prompt
            ),
            "single_logical_task_verified": True,
            "original_source_unchanged": True,
        }
    )

    return metrics


# --------------------------------------------------
# Test 2: Oversized leaf
# --------------------------------------------------

def test_large_leaf(recorder, enricher):

    node = make_node(
        "large-leaf",
        "Retrieval Research Observations",
    )

    source = create_large_evidence()

    passages = [
        SimpleNamespace(
            original_text=source,
        )
    ]

    original = deepcopy(passages)

    full_prompt = _leaf_prompt(
        node,
        passages,
    )

    require(
        len(full_prompt) > PROMPT_BUDGET,
        "Large leaf does not exceed the budget.",
    )

    print("  Original evidence chars:", len(source))
    print("  Unbounded prompt chars:", len(full_prompt))

    start = time.perf_counter()

    summary, points = (
        enricher._enrich_leaf_bounded(
            node,
            passages,
        )
    )

    elapsed = time.perf_counter() - start

    leaf_tasks = [
        task
        for task in enricher.completed_tasks
        if "SOURCE CONTENT:\n" in task["prompt"]
    ]

    aggregation_tasks = [
        task
        for task in enricher.completed_tasks
        if "CHILD SECTION INFORMATION:" in task["prompt"]
    ]

    require(
        len(leaf_tasks) > 1,
        "Oversized evidence was not batched.",
    )

    require(
        bool(aggregation_tasks),
        "Evidence batches were not aggregated.",
    )

    # Reconstruct evidence from successful logical leaf tasks.
    # Retry prompts are excluded from reconstruction.
    reconstructed = "".join(
        task["prompt"].split(
            "SOURCE CONTENT:\n",
            1,
        )[1].split(
            "\n\nTasks:",
            1,
        )[0]
        for task in leaf_tasks
    )

    require(
        reconstructed == source,
        "Batched source reconstruction differs.",
    )

    require(
        passages == original,
        "Stored source evidence was modified.",
    )

    metrics = collect_metrics(
        "large_leaf",
        recorder,
        enricher,
        summary,
        points,
        elapsed,
    )

    metrics.update(
        {
            "original_source_chars": len(source),
            "original_prompt_chars": len(full_prompt),
            "source_batch_count": len(leaf_tasks),
            "aggregation_task_count": len(
                aggregation_tasks
            ),
            "source_reconstruction_verified": True,
            "original_source_unchanged": True,
        }
    )

    return metrics


# --------------------------------------------------
# Test 3: Oversized parent
# --------------------------------------------------

def test_large_parent(recorder, enricher):

    node = make_node(
        "large-parent",
        "Complete Research Architecture",
    )

    children = create_parent_children()

    original = deepcopy(children)

    full_prompt = _parent_prompt(
        node,
        children,
    )

    require(
        len(full_prompt) > PROMPT_BUDGET,
        "Parent input does not exceed the budget.",
    )

    expected_batches = partition_by_prompt_budget(
        children,
        lambda batch: _parent_prompt(
            node,
            batch,
        ),
        PROMPT_BUDGET,
    )

    require(
        len(expected_batches) > 1,
        "Parent input does not require batching.",
    )

    print("  Original children:", len(children))
    print("  Unbounded prompt chars:", len(full_prompt))
    print("  Expected first-round batches:", len(expected_batches))

    start = time.perf_counter()

    summary, points = (
        enricher._enrich_parent_bounded(
            node,
            children,
        )
    )

    elapsed = time.perf_counter() - start

    expected_prompts = [
        _parent_prompt(
            node,
            batch,
        )
        for batch in expected_batches
    ]

    actual_first_round = [
        task["prompt"]
        for task in enricher.completed_tasks[
            :len(expected_batches)
        ]
    ]

    require(
        actual_first_round == expected_prompts,
        "First-round parent inputs changed or were omitted.",
    )

    require(
        len(enricher.completed_tasks)
        > len(expected_batches),
        "Final parent aggregation did not occur.",
    )

    require(
        children == original,
        "Original child representations changed.",
    )

    metrics = collect_metrics(
        "large_parent",
        recorder,
        enricher,
        summary,
        points,
        elapsed,
    )

    metrics.update(
        {
            "original_child_count": len(children),
            "original_prompt_chars": len(full_prompt),
            "first_round_batch_count": len(
                expected_batches
            ),
            "subsequent_aggregation_tasks": (
                len(enricher.completed_tasks)
                - len(expected_batches)
            ),
            "all_original_children_submitted": True,
            "original_children_unchanged": True,
        }
    )

    return metrics


# --------------------------------------------------
# Experiment runner
# --------------------------------------------------

def run_test(name, test_function, model, output):

    print("\n" + "=" * 65)
    print("EXPERIMENT:", name)
    print("=" * 65)

    recorder = RecordingLLM(model)

    enricher = RecordingEnricher(recorder)

    start = time.perf_counter()

    try:

        metrics = test_function(
            recorder,
            enricher,
        )

    except Exception as exc:

        metrics = {
            "experiment": name,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "llm_call_count": len(recorder.calls),
            "retry_count": enricher._retry_count,
            "elapsed_seconds": round(
                time.perf_counter() - start,
                3,
            ),
        }

        print("FAILED:", str(exc))

    finally:

        write_json(
            output / f"{name}_trace.json",
            {
                "actual_model_calls": recorder.calls,
                "completed_logical_tasks": (
                    enricher.completed_tasks
                ),
            },
        )

    write_json(
        output / f"{name}_metrics.json",
        metrics,
    )

    print("Status:", metrics["status"].upper())
    print("LLM calls:", metrics["llm_call_count"])
    print("Retries:", metrics["retry_count"])

    if metrics["status"] == "passed":

        print(
            "Maximum prompt chars:",
            metrics["maximum_prompt_chars"],
        )

        print("Prompt budget: VERIFIED")
        print("Structured output: VERIFIED")

    return metrics


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Real-model bounded enrichment validation."
        )
    )

    parser.add_argument(
        "--output",
        default=(
            "data/experiments/"
            "bounded_enrichment_real_model_001"
        ),
    )

    args = parser.parse_args()

    output = (
        PROJECT_ROOT / args.output
    ).resolve()

    if output.exists():

        raise FileExistsError(
            f"Experiment directory already exists: {output}"
        )

    print("=" * 65)
    print("ECORAG BOUNDED ENRICHMENT REAL-MODEL VALIDATION")
    print("=" * 65)

    print("LLM:", LLM_MODEL)

    print(
        "Production prompt budget:",
        DEFAULT_PROMPT_CHAR_BUDGET,
    )

    print("Experimental prompt budget:", PROMPT_BUDGET)

    print("Maximum output tokens:", MAX_OUTPUT_TOKENS)

    llm, embedding_model = build_models()

    verify_model_availability(
        llm,
        embedding_model,
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    tests = [
        ("small_leaf", test_small_leaf),
        ("large_leaf", test_large_leaf),
        ("large_parent", test_large_parent),
    ]

    results = []

    for name, test_function in tests:

        result = run_test(
            name,
            test_function,
            llm,
            output,
        )

        results.append(result)

    passed = sum(
        result["status"] == "passed"
        for result in results
    )

    failed = len(results) - passed

    report = {
        "experiment": "bounded_enrichment_real_model",
        "purpose": "controlled_engineering_validation",
        "llm": LLM_MODEL,
        "expected_llm_revision": LLM_REVISION,
        "production_prompt_char_budget": (
            DEFAULT_PROMPT_CHAR_BUDGET
        ),
        "experimental_prompt_char_budget": PROMPT_BUDGET,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_retries": MAX_RETRIES,
        "max_aggregation_rounds": MAX_AGGREGATION_ROUNDS,
        "passed_experiments": passed,
        "failed_experiments": failed,
        "total_llm_calls": sum(
            result["llm_call_count"]
            for result in results
        ),
        "total_retries": sum(
            result["retry_count"]
            for result in results
        ),
        "total_elapsed_seconds": round(
            sum(
                result["elapsed_seconds"]
                for result in results
            ),
            3,
        ),
        "results": results,
        "limitations": [
            "Synthetic controlled research evidence.",
            "Reduced experimental character budget.",
            "Character counts are not tokenizer counts.",
            "No full production context-window validation.",
            "Structured output does not guarantee factual accuracy.",
            "Private enrichment methods are tested directly.",
            "No complete index construction in this experiment.",
            "Model revision recorded as expected identity.",
        ],
    }

    report_path = output / "experiment_report.json"

    write_json(
        report_path,
        report,
    )

    print("\n" + "=" * 65)
    print("FINAL BOUNDED ENRICHMENT REPORT")
    print("=" * 65)

    print("Passed experiments:", passed)
    print("Failed experiments:", failed)
    print("Total LLM calls:", report["total_llm_calls"])
    print("Total retries:", report["total_retries"])

    print(
        "Total elapsed seconds:",
        report["total_elapsed_seconds"],
    )

    print("Report:", report_path)

    if failed:

        print(
            "\nVALIDATION COMPLETED WITH FAILURES"
        )

        return 1

    print(
        "\nBOUNDED ENRICHMENT VALIDATION PASSED"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
