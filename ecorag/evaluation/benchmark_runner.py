"""Execute cases through a runtime accepting only document ID and question."""
from ecorag.evaluation.evaluator import evaluate_result
from ecorag.evaluation.aggregation import aggregate

def run_benchmark(cases, runtime, *, llm=None):
    cases = tuple(cases)
    if not cases:
        raise ValueError("No evaluation cases.")
    keys = [(c.document_id, c.question_id) for c in cases]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate evaluation question.")
    rows = []
    for case in cases:
        metadata = getattr(llm, "generation_metadata", None)
        start = len(metadata) if metadata is not None else 0
        # Runtime receives no reference annotations.
        result = runtime.run(case.document_id, case.question)
        row = evaluate_result(case, result)
        calls = metadata[start:] if metadata is not None else None
        row["generation_metadata"] = calls
        for key in ("prompt_tokens", "completion_tokens"):
            row[key] = (sum(c[key] for c in calls)
                        if calls is not None and len(calls) == result.metrics.llm_calls
                        and all(isinstance(c.get(key), int) for c in calls) else None)
        rows.append(row)
    return {"results": rows, "summary": aggregate(rows)}
