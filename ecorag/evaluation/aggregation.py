"""Macro averages over a fixed evaluation cohort."""
from statistics import mean

def aggregate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No evaluation results.")
    keys = [(r["document_id"], r["question_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate evaluation question.")
    def optional_mean(values):
        present = [v for v in values if v is not None]
        return mean(present) if present else None
    return {
        "question_count": len(rows),
        "evidence_metric_scope": "mapped_source_units_only",
        "evidence_question_count": sum(r["evidence"]["initial"]["f1"] is not None for r in rows),
        "questions_with_heading_annotations": sum(bool(r.get("heading_annotations")) for r in rows),
        "answer_f1": mean(r["answer_f1"] for r in rows),
        "generation_failure_count": sum(r["generation_failure"] for r in rows),
        "evidence": {stage: {metric: optional_mean(r["evidence"][stage][metric] for r in rows)
                             for metric in ("precision", "recall", "f1")}
                     for stage in ("initial", "expanded", "final", "cited")},
        "mean_reference_recovery_gain": optional_mean(r["mean_reference_recovery_gain"] for r in rows),
        "mean_reference_context_recall_change": optional_mean(r["mean_reference_context_recall_change"] for r in rows),
        "mean_efficiency": {key: mean(r["metrics"][key] for r in rows)
                            for key in ("total_seconds", "embedding_calls", "llm_calls",
                                        "initial_estimated_coverage", "expanded_estimated_coverage",
                                        "final_estimated_coverage")},
        "mean_prompt_tokens": optional_mean(r.get("prompt_tokens") for r in rows),
        "mean_completion_tokens": optional_mean(r.get("completion_tokens") for r in rows),
        "mean_similarity_evaluations": mean(r["total_similarity_evaluations"] for r in rows),
    }
