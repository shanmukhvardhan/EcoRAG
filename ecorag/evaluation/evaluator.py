"""Evaluate QAResult after inference; never pass references to the pipeline."""
from ecorag.online.answer_types import AnswerStatus
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import evidence_score, retrieved_units, source_units
from ecorag.evaluation.evaluation_types import EvaluationCase
from dataclasses import asdict
from ecorag.online.pipeline_types import QAResult

def evaluate_result(case: EvaluationCase, result) -> dict:
    if result.document_id != case.document_id or result.question != case.question.strip():
        raise ValueError("Result does not match evaluation case.")
    status = result.answer.status
    failed = status == AnswerStatus.GENERATION_FAILED or (
        status == AnswerStatus.INSUFFICIENT_EVIDENCE and result.final_coverage.used_fallback
        and result.answer.attempts == 0
    )
    prediction = "" if failed else (
        "Unanswerable" if status == AnswerStatus.INSUFFICIENT_EVIDENCE
        else " ".join(claim.text for claim in result.answer.claims)
    )
    refs = case.references
    best_answer = max(range(len(refs)), key=lambda i: answer_f1(prediction, refs[i].answer))
    stages = {
        "initial": retrieved_units(result.initial_retrieval.passages),
        "expanded": retrieved_units(result.expansion.passages),
        "final": retrieved_units(result.final_context.passages),
        "cited": source_units(span for citation in result.answer.citations
                              for span in citation.source_spans),
    }
    # Paragraph-only scores: heading-only references cannot be scored as
    # empty evidence. Mixed references retain their mapped paragraphs.
    eligible = [i for i, ref in enumerate(refs)
                if ref.evidence_ids or not ref.heading_evidence]
    scores = {}
    for stage, units in stages.items():
        candidates = [evidence_score(units, ref.evidence_ids) for ref in refs]
        best = max(eligible, key=lambda i: candidates[i].f1) if eligible else None
        scores[stage] = {
            **(asdict(candidates[best]) if best is not None else
               {"precision": None, "recall": None, "f1": None}),
            "reference_index": best, "source_unit_ids": sorted(units)}

    # Same-reference recall differences, restricted to references with evidence.
    answerable_refs = [r for r in refs if r.evidence_ids]
    gains = [evidence_score(stages["expanded"], r.evidence_ids).recall
             - evidence_score(stages["initial"], r.evidence_ids).recall for r in answerable_refs]
    retention = [evidence_score(stages["final"], r.evidence_ids).recall
                 - evidence_score(stages["expanded"], r.evidence_ids).recall for r in answerable_refs]
    return {
        "document_id": case.document_id, "question_id": case.question_id,
        "question": case.question, "prediction": prediction,
        "answer_status": status.value, "generation_failure": failed,
        "answer_f1": 0.0 if failed else answer_f1(prediction, refs[best_answer].answer),
        "answer_reference_index": best_answer,
        "answer_reference_type": refs[best_answer].answer_type,
        "evidence": scores,
        "evidence_metric_scope": "mapped_source_units_only",
        "heading_annotations": [
            {"reference_index": i, "headings": list(ref.heading_evidence)}
            for i, ref in enumerate(refs) if ref.heading_evidence
        ],
        "paragraph_evidence_reference_count": len(eligible),
        "mean_reference_recovery_gain": sum(gains)/len(gains) if gains else None,
        "mean_reference_context_recall_change": sum(retention)/len(retention) if retention else None,
        "metrics": asdict(result.metrics),
        "total_similarity_evaluations": result.metrics.total_similarity_evaluations,
        "diagnostics": {
            "decomposition": asdict(result.decomposition),
            "initial_coverage": asdict(result.initial_coverage),
            "expanded_coverage": asdict(result.expansion.final_coverage),
            "final_coverage": asdict(result.final_coverage),
            "initial_passages": [asdict(x) for x in result.initial_retrieval.passages],
            "expanded_passages": [asdict(x) for x in result.expansion.passages],
            "final_passages": [asdict(x) for x in result.final_context.passages],
            "recovered_passage_ids": result.expansion.recovered_passage_ids,
            "omitted_passage_ids": result.final_context.omitted_passage_ids,
            "expansion_stop_reason": result.expansion.stop_reason.value,
            "expansion_rounds": [asdict(r) for r in result.expansion.rounds],
            "answer": asdict(result.answer),
        } if isinstance(result, QAResult) else None,
        "coverage_fallbacks": {"initial": result.initial_coverage.used_fallback,
                              "expanded": result.expansion.final_coverage.used_fallback,
                              "final": result.final_coverage.used_fallback},
    }
