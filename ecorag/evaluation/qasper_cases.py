"""Evaluation-only bridge to QASPER v0.3 adapter contracts."""
from ecorag.evaluation.evaluation_types import Reference, EvaluationCase
from ecorag.benchmarks.qasper_evidence import QasperEvidenceMapper
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter

def answer_reference(answer):
    """Use the official QASPER evaluator's answer-type precedence."""
    if answer["unanswerable"]:
        return "Unanswerable", "none"
    if answer.get("extractive_spans"):
        return ", ".join(answer["extractive_spans"]), "extractive"
    if answer.get("free_form_answer"):
        return answer["free_form_answer"], "abstractive"
    if answer.get("yes_no") is not None:
        return ("Yes" if answer["yes_no"] else "No"), "boolean"
    raise ValueError("Annotation has no answer.")

def prepare_cases(dataset, manifest):
    """Audit gold mappings without models or persisted bundles.

    Return cases with unique source-unit matches or explicit heading matches.
    Heading matches are recorded separately; other mapping failures block runs.
    """
    cases, issues = [], []
    seen = set()
    for entry in manifest["documents"]:
        paper = entry["paper_id"]
        adapted = QasperDocumentAdapter().adapt(
            dataset.get_document(paper),
            max_chars=manifest["passage_max_chars"],
        )
        if (adapted.document.document_id != entry["document_id"]
                or adapted.document.content_hash != entry["content_hash"]
                or len(adapted.hierarchy.nodes) != entry["node_count"]
                or len(adapted.passages.passages) != entry["passage_count"]):
            raise ValueError(f"Manifest mismatch: {paper}")
        # Match only original explicit section paths, never descendants.
        heading_counts = {}
        for section in dataset.get_document(paper)["full_text"]:
            name = section.get("section_name") or ""
            path = tuple(part.strip() for part in name.split(":::") if part.strip())
            if path:
                heading_counts[path] = heading_counts.get(path, 0) + 1
        mapper = QasperEvidenceMapper(adapted.source_units, adapted.passages.passages)
        questions = {q["question_id"]: q["question"] for q in dataset.get_questions(paper)}
        annotations = {q["question_id"]: q["answers"] for q in dataset.get_gold_annotations(paper)}
        for qid in entry["question_ids"]:
            if qid in seen:
                raise ValueError(f"Duplicate pilot question: {qid}")
            seen.add(qid)
            refs = []
            valid = True
            for annotation in annotations[qid]:
                answer = annotation["answer"]
                text, kind = answer_reference(answer)
                ids = set()
                headings = []
                if kind != "none":
                    for evidence in answer.get("evidence", []):
                        match = mapper.map_evidence(evidence)
                        if match.status not in {"exact_match", "normalized_match", "float_match"} or len(match.source_unit_ids) != 1 or not match.passage_ids:
                            path = tuple(part.strip() for part in evidence.split(":::") if part.strip())
                            if (match.status == "unmatched" and
                                    heading_counts.get(path) == 1):
                                headings.append(evidence)
                                issues.append({"paper_id": paper, "question_id": qid,
                                               "annotation_id": annotation["annotation_id"],
                                               "status": "heading_match",
                                               "evidence_text": evidence,
                                               "source_unit_ids": []})
                                continue
                            issues.append({"paper_id": paper, "question_id": qid,
                                           "annotation_id": annotation["annotation_id"],
                                           "status": match.status,
                                           "evidence_text": evidence,
                                           "source_unit_ids": list(match.source_unit_ids)})
                            valid = False
                        else:
                            ids.update(match.source_unit_ids)
                refs.append(Reference(text, frozenset(ids), kind, tuple(headings)))
            if valid:
                cases.append(EvaluationCase(entry["document_id"], qid, questions[qid], tuple(refs)))
    return cases, issues
