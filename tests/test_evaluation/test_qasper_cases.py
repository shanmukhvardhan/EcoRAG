import pytest
from ecorag.evaluation.qasper_cases import answer_reference, prepare_cases
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter

@pytest.mark.parametrize("answer,expected", [
    ({"unanswerable": True}, ("Unanswerable", "none")),
    ({"unanswerable": False, "yes_no": False}, ("No", "boolean")),
    ({"unanswerable": False, "yes_no": True}, ("Yes", "boolean")),
    ({"unanswerable": False, "extractive_spans": ["one", "two"]}, ("one, two", "extractive")),
    ({"unanswerable": False, "free_form_answer": "Explanation"}, ("Explanation", "abstractive")),
])
def test_answer_reference(answer, expected):
    assert answer_reference(answer) == expected

def test_missing_answer():
    with pytest.raises(ValueError):
        answer_reference({"unanswerable": False})

@pytest.mark.parametrize("gold,expected_issues,valid", [
    ("Evidence.", 0, True), ("Missing.", 1, False),
    ("Methods", 1, True), ("Methods ::: Unknown", 1, False),
])
def test_prepare_cases(gold, expected_issues, valid):
    record = {"document_id": "paper", "title": "Title", "abstract": "Abstract text.",
              "full_text": [{"section_name": "Methods", "paragraphs": ["Evidence."]}],
              "figures_and_tables": []}
    adapted = QasperDocumentAdapter().adapt(record)
    class Dataset:
        def get_document(self, paper):
            return record
        def get_questions(self, paper):
            return [{"question_id": "Q", "question": "Question?"}]
        def get_gold_annotations(self, paper):
            return [{"question_id": "Q", "answers": [{"annotation_id": "A", "answer": {
                "unanswerable": False, "extractive_spans": ["Evidence"], "evidence": [gold]}}]}]
    manifest = {"passage_max_chars": 600, "documents": [{
        "paper_id": "paper", "document_id": adapted.document.document_id,
        "content_hash": adapted.document.content_hash, "node_count": len(adapted.hierarchy.nodes),
        "passage_count": len(adapted.passages.passages), "question_ids": ["Q"]}]}
    cases, issues = prepare_cases(Dataset(), manifest)
    assert len(issues) == expected_issues
    assert len(cases) == int(valid)
    if gold == "Evidence.":
        assert cases[0].references[0].evidence_ids == frozenset({"qasper:paper:section:0:paragraph:0"})
    elif gold == "Methods":
        assert issues[0]["status"] == "heading_match"
        assert cases[0].references[0].heading_evidence == ("Methods",)
        assert not cases[0].references[0].evidence_ids
