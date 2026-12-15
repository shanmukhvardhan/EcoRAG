import pytest
from ecorag.evaluation.answer_metrics import normalize_answer, answer_f1
from ecorag.evaluation.evidence_metrics import evidence_score, source_units
from ecorag.core.schemas import BenchmarkSourceSpan, PDFSourceSpan
from ecorag.evaluation.evaluation_types import Reference

@pytest.mark.parametrize("p,g,expected", [
    ("The CAT!", "cat", 1), ("x b b", "b b c", 2/3),
    ("", "", 0), ("Yes", "No", 0), ("Unanswerable", "unanswerable", 1)])
def test_answer(p,g,expected):
    assert answer_f1(p,g) == pytest.approx(expected)

@pytest.mark.parametrize("p,g,expected", [
    ([], [], (1,1,1)), ([], ["A"], (0,0,0)),
    (["A","A","B"], ["A","C"], (.5,.5,.5)),
    (["A"], ["A","B"], (1,.5,2/3))])
def test_evidence(p,g,expected):
    s = evidence_score(p,g)
    assert (s.precision,s.recall,s.f1) == pytest.approx(expected)

def test_source_units():
    assert source_units([BenchmarkSourceSpan("A",0,5),BenchmarkSourceSpan("A",5,9)]) == {"A"}

def test_pdf_rejected():
    with pytest.raises(ValueError):
        source_units([PDFSourceSpan(0,"B",0,4)])

def test_bad_unanswerable():
    with pytest.raises(ValueError):
        Reference("Unanswerable",frozenset({"A"}),"none")
