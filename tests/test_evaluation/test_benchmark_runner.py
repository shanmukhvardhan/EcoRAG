from types import SimpleNamespace as NS
import pytest
from ecorag.core.schemas import BenchmarkSourceSpan
from ecorag.online.answer_types import AnswerStatus
from ecorag.online.pipeline_types import PipelineMetrics
from ecorag.evaluation.evaluation_types import Reference, EvaluationCase
from ecorag.evaluation.benchmark_runner import run_benchmark

def test_benchmark():
    case = EvaluationCase("D","Q","Question?",(
        Reference("wrong",frozenset({"A"}),"extractive"),
        Reference("20 epochs",frozenset({"A","B"}),"extractive")))
    def item(uid):
        return NS(passage=NS(source_spans=[BenchmarkSourceSpan(uid,0,1)]))
    class Runtime:
        def run(self, doc, question):
            assert (doc,question)==("D","Question?")
            cov=NS(used_fallback=False)
            return NS(document_id=doc,question=question,
                      initial_retrieval=NS(passages=[item("A")]),
                      expansion=NS(passages=[item("A"),item("B")],final_coverage=cov),
                      final_context=NS(passages=[item("A"),item("B")]),
                      initial_coverage=cov,final_coverage=cov,
                      answer=NS(status=AnswerStatus.COMPLETE,claims=[NS(text="20 epochs")],
                                citations=[NS(source_spans=[BenchmarkSourceSpan("A",0,1)])]),
                      metrics=PipelineMetrics(total_seconds=1))
    report=run_benchmark([case],Runtime())
    row=report["results"][0]
    assert row["answer_f1"]==1
    assert row["answer_reference_index"]==1
    assert row["evidence"]["initial"]["reference_index"]==0
    assert row["mean_reference_recovery_gain"]==.25
    assert report["summary"]["question_count"]==1
    assert row["prompt_tokens"] is None
    with pytest.raises(ValueError):
        run_benchmark([case,case],Runtime())
