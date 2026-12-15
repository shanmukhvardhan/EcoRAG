import json
from dataclasses import replace

import pytest

from ecorag.online.adaptive_expander import AdaptiveExpander
from ecorag.online.adaptive_threshold import ThresholdConfig, ThresholdPolicy
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextConfig
from ecorag.online.coverage_types import CoverageResult, SupportStatus
from ecorag.online.expansion_types import ExpansionConfig, StopReason
from ecorag.online.gap_aware_retrieval import (
    GapAwareCoverageAssessor, GapAssessment, OriginalQuestionDecomposer,
    ComplementaryContextBuilder,
)
from ecorag.online.pipeline_types import PipelineMetrics
from ecorag.online.qa_pipeline import EcoRAGPipeline
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.requirement_types import Requirement
from ecorag.online.retrieval import HierarchicalRetriever
from ecorag.online.retrieval_types import RetrievalConfig, RetrievedPassage

QUESTION = "How many epochs and what accuracy?"
GAP = "What accuracy was achieved?"
REQ = Requirement("R1", QUESTION, QUESTION)


class FakeLLM:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return next(self.responses)


def response(status, ids, query):
    return json.dumps({"assessments": [{"requirement_id": "R1", "status": status,
                      "supporting_passage_ids": ids, "rationale": "Evidence assessment.",
                      "recovery_query": query}]})


def restricted(index, embedding, doc):
    return HierarchicalRetriever(index, embedding, RetrievalConfig(
        threshold=ThresholdConfig(k_max=1, policy=ThresholdPolicy.ECORAG_BOUNDED)
    )).retrieve(doc, QUESTION)


def test_single_requirement_preserves_question():
    model = FakeLLM('{"requirements":[{"question_component":"Wrong task","focused_query":"Wrong query"}]}')
    result = OriginalQuestionDecomposer(model).decompose(QUESTION)
    assert result.requirements == (REQ,)
    assert result.attempts == 1


def test_multiple_requirements_unchanged():
    model = FakeLLM(json.dumps({"requirements": [
        {"question_component": "Epochs", "focused_query": "How many epochs?"},
        {"question_component": "Accuracy", "focused_query": GAP}]}))
    result = OriginalQuestionDecomposer(model).decompose(QUESTION)
    assert len(result.requirements) == 2
    assert result.requirements[1].focused_query == GAP


@pytest.mark.parametrize("status,query,expected_status,expected_query", [
    ("uncertain", GAP, SupportStatus.UNCERTAIN, GAP),
    ("supported", GAP, SupportStatus.UNCERTAIN, GAP),
    ("supported", "", SupportStatus.SUPPORTED, ""),
    ("uncertain", "", SupportStatus.UNCERTAIN, QUESTION),
])
def test_gap_validation(synthetic_index, status, query, expected_status, expected_query):
    coverage = GapAwareCoverageAssessor(FakeLLM(response(status, ["P1"], query))).assess(
        QUESTION, (REQ,), [synthetic_index.get_passage("P1")])
    a = coverage.assessments[0]
    assert a.status == expected_status
    assert a.recovery_query == expected_query
    assert a.supporting_passage_ids == ("P1",)


def test_invalid_gap_output_retries(synthetic_index):
    model = FakeLLM(response("uncertain", ["P99"], GAP), response("uncertain", ["P1"], GAP))
    coverage = GapAwareCoverageAssessor(model).assess(QUESTION, (REQ,), [synthetic_index.get_passage("P1")])
    assert coverage.attempts == 2
    assert not coverage.used_fallback


def test_gap_query_recovers_accuracy(synthetic_index, synthetic_embedding_model, synthetic_document_id):
    initial = restricted(synthetic_index, synthetic_embedding_model, synthetic_document_id)
    assessor = GapAwareCoverageAssessor(FakeLLM(response("uncertain", ["P1"], GAP),
                                                 response("supported", ["P1", "P2"], "")))
    coverage = assessor.assess(QUESTION, (REQ,), [x.passage for x in initial.passages])
    result = AdaptiveExpander(synthetic_index, synthetic_embedding_model, assessor,
                              ExpansionConfig(branches_per_requirement=1), gap_aware=True).expand(initial, coverage)
    assert result.recovered_passage_ids == ["P2"]
    assert result.stop_reason == StopReason.ALL_SUPPORTED
    assert result.rounds[0].focused_queries == {"R1": GAP}
    assert result.initial_passage_ids == ("P1",)
    assert result.final_coverage.requirements == (REQ,)


def test_empty_first_round_can_continue(synthetic_index, synthetic_embedding_model, synthetic_document_id, monkeypatch):
    initial = restricted(synthetic_index, synthetic_embedding_model, synthetic_document_id)
    assessor = GapAwareCoverageAssessor(FakeLLM(response("uncertain", ["P1"], GAP),
                                                 response("supported", ["P1", "P2"], "")))
    coverage = assessor.assess(QUESTION, (REQ,), [x.passage for x in initial.passages])
    expander = AdaptiveExpander(synthetic_index, synthetic_embedding_model, assessor,
                                ExpansionConfig(branches_per_requirement=1, max_rounds=2), gap_aware=True)
    original = expander._search_branch
    calls = []
    def search(doc, branch, score, query, remaining):
        calls.append(branch)
        if len(calls) == 1:
            return [], [branch], 0
        return original(doc, branch, score, query, remaining)
    monkeypatch.setattr(expander, "_search_branch", search)
    result = expander.expand(initial, coverage)
    assert len(result.rounds) == 2
    assert not result.rounds[0].new_passage_ids
    assert result.recovered_passage_ids == ["P2"]
    assert result.similarity_evaluations <= expander.config.max_node_evaluations


def make_context(index, embedding):
    passages = [index.get_passage(pid) for pid in ("P1", "P2", "P3")]
    vectors = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    for p, v in zip(passages, vectors):
        embedding._vectors[p.original_text] = v
    items = [RetrievedPassage(p, 0.5, p.node_id) for p in passages]
    coverage = CoverageResult((REQ,), (GapAssessment("R1", SupportStatus.UNCERTAIN, ("P1",),
                                                     "Missing accuracy", GAP),),
                              tuple(p.passage_id for p in passages), 1)
    return items, coverage


def test_complementary_context_retains_gap_evidence(synthetic_index, synthetic_embedding_model):
    items, coverage = make_context(synthetic_index, synthetic_embedding_model)
    result = ComplementaryContextBuilder(synthetic_embedding_model, ContextConfig(2, 4000)).build(
        items, coverage, recovered_passage_ids=["P2"], question=QUESTION,
        query_embedding=[.8,.6,0.])
    assert result.selected_passage_ids == ("P1", "P2")
    assert result.omitted_passage_ids == ("P3",)
    assert result.context_chars == len(serialize_evidence(result.passages))
    assert result.embedding_calls == 2
    assert result.similarity_evaluations == 9


def test_complementary_context_respects_character_budget(synthetic_index, synthetic_embedding_model):
    items, coverage = make_context(synthetic_index, synthetic_embedding_model)
    cap = len(serialize_evidence(items[:1]))
    result = ComplementaryContextBuilder(synthetic_embedding_model, ContextConfig(3, cap)).build(
        items, coverage, question=QUESTION, query_embedding=[.8,.6,0.])
    assert result.passage_count == 1
    assert result.context_chars <= cap


def test_context_similarity_counts():
    metrics = PipelineMetrics(0, initial_similarity_evaluations=3,
                              expansion_similarity_evaluations=4, context_similarity_evaluations=5)
    assert metrics.total_similarity_evaluations == 12


def test_refined_pipeline_end_to_end(synthetic_index, synthetic_embedding_model, synthetic_document_id):
    make_context(synthetic_index, synthetic_embedding_model)
    model = FakeLLM('{"requirements":[{"question_component":"Changed","focused_query":"Changed"}]}',
                    response("uncertain", ["P1"], GAP), response("supported", ["P1","P2"], ""),
                    response("supported", ["P1","P2"], ""),
                    '{"answer":"20 epochs, 92% accuracy","passage_ids":["P1","P2"]}')
    pipeline = EcoRAGPipeline(synthetic_index, synthetic_embedding_model, model,
        retrieval_config=RetrievalConfig(threshold=ThresholdConfig(k_max=1, policy=ThresholdPolicy.ECORAG_BOUNDED)),
        expansion_config=ExpansionConfig(branches_per_requirement=1),
        context_config=ContextConfig(2, 4000), independent_answer_generator=IndependentAnswerGenerator(model),
        retrieval_mode="gap-complementary")
    result = pipeline.run(synthetic_document_id, QUESTION)
    assert result.expansion.recovered_passage_ids == ["P2"]
    assert set(result.final_context.selected_passage_ids) == {"P1","P2"}
    assert result.metrics.llm_calls == 5
    assert result.metrics.context_embedding_calls == 2
    assert result.metrics.embedding_calls == 4
    assert result.metrics.context_similarity_evaluations > 0
    assert len(result.answer.citations) == 2
